"""Lapis Studio: a small FastAPI/WebSocket web GUI for the bot.

The browser talks JSON over `/ws`; this process owns exactly one persistent
`chessbot.uci_server` subprocess, so the network and the Syzygy tables are loaded
once and stay warm across games.  The engine is driven over plain UCI.

The studio exposes the full engine surface: every search budget (`go nodes`,
`go movetime`, `go wtime/btime` and `go infinite`), every MCTS option at runtime
(`setoption` for checkpoint, search mode, batch size, cpuct, tree reuse, MultiPV
and Syzygy), and three board modes (human vs Lapis, Lapis vs Lapis and a free
analysis board).

Run:
    uv run python -m chessbot.gui_server
    uv run python -m chessbot.gui_server --ckpt checkpoints/best.pt --port 8000 --open-browser

Client -> server messages
    {"type": "new_game", "fen"?: str, "game_mode": "hve"|"eve"|"analysis",
     "color": "white"|"black"|"random", "budget": {"mode": "time"|"sims"|"clock"|"infinite",
     "movetime"?: float, "sims"?: int, "tc_base"?: float, "tc_inc"?: float},
     "syzygy"?: bool}
    {"type": "human_move", "uci": "e2e4"}      (analysis boards allow both colours)
    {"type": "analyze", "fen"?: str, "infinite"?: bool, "movetime"?: float, "sims"?: int}
    {"type": "stop"}                            (stop the search, or play the current best move)
    {"type": "resign"}
    {"type": "load_pgn", "pgn": str}
    {"type": "set_option", "name": "BatchSize", "value": "32"}
    {"type": "list_checkpoints"}
    {"type": "ping"}

Server -> client messages
    ready, state, options, checkpoints, move, bestmove, game_over,
    analysis/error/status, and live `info` telemetry (depth, nodes, nps, tbhits,
    score cp/mate, pv).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import random
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import chess
import chess.pgn

from .syzygy import default_syzygy_path

try:                                          # imported at module scope so FastAPI can resolve
    from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as _exc:                   # pragma: no cover - dependency hint
    FastAPI = Response = WebSocket = WebSocketDisconnect = None  # type: ignore[assignment]
    FileResponse = JSONResponse = StaticFiles = None  # type: ignore[assignment]
    _FASTAPI_ERROR: ImportError | None = _exc
else:
    _FASTAPI_ERROR = None

STATIC_DIR = Path(__file__).resolve().parent / "static"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIECE_NAMES = {chess.WHITE: "white", chess.BLACK: "black"}
BUDGET_MODES = ("time", "sims", "clock", "infinite")
GAME_MODES = ("hve", "eve", "analysis")
MAX_MULTIPV = 10
TERMINATION_REASONS = {
    chess.Termination.CHECKMATE: "checkmate",
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient material",
    chess.Termination.SEVENTYFIVE_MOVES: "seventy-five-move rule",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold repetition",
    chess.Termination.FIFTY_MOVES: "fifty-move rule",
    chess.Termination.THREEFOLD_REPETITION: "threefold repetition",
    chess.Termination.VARIANT_WIN: "variant win",
    chess.Termination.VARIANT_LOSS: "variant loss",
    chess.Termination.VARIANT_DRAW: "variant draw",
}


# --------------------------------------------------------------------- helpers ----
def parse_info_line(line: str) -> dict[str, Any] | None:
    """Parse one UCI `info` line into a flat dict (``None`` for non-info lines).

    Unknown tokens are skipped so engine extensions cannot break the stream.  The
    `score` is flattened to either ``cp`` or ``mate``; ``pv`` stays a UCI move list.
    """
    if not line.startswith("info "):
        return None
    toks = line.split()
    out: dict[str, Any] = {}
    i = 1
    while i < len(toks):
        tok = toks[i]
        if tok in ("depth", "seldepth", "nodes", "nps", "tbhits", "time", "multipv",
                   "currmovenumber", "hashfull"):
            try:
                out[tok] = int(toks[i + 1])
            except (IndexError, ValueError):
                pass
            i += 2
        elif tok == "score" and i + 2 < len(toks):
            kind = toks[i + 1].lower()
            try:
                value = int(toks[i + 2])
            except ValueError:
                i += 3
                continue
            if kind in ("cp", "mate"):
                out[kind] = value
            i += 3
        elif tok == "pv":
            out["pv"] = toks[i + 1:]
            break
        elif tok == "string":
            out["string"] = " ".join(toks[i + 1:])
            break
        else:
            i += 1
    return out


def outcome_info(board: chess.Board) -> dict[str, str] | None:
    """`{"result", "reason"}` when the game is over (claims included), else ``None``."""
    if not board.is_game_over(claim_draw=True):
        return None
    outcome = board.outcome(claim_draw=True)
    if outcome is None:                       # defensive: should not happen
        return {"result": "1/2-1/2", "reason": "draw"}
    return {
        "result": outcome.result(),
        "reason": TERMINATION_REASONS.get(outcome.termination, "draw"),
    }


def side(color: chess.Color) -> str:
    return PIECE_NAMES[color]


def syzygy_available(path: str | None) -> bool:
    """True when `path` (a dir or `os.pathsep` list) really contains `.rtbw` tables.

    The engine silently disables a bad path, so the UI must not advertise tables that
    were never loaded.  This mirrors `syzygy.default_syzygy_path()`'s check.
    """
    if not path:
        return False
    for part in str(path).split(os.pathsep):
        part = part.strip()
        if part and Path(part).is_dir() and any(Path(part).glob("*.rtbw")):
            return True
    return False


def uci_to_move(fen: str, uci: str) -> chess.Move:
    """Validate a UCI string against `fen` and return the move (raises ValueError)."""
    board = chess.Board(fen)
    try:
        move = chess.Move.from_uci(uci)
    except ValueError as exc:
        raise ValueError(f"invalid move syntax: {uci!r}") from exc
    if move not in board.legal_moves:
        raise ValueError(f"illegal move in this position: {uci}")
    return move


def checkpoint_dir() -> Path:
    """Where the studio looks for hot-swappable weights (module dir, then cwd)."""
    for candidate in (PROJECT_ROOT / "checkpoints", Path("checkpoints")):
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT / "checkpoints"


def checkpoint_list() -> list[str]:
    """All `.pt` checkpoints, as paths the engine can load directly."""
    directory = checkpoint_dir()
    if not directory.is_dir():
        return []
    return [str(p) for p in sorted(directory.glob("*.pt")) if p.is_file()]


def budget_from(message: dict[str, Any]) -> dict[str, Any]:
    """Normalise a search budget out of a `new_game` / `analyze` message."""
    budget = message.get("budget") if isinstance(message.get("budget"), dict) else {}

    def pick(key: str, fallback: Any) -> Any:
        value = budget.get(key)
        if value is None:
            value = message.get(key)
        return fallback if value is None else value

    mode = str(pick("mode", "time") or "time").lower()
    if mode == "movetime":                     # friendly alias from older clients
        mode = "time"
    if mode not in BUDGET_MODES:
        mode = "time"
    try:
        movetime = float(pick("movetime", 0.3) or 0.3)
    except (TypeError, ValueError):
        movetime = 0.3
    try:
        sims = int(pick("sims", 200) or 200)
    except (TypeError, ValueError):
        sims = 200
    try:
        tc_base = float(pick("tc_base", 180) or 180)
    except (TypeError, ValueError):
        tc_base = 180.0
    try:
        tc_inc = float(pick("tc_inc", 0) or 0)
    except (TypeError, ValueError):
        tc_inc = 0.0
    return {
        "mode": mode,
        "movetime": min(30.0, max(0.05, movetime)),
        "sims": min(50_000, max(1, sims)),
        "tc_base": min(3600.0, max(0.5, tc_base)),
        "tc_inc": min(60.0, max(0.0, tc_inc)),
    }


# ------------------------------------------------------------------------ game ----
class Game:
    """Authoritative game state plus the full line, so repetition is tracked exactly."""

    def __init__(self) -> None:
        self.board = chess.Board()
        self.start_fen = self.board.fen()
        self.mode = "play"                             # "play" | "analysis"
        self.players = {chess.WHITE: "human", chess.BLACK: "engine"}
        self.human_color = chess.WHITE
        self.engine_color = chess.BLACK
        self.moves: list[dict[str, str]] = []          # {uci, san, fen}
        self.settings: dict[str, Any] = {"mode": "time", "movetime": 0.3, "sims": 200,
                                         "tc_base": 180.0, "tc_inc": 0.0}
        self.syzygy = True
        self.result: str | None = None
        self.reason: str | None = None
        self.clocks = {chess.WHITE: 180.0, chess.BLACK: 180.0}
        self.increments = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self.last_ts = time.monotonic()
        self.last_info: dict[str, Any] = {}

    # -- setup ---------------------------------------------------------------
    def reset(self, *, fen: str | None = None, color: str = "white",
              rng: random.Random | None = None, game_mode: str = "hve") -> None:
        board = chess.Board(fen) if fen else chess.Board()
        if not board.is_valid():
            raise ValueError("the supplied FEN is not a valid position")
        if board.is_game_over(claim_draw=True):
            raise ValueError("the supplied FEN is already a finished game")
        rng = rng or random
        if color == "white":
            human = chess.WHITE
        elif color == "black":
            human = chess.BLACK
        else:
            human = rng.choice((chess.WHITE, chess.BLACK))
        game_mode = game_mode if game_mode in GAME_MODES else "hve"
        self.board = board
        self.start_fen = board.fen()
        self.mode = "analysis" if game_mode == "analysis" else "play"
        if game_mode == "analysis":
            self.players = {chess.WHITE: "human", chess.BLACK: "human"}
            self.human_color, self.engine_color = chess.WHITE, chess.BLACK
        elif game_mode == "eve":
            self.players = {chess.WHITE: "engine", chess.BLACK: "engine"}
            self.human_color, self.engine_color = chess.WHITE, chess.BLACK
        else:
            self.players = {human: "human", not human: "engine"}
            self.human_color, self.engine_color = human, not human
        self.moves = []
        self.result = None
        self.reason = None
        self.last_info = {}
        self.clocks = {chess.WHITE: 180.0, chess.BLACK: 180.0}
        self.increments = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self.last_ts = time.monotonic()

    def load_pgn(self, pgn: str) -> None:
        """Load a PGN main line into a fresh analysis board (raises ValueError)."""
        try:
            parsed = chess.pgn.read_game(io.StringIO(pgn))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"could not parse PGN: {exc}") from exc
        if parsed is None:
            raise ValueError("the PGN contains no game")
        if parsed.errors:                          # unparsable / illegal SAN
            raise ValueError(f"could not parse PGN: {parsed.errors[0]}")
        board = parsed.board()
        if not board.is_valid():
            raise ValueError("the PGN starts from an invalid position")
        self.reset(fen=board.fen(), game_mode="analysis")
        for move in parsed.mainline_moves():
            if move not in self.board.legal_moves:
                raise ValueError(f"illegal move in PGN: {move.uci()}")
            self.push(move)
        header_result = parsed.headers.get("Result")
        if (header_result in ("1-0", "0-1", "1/2-1/2") and self.result is None
                and outcome_info(self.board) is None):
            self.finish(header_result, "result recorded in PGN")

    # -- clock ---------------------------------------------------------------
    def configure_clock(self, base: float, inc: float) -> None:
        self.clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
        self.increments = {chess.WHITE: float(inc), chess.BLACK: float(inc)}
        self.last_ts = time.monotonic()

    def touch(self, mover: chess.Color) -> None:
        """Charge the elapsed wall time to `mover`, then add the increment."""
        now = time.monotonic()
        self.clocks[mover] = max(0.0, self.clocks[mover] - (now - self.last_ts))
        self.clocks[mover] += self.increments[mover]
        self.last_ts = now

    # -- queries -------------------------------------------------------------
    @property
    def over(self) -> bool:
        return self.result is not None or self.board.is_game_over(claim_draw=True)

    def status(self) -> dict[str, Any]:
        info = outcome_info(self.board)
        result = self.result if self.result is not None else (info or {}).get("result")
        reason = self.reason if self.reason is not None else (info or {}).get("reason")
        return {"game_over": result is not None, "result": result, "reason": reason}

    def position_command(self) -> str:
        moves = " ".join(m["uci"] for m in self.moves)
        return f"position fen {self.start_fen}" + (f" moves {moves}" if moves else "")

    def state(self) -> dict[str, Any]:
        return {
            "type": "state",
            "fen": self.board.fen(),
            "start_fen": self.start_fen,
            "turn": side(self.board.turn),
            "mode": self.mode,
            "players": {side(c): p for c, p in self.players.items()},
            "human_color": side(self.human_color),
            "engine_color": side(self.engine_color),
            "moves": list(self.moves),
            "check": self.board.is_check(),
            "clocks": {side(c): round(v, 3) for c, v in self.clocks.items()},
            "settings": dict(self.settings),
            **self.status(),
        }

    # -- mutation ------------------------------------------------------------
    def push(self, move: chess.Move) -> dict[str, Any]:
        san = self.board.san(move)
        self.board.push(move)
        entry = {"uci": move.uci(), "san": san, "fen": self.board.fen()}
        self.moves.append(entry)
        return {
            "uci": move.uci(),
            "san": san,
            "fen": self.board.fen(),
            "turn": side(self.board.turn),
            "check": self.board.is_check(),
            "last_move": {"from": move.uci()[:2], "to": move.uci()[2:4]},
            "moves": list(self.moves),
            **self.status(),
        }

    def finish(self, result: str, reason: str) -> None:
        self.result = result
        self.reason = reason


def go_command(game: Game, settings: dict[str, Any]) -> str:
    """Build the `go` line for the current settings (clock values in milliseconds)."""
    mode = settings.get("mode", "time")
    if mode == "infinite":
        return "go infinite"
    if mode == "sims":
        return f"go nodes {max(1, int(settings.get('sims', 200)))}"
    if mode == "clock":
        def ms(value: float) -> int:
            return max(0, int(round(value * 1000)))
        return (f"go wtime {ms(game.clocks[chess.WHITE])} "
                f"btime {ms(game.clocks[chess.BLACK])} "
                f"winc {ms(game.increments[chess.WHITE])} "
                f"binc {ms(game.increments[chess.BLACK])}")
    return f"go movetime {max(10, int(round(float(settings.get('movetime', 0.3)) * 1000)))}"


# ---------------------------------------------------------------------- engine ----
class EngineError(RuntimeError):
    pass


class UciProcess:
    """One long-lived `python -m chessbot.uci_server` process with a serialised pipe."""

    def __init__(self, cmd: list[str], syzygy_path: str | None):
        self.cmd = cmd
        self.path = syzygy_path
        self.syzygy_on = syzygy_available(syzygy_path)
        self.proc: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,                       # let the syzygy/loading notes reach the terminal
        )
        async with self.lock:
            await self._write("uci")
            await self._drain_until("uciok")
            await self._write("isready")
            await self._drain_until("readyok")

    async def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._write("quit"), timeout=2.0)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except (asyncio.TimeoutError, ProcessLookupError):
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.wait()
        with contextlib.suppress(Exception):
            if proc.stdin is not None:
                proc.stdin.close()
        self.proc = None

    # -- raw io --------------------------------------------------------------
    async def _write(self, line: str) -> None:
        proc = self.proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise EngineError("the engine process is not running")
        proc.stdin.write((line + "\n").encode())
        await proc.stdin.drain()

    async def _readline(self) -> str:
        proc = self.proc
        if proc is None or proc.stdout is None:
            raise EngineError("the engine process is not running")
        raw = await proc.stdout.readline()
        if not raw:
            raise EngineError("the engine process closed its output")
        return raw.decode("utf-8", "replace").strip()

    async def _drain_until(self, token: str) -> list[str]:
        lines: list[str] = []
        while True:
            line = await self._readline()
            if line == token:
                return lines
            lines.append(line)

    # -- commands ------------------------------------------------------------
    async def begin_game(self, syzygy: bool | None = None) -> list[str]:
        """`ucinewgame` (+ optional Syzygy toggle) and wait until the engine is ready."""
        async with self.lock:
            await self._write("ucinewgame")
            notes: list[str] = []
            if syzygy is not None and bool(syzygy) != self.syzygy_on:
                notes = await self._set_syzygy_locked(bool(syzygy))
            await self._write("isready")
            notes += [l for l in await self._drain_until("readyok")
                      if l.startswith("info string")]
            return notes

    async def _set_syzygy_locked(self, enabled: bool) -> list[str]:
        path = self.path if enabled else ""
        await self._write(f"setoption name SyzygyPath value {path}")
        self.syzygy_on = enabled
        await self._write("isready")
        return [l for l in await self._drain_until("readyok") if l.startswith("info string")]

    async def set_syzygy(self, enabled: bool) -> list[str]:
        if bool(enabled) == self.syzygy_on:
            return []
        async with self.lock:
            return await self._set_syzygy_locked(bool(enabled))

    async def set_option(self, name: str, value: str) -> list[str]:
        """Apply one UCI `setoption` and return the engine's `info string` notes."""
        async with self.lock:
            await self._write(f"setoption name {name} value {value}")
            await self._write("isready")
            lines = await self._drain_until("readyok")
            return [l for l in lines if l.startswith("info string")]

    async def stop(self) -> None:
        """Ask the engine to stop; the running search still answers with a bestmove."""
        with contextlib.suppress(Exception):
            await self._write("stop")

    async def search(
        self,
        position: str,
        go: str,
        on_info: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Run one search to completion, streaming each parsed `info` chunk.

        MultiPV lines are collected by their `multipv` index: the flat fields keep
        the main line (multipv 1) for backward compatibility, and `lines` holds the
        whole ranked set for the workbench.
        """
        async with self.lock:
            await self._write(position)
            await self._write(go)
            info: dict[str, Any] = {}
            lines: dict[int, dict[str, Any]] = {}

            def merged() -> dict[str, Any]:
                out = dict(info)
                if lines:
                    out["lines"] = [dict(lines[k], multipv=k) for k in sorted(lines)]
                return out

            while True:
                line = await self._readline()
                if line.startswith("info "):
                    parsed = parse_info_line(line)
                    if parsed:
                        index = int(parsed.get("multipv", 1))
                        entry = {k: v for k, v in parsed.items() if k != "multipv"}
                        lines[index] = entry
                        if index == 1:
                            info.update(entry)
                        if on_info is not None:
                            await on_info(merged())
                elif line.startswith("bestmove"):
                    toks = line.split()
                    return (toks[1] if len(toks) > 1 else None), merged()
                elif line == "uciok":              # late reply after a restart
                    continue
                # anything else (readyok / info string) is harmless here


# --------------------------------------------------------------------- studio ----
@dataclass
class Settings:
    ckpt: str = "checkpoints/dagger_round_03_from_base.pt"
    syzygy_path: str | None = ""
    search: str = "batched"
    batch_size: int = 16
    cpuct: float = 1.5
    multipv: int = 1
    tree_reuse: bool = True
    device: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8000
    sims: int = 200
    open_browser: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def engine_command(self) -> list[str]:
        cmd = [sys.executable, "-m", "chessbot.uci_server",
               "--ckpt", self.ckpt,
               "--sims", str(self.sims),
               "--cpuct", str(self.cpuct),
               "--search", self.search,
               "--batch-size", str(self.batch_size),
               "--multipv", str(max(1, min(MAX_MULTIPV, self.multipv))),
               "--progress", "--async-search"]
        cmd += ["--reuse" if self.tree_reuse else "--no-reuse"]
        if self.device and self.device.lower() != "auto":
            cmd += ["--device", self.device]
        if self.syzygy_path is not None:
            cmd += ["--syzygy-path", self.syzygy_path]
        return cmd

    def describe(self) -> dict[str, Any]:
        return {
            "ckpt": self.ckpt,
            "search": self.search,
            "batch_size": self.batch_size,
            "cpuct": self.cpuct,
            "multipv": self.multipv,
            "tree_reuse": self.tree_reuse,
            "device": self.device,
            "syzygy": {"available": syzygy_available(self.syzygy_path),
                       "path": self.syzygy_path or None},
        }


class Studio:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine = UciProcess(settings.engine_command(), settings.syzygy_path)
        self.game = Game()
        self.game.settings = {"mode": "time", "movetime": 0.3, "sims": settings.sims,
                              "tc_base": 180.0, "tc_inc": 0.0}
        self.game.syzygy = self.engine.syzygy_on
        self.clients: set[Any] = set()
        self.send_lock = asyncio.Lock()
        self.play_task: asyncio.Task | None = None
        self.analysis_task: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.started = False
        self.thinking = False
        self.infinite_analysis = False
        self.analysis_seq = 0
        self.options: dict[str, Any] = {
            "checkpoint": settings.ckpt,
            "syzygy": bool(settings.syzygy_path),
            "search_mode": settings.search,
            "batch_size": settings.batch_size,
            "cpuct": settings.cpuct,
            "multipv": settings.multipv,
            "tree_reuse": settings.tree_reuse,
        }

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        await self.engine.start()
        self.started = True

    async def close(self) -> None:
        await self._stop_search()
        for task in list(self.tasks):
            task.cancel()
        for task in list(self.tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await self.engine.close()

    # -- broadcasting --------------------------------------------------------
    async def broadcast(self, message: dict[str, Any]) -> None:
        text = json.dumps(message)
        async with self.send_lock:
            dead = []
            for client in list(self.clients):
                try:
                    await client.send_text(text)
                except Exception:
                    dead.append(client)
            for client in dead:
                self.clients.discard(client)

    async def send(self, client: Any, message: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await client.send_text(json.dumps(message))

    # -- search bookkeeping --------------------------------------------------
    def _current_task(self) -> asyncio.Task | None:
        for task in (self.play_task, self.analysis_task):
            if task is not None and not task.done():
                return task
        return None

    async def _stop_search(self, timeout: float = 8.0) -> None:
        """Stop the running search (if any) and wait until the engine pipe is free.

        Invalidating `analysis_seq` first means a cancelled analysis task discards its
        final `bestmove`/`info` instead of overwriting the request that superseded it.
        """
        self.analysis_seq += 1
        task = self._current_task()
        if task is None:
            self.thinking = False
            return
        await self.engine.stop()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        except Exception:
            pass
        self.thinking = False

    def _spawn(self, coro, *, analysis: bool) -> None:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        if analysis:
            self.analysis_task = task
        else:
            self.play_task = task

    # -- dispatch ------------------------------------------------------------
    async def handle(self, client: Any, message: dict[str, Any]) -> None:
        kind = (message or {}).get("type")
        try:
            if kind == "new_game":
                await self.new_game(message)
            elif kind == "human_move":
                await self.human_move(str(message.get("uci", "")))
            elif kind == "stop":
                if "infinite" in message:
                    self.infinite_analysis = bool(message["infinite"])
                await self.stop()
            elif kind == "analyze":
                await self.analyze(message)
            elif kind == "resign":
                await self.resign()
            elif kind == "load_pgn":
                await self.load_pgn(str(message.get("pgn", "")))
            elif kind == "set_option":
                await self.set_option(str(message.get("name", "")),
                                      str(message.get("value", "")))
            elif kind == "list_checkpoints":
                await self.send(client, {"type": "checkpoints",
                                         "checkpoints": checkpoint_list(),
                                         "current": self.options["checkpoint"]})
            elif kind == "ping":
                await self.send(client, {"type": "pong", "now": time.time()})
            else:
                await self.send(client, {"type": "error",
                                         "message": f"unknown message type: {kind!r}"})
        except EngineError as exc:
            await self.broadcast({"type": "error", "message": str(exc)})
        except ValueError as exc:
            await self.send(client, {"type": "error", "message": str(exc)})
        except Exception as exc:                      # never kill the socket loop
            await self.send(client, {"type": "error",
                                     "message": f"{type(exc).__name__}: {exc}"})

    # -- commands ------------------------------------------------------------
    async def new_game(self, message: dict[str, Any]) -> None:
        game_mode = str(message.get("game_mode") or "hve").lower()
        if game_mode not in GAME_MODES:
            game_mode = "hve"
        game = Game()
        game.reset(fen=message.get("fen") or None,
                   color=str(message.get("color", "white")).lower(),
                   game_mode=game_mode)
        budget = budget_from(message)
        game.settings = dict(budget)
        if budget["mode"] == "clock":
            game.configure_clock(budget["tc_base"], budget["tc_inc"])
        wanted = message.get("syzygy")
        game.syzygy = ((bool(wanted) if wanted is not None else self.engine.syzygy_on)
                       and syzygy_available(self.settings.syzygy_path))
        # Point the studio at the new game *before* stopping the old search so the
        # superseded play/analysis task discards its result instead of moving.
        self.game = game
        self.analysis_seq += 1
        await self._stop_search()
        notes = await self.engine.begin_game(game.syzygy)
        self.infinite_analysis = False
        await self.broadcast({"type": "state",
                              **{k: v for k, v in game.state().items() if k != "type"},
                              "engine": self.settings.describe(),
                              "options": dict(self.options),
                              "checkpoints": checkpoint_list(),
                              "syzygy": game.syzygy,
                              "notes": [n for n in notes if n.startswith("info string syzygy")]})
        if not game.over:
            if game.mode == "analysis":
                self.start_auto_analysis()
            elif game.players[game.board.turn] == "engine":
                self.start_engine_turn()

    async def load_pgn(self, pgn: str) -> None:
        if not pgn.strip():
            raise ValueError("paste a PGN first")
        game = Game()
        game.load_pgn(pgn)
        game.settings = dict(self.game.settings)
        game.syzygy = self.engine.syzygy_on and syzygy_available(self.settings.syzygy_path)
        self.game = game
        self.analysis_seq += 1
        await self._stop_search()
        await self.engine.begin_game(game.syzygy)
        self.infinite_analysis = False
        await self.broadcast({"type": "state",
                              **{k: v for k, v in game.state().items() if k != "type"},
                              "engine": self.settings.describe(),
                              "options": dict(self.options),
                              "checkpoints": checkpoint_list(),
                              "syzygy": game.syzygy})
        if not game.over:
            self.start_auto_analysis()

    async def human_move(self, uci: str) -> None:
        game = self.game
        if game.over:
            raise ValueError("the game is already over")
        if game.players.get(game.board.turn) != "human":
            raise ValueError("it is not your turn")
        move = uci_to_move(game.board.fen(), uci)
        # An infinite analysis search holds the engine and may be running on this very
        # position; stop it before mutating the game.
        await self._stop_search()
        if game.settings.get("mode") == "clock":
            game.touch(game.board.turn)
        payload = game.push(move)
        await self.broadcast({"type": "move", "analysis": False, **payload})
        if game.over:
            return
        if game.mode == "analysis":
            self.start_auto_analysis()
        else:
            self.start_engine_turn()

    def start_engine_turn(self) -> None:
        """Start the engine's move loop for the side to move, if it is the engine's."""
        game = self.game
        if game.over or game.players.get(game.board.turn) != "engine":
            return
        if self.play_task is not None and not self.play_task.done():
            return
        self._spawn(self._engine_loop(), analysis=False)

    def start_auto_analysis(self) -> None:
        """Analyse the current live position with the game's budget."""
        game = self.game
        if game.over:
            return
        budget = dict(game.settings)
        infinite = self.infinite_analysis
        if budget.get("mode") == "infinite" and not infinite:
            budget["mode"], budget["movetime"] = "time", 0.8
        self.analysis_seq += 1
        self._spawn(self._run_analysis(game.board.fen(), budget, infinite=infinite,
                                       announce=True, seq=self.analysis_seq),
                    analysis=True)

    async def _engine_loop(self) -> None:
        game = self.game
        while self.game is game and not game.over:
            if game.players.get(game.board.turn) != "engine":
                return
            await self.broadcast({"type": "status", "thinking": True, "analysis": False,
                                  "position_fen": game.board.fen()})
            self.thinking = True
            position = game.position_command()
            go = go_command(game, game.settings)

            async def on_info(info: dict[str, Any], game=game) -> None:
                if self.game is not game:
                    return
                game.last_info = info
                await self.broadcast({"type": "info", "analysis": False,
                                      "turn": side(game.board.turn),
                                      "fen": game.board.fen(), **info})

            try:
                best, info = await self.engine.search(position, go, on_info)
            except EngineError as exc:
                self.thinking = False
                await self.broadcast({"type": "error", "message": str(exc)})
                await self.broadcast({"type": "status", "thinking": False})
                return
            self.thinking = False
            if self.game is not game:                  # superseded by a new game
                return
            await self.broadcast({"type": "status", "thinking": False})
            if game.over:                              # resigned while searching
                return
            if not best or best == "0000":
                await self.broadcast({"type": "error", "message": "the engine returned no move"})
                return
            try:
                move = uci_to_move(game.board.fen(), best)
            except ValueError as exc:
                await self.broadcast({"type": "error", "message": str(exc)})
                return
            if game.settings.get("mode") == "clock":
                game.touch(game.board.turn)
            payload = game.push(move)
            await self.broadcast({"type": "bestmove", "analysis": False,
                                  "info": info, **payload})
            if game.over:
                return
            if game.players.get(game.board.turn) != "engine":
                return
            await asyncio.sleep(0.05)                  # let the browser paint between moves

    async def _run_analysis(self, fen: str, budget: dict[str, Any], *, infinite: bool,
                            announce: bool, seq: int) -> None:
        board = chess.Board(fen)
        if board.is_game_over(claim_draw=True):
            await self.broadcast({"type": "status", "thinking": False, "analysis": True})
            return
        go = "go infinite" if infinite else go_command(self.game, budget)
        if not infinite and budget.get("mode") == "clock":
            go = f"go movetime {max(10, int(round(float(budget.get('movetime', 0.8)) * 1000)))}"
        if announce:
            await self.broadcast({"type": "status", "thinking": True, "analysis": True,
                                  "position_fen": board.fen()})
        self.thinking = True

        async def on_info(info: dict[str, Any]) -> None:
            if seq != self.analysis_seq:
                return
            await self.broadcast({"type": "info", "analysis": True,
                                  "turn": side(board.turn), "fen": board.fen(), **info})

        try:
            best, info = await self.engine.search(f"position fen {board.fen()}", go, on_info)
        except EngineError as exc:
            self.thinking = False
            await self.broadcast({"type": "error", "message": str(exc)})
            await self.broadcast({"type": "status", "thinking": False, "analysis": True})
            return
        if seq != self.analysis_seq:                    # superseded by a newer request
            return
        self.thinking = False
        await self.broadcast({"type": "status", "thinking": False, "analysis": True})
        status = outcome_info(board) or {}
        san = None
        if best and best != "0000":
            with contextlib.suppress(ValueError):
                san = board.san(chess.Move.from_uci(best))
        await self.broadcast({
            "type": "bestmove",
            "analysis": True,
            "uci": best,
            "san": san,
            "fen": board.fen(),
            "turn": side(board.turn),
            "info": info,
            "game_over": bool(status),
            "result": status.get("result"),
            "reason": status.get("reason"),
        })

    async def stop(self) -> None:
        """Stop the running search.  A play-loop search still plays its best move."""
        task = self._current_task()
        if task is None:
            await self.engine.stop()
            return
        await self.engine.stop()
        if self.play_task is task:
            await self.broadcast({"type": "status", "thinking": False, "stopped": True})

    async def analyze(self, message: dict[str, Any]) -> None:
        fen = message.get("fen") or self.game.board.fen()
        board = chess.Board(fen)                        # raises ValueError on bad FEN
        if not board.is_valid():
            raise ValueError("the supplied FEN is not a valid position")
        budget = budget_from(message)
        infinite = bool(message.get("infinite", self.infinite_analysis))
        self.infinite_analysis = infinite
        await self._stop_search()
        if board.is_game_over(claim_draw=True):
            await self.broadcast({"type": "status", "thinking": False, "analysis": True})
            return
        self.analysis_seq += 1
        self._spawn(self._run_analysis(board.fen(), budget, infinite=infinite, announce=True,
                                       seq=self.analysis_seq),
                    analysis=True)

    async def resign(self) -> None:
        game = self.game
        if game.over:
            return
        result = "0-1" if game.human_color == chess.WHITE else "1-0"
        game.finish(result, "resignation")
        await self._stop_search()
        await self.broadcast({"type": "game_over", **game.status(), "fen": game.board.fen()})

    async def set_option(self, name: str, value: str) -> None:
        if not name:
            raise ValueError("set_option needs a name")
        await self._stop_search()
        notes = await self.engine.set_option(name, value)
        key = name.strip().lower()
        failed = any("unavailable" in n or "failed" in n for n in notes)
        if key == "checkpoint" and not failed and value.strip():
            self.settings.ckpt = value.strip()
            self.options["checkpoint"] = value.strip()
        elif key == "syzygypath":
            enabled = syzygy_available(value)
            self.settings.syzygy_path = value.strip()
            self.engine.path = value.strip() or None
            self.engine.syzygy_on = enabled
            self.options["syzygy"] = enabled
            self.game.syzygy = enabled
        elif key == "searchmode" and value.strip().lower() in ("simple", "batched"):
            self.settings.search = value.strip().lower()
            self.options["search_mode"] = self.settings.search
        elif key == "batchsize":
            with contextlib.suppress(ValueError):
                self.settings.batch_size = max(1, min(256, int(value)))
                self.options["batch_size"] = self.settings.batch_size
        elif key == "cpuct":
            with contextlib.suppress(ValueError):
                self.settings.cpuct = float(value)
                self.options["cpuct"] = self.settings.cpuct
        elif key == "multipv":
            with contextlib.suppress(ValueError):
                self.settings.multipv = max(1, min(MAX_MULTIPV, int(value)))
                self.options["multipv"] = self.settings.multipv
        elif key == "treereuse":
            enabled = value.strip().lower() in ("1", "true", "yes", "on")
            self.settings.tree_reuse = enabled
            self.options["tree_reuse"] = enabled
        if failed:
            raise ValueError(notes[-1].replace("info string ", "") if notes
                             else f"{name} rejected by the engine")
        await self.broadcast({"type": "options", "options": dict(self.options),
                              "engine": self.settings.describe(),
                              "checkpoints": checkpoint_list(),
                              "notes": [n for n in notes if n.startswith("info string")]})

    # -- snapshots -----------------------------------------------------------
    def ready_message(self) -> dict[str, Any]:
        return {
            "type": "ready",
            "engine": self.settings.describe(),
            "options": dict(self.options),
            "checkpoints": checkpoint_list(),
            "syzygy": self.engine.syzygy_on,
            "state": self.game.state(),
        }


# ------------------------------------------------------------------------- app ----
FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="8" fill="#161512"/>
<path d="M20 14h10v26h16v10H20z" fill="#3692e7"/>
<circle cx="46" cy="18" r="7" fill="#629924"/>
</svg>"""


def create_app(settings: Settings):
    if _FASTAPI_ERROR is not None:            # pragma: no cover - dependency hint
        raise SystemExit("Lapis Studio needs fastapi and uvicorn:\n"
                         "  uv add \"fastapi\" \"uvicorn[standard]\"\n"
                         f"({_FASTAPI_ERROR})")

    studio = Studio(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await studio.start()
        if settings.open_browser:
            url = f"http://{settings.host}:{settings.port}"
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            yield
        finally:
            await studio.close()

    app = FastAPI(title="Lapis Studio", version="2.0", lifespan=lifespan)
    app.state.studio = studio

    @app.middleware("http")
    async def revalidate_assets(request, call_next):
        """Never let a stale app.js/style.css survive a reload of the local GUI."""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health():
        return JSONResponse({"status": "ok"})

    @app.get("/healthz")
    async def healthz():
        return JSONResponse({"ok": studio.started, "engine": settings.describe()})

    @app.get("/favicon.ico")
    async def favicon():
        icon = STATIC_DIR / "icon.png"
        if icon.is_file():
            return FileResponse(icon, media_type="image/png")
        return Response(status_code=204)

    @app.get("/favicon.svg")
    async def favicon_svg():
        return Response(content=FAVICON, media_type="image/svg+xml")

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        studio.clients.add(websocket)
        try:
            await studio.send(websocket, studio.ready_message())
            while True:
                raw = await websocket.receive_text()
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    await studio.send(websocket, {"type": "error", "message": "invalid JSON"})
                    continue
                if not isinstance(message, dict):
                    await studio.send(websocket, {"type": "error", "message": "expected an object"})
                    continue
                await studio.handle(websocket, message)
        except WebSocketDisconnect:
            pass
        finally:
            studio.clients.discard(websocket)

    return app


# ------------------------------------------------------------------------ main ----
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Lapis Studio - local FastAPI/WebSocket chess GUI for the bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--ckpt", default="checkpoints/dagger_round_03_from_base.pt")
    ap.add_argument("--syzygy-path", default=None,
                    help="Syzygy directory (default: SYZYGY_PATH, then assets/syzygy)")
    ap.add_argument("--search", choices=["simple", "batched"], default="batched")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto / cpu / cuda")
    ap.add_argument("--sims", type=int, default=200,
                    help="fallback simulations and the default for sims-mode games")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--tree-reuse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--open-browser", action="store_true",
                    help="open the studio in the default browser after startup")
    return ap


def resolve_settings(args) -> Settings:
    path = args.syzygy_path
    if path is None:
        path = default_syzygy_path() or ""
    else:
        path = path.strip()
    return Settings(ckpt=args.ckpt, syzygy_path=path, search=args.search,
                    batch_size=args.batch_size, cpuct=args.cpuct,
                    tree_reuse=args.tree_reuse, device=args.device, host=args.host,
                    port=args.port, sims=args.sims, open_browser=args.open_browser)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = resolve_settings(args)
    try:
        import uvicorn
    except ImportError as exc:                # pragma: no cover - dependency hint
        print("Lapis Studio needs uvicorn:\n  uv add \"fastapi\" \"uvicorn[standard]\"",
              file=sys.stderr)
        print(exc, file=sys.stderr)
        return 1
    if settings.syzygy_path:
        print(f"syzygy: {settings.syzygy_path}", file=sys.stderr)
    else:
        print("syzygy: disabled (no tables found; use --syzygy-path)", file=sys.stderr)
    print(f"Lapis Studio: http://{settings.host}:{settings.port}", file=sys.stderr)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port,
                log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
