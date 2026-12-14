"""A minimal UCI engine server for the bot, so it can be driven by cutechess-cli, the python
eval harness, a Lichess bot runner, or Lapis Studio. Reads UCI on stdin, writes to stdout.

Run:  uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --sims 200

How `go` is interpreted (an explicit `go` limit always beats the command-line defaults):
  go movetime T     T is in MILLISECONDS (UCI standard) -> search exactly until T ms elapsed
  go nodes N        N simulations                       -> (one simulation == one "node")
  go wtime.. btime  clock given -> dynamic time management (see chessbot/time_manager.py):
                    a soft limit (stop early once the best move is clearly ahead) and a hard
                    limit (never exceed it), from the remaining clock, the increment and an
                    estimate of the moves left; low on time it panics (fewer sims, batch size 1)
  go infinite       search until `stop` (requires --async-search, see below)
  go / go _         -> the defaults below: --movetime (seconds) > --nodes > --sims
If both movetime and nodes are given, whichever limit is hit first stops the search.
A minimum of MIN_SIMS simulations is always run so a tiny time budget still gives a real move,
and a position with a single legal move is played immediately.

Runtime options (`setoption`) — everything Lapis Studio's workbench exposes:
  SyzygyPath  string   "" disables tablebases
  Checkpoint  string   hot-swap the .pt weights (tree + transposition cache are cleared)
  SearchMode  combo    simple | batched
  BatchSize   spin     1..256 leaves per network call (batched mode)
  Cpuct       string   PUCT exploration constant
  TreeReuse   check    keep the tree between moves

With `--async-search` the search runs on a worker thread, so `stop`, `isready` and `quit`
are processed while the engine is thinking.  That is what makes `go infinite` (and the GUI's
Infinite Analysis / Move Now) usable.  Without the flag the server stays synchronous: existing
harnesses keep their exact blocking behaviour, and `go infinite` falls back to the default
budget (with a warning) instead of hanging forever.

Tree reuse is on by default: the subtree under the move actually played is kept for the next
`go`, so the previous search is not thrown away (pass --no-reuse to search every move from
scratch).  `--sims`/`go nodes` mean "new simulations" for the move being played, and
`info nodes/nps` count those new simulations (the tree itself can be larger).

Half precision (`--fp16`, default on CUDA) runs the network under torch.autocast; `--no-fp16`
forces float32. On CPU the default is float32 (fp16 autocast is usually slower there).
"""
import argparse
import contextlib
import math
import sys
import threading
import time
from pathlib import Path

import chess

from .encoding import PLANES
from .model import autocast, build_model
from .search import MCTS, clear_winner, pick
from .syzygy import SyzygyTablebase, default_syzygy_path
from .time_manager import allocate, parse_go

MIN_SIMS = 16
UNLIMITED = 10 ** 9
TRUE_VALUES = {"1", "true", "yes", "on", "enable", "enabled"}
FALSE_VALUES = {"0", "false", "no", "off", "disable", "disabled"}

_OUT_LOCK = threading.Lock()


def emit(line: str) -> None:
    """Write one complete UCI line. Search and command threads share stdout."""
    with _OUT_LOCK:
        print(line, flush=True)


def load_model(ckpt, device):
    import torch
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model


def warmup(model, device, dtype=None):
    """One dummy forward pass so lazy CUDA/cuDNN setup does not eat the first search.

    Without it the very first `go movetime 300` can spend its whole budget initialising
    kernels (~0.6 s on a cold GPU) and answer with a 16-node policy move.
    """
    import torch
    x = torch.zeros((1, PLANES, 8, 8), dtype=torch.float32, device=device)
    with torch.inference_mode(), autocast(device, dtype):
        model(x)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def parse_setoption(toks: list[str]):
    """`setoption name X value Y Z` -> (name, value); value may contain spaces."""
    if not toks or toks[0].lower() != "name":
        return None, None
    lower = [t.lower() for t in toks]
    vi = lower.index("value") if "value" in lower else len(toks)
    name = " ".join(toks[1:vi])
    value = " ".join(toks[vi + 1:]) if vi < len(toks) else ""
    return name, value


def parse_bool(value: str) -> bool | None:
    v = str(value).strip().lower()
    if v in TRUE_VALUES:
        return True
    if v in FALSE_VALUES:
        return False
    return None


def principal_variation(board, root, move, max_len=10):
    """UCI moves along the most-visited path; its length is the reported depth."""
    moves, node = [], root.children.get(move)
    b = board.copy()
    for _ in range(max_len):
        if move is None:
            break
        if not b.is_legal(move):                  # push() does not validate legality
            break
        b.push(move)
        moves.append(move.uci())
        if node is None or not node.children:
            break
        move, node = max(node.children.items(), key=lambda mc: mc[1].n)
        if node.n == 0:
            break
    return moves


MAX_MULTIPV = 10


def ranked_lines(board, root, k=1, max_len=10):
    """Top-`k` root moves by visits -> ``[(move, root-side value, uci pv)]``.

    MultiPV is derived from the single tree: children that were explored (but did
    not win) already carry visits and a Q value, so no extra search is needed.
    With ``k == 1`` this picks the same move as ``pick(root)`` (most visits).
    """
    children = root.children or {}
    order = sorted(children.items(), key=lambda mc: (mc[1].n, mc[1].prior), reverse=True)
    out = []
    for move, node in order:
        if node.n <= 0:                           # never-searched moves have no usable value
            continue
        pv = principal_variation(board, root, move, max_len=max_len) or [move.uci()]
        out.append((move, -node.q(), pv))         # child.q() is the opponent's view
        if len(out) >= max(1, int(k)):
            break
    return out


class UciServer:
    def __init__(self, model, device, sims, c_puct, movetime=None, nodes=None, search="simple",
                 batch_size=16, reuse=True, dtype=None, syzygy_path=None, progress=False,
                 ckpt=None, threaded=False, multipv=1):
        """movetime is in SECONDS here (command-line convention); UCI `go movetime` is ms.
        search: "simple" (original MCTS) or "batched" (batched leaf evaluation).
        reuse:  keep the tree between `go` commands (the played line becomes the new root).
        dtype:  inference precision (None/"auto": fp16 on CUDA, fp32 elsewhere).
        syzygy_path: an explicit tablebase path.  None disables tablebases here (main()
        resolves --syzygy-path / SYZYGY_PATH / assets/syzygy); an empty `setoption` value
        disables them at runtime.
        ckpt:   path of the loaded weights (advertised and hot-swappable via `setoption`).
        threaded: run `go` on a worker thread so `stop`/`isready` keep being processed
        (required for `go infinite`; the GUI and the `--async-search` CLI flag enable it).
        multipv: number of engine lines to report (1 = the classic single best line).
        """
        self.syzygy_path = syzygy_path or None
        self.syzygy = SyzygyTablebase(self.syzygy_path) if self.syzygy_path else None
        self.progress = progress
        self.model, self.device = model, device
        self.dtype = dtype
        self.ckpt = ckpt
        self.threaded = bool(threaded)
        self.mcts = MCTS(model, device, sims, c_puct, batch_size=batch_size,
                         batched=(search == "batched"), reuse=reuse, dtype=dtype,
                         syzygy=self.syzygy)
        self.board = chess.Board()
        self.movetime = movetime
        self.nodes = nodes
        self.search_mode = search
        self.multipv = max(1, min(MAX_MULTIPV, int(multipv)))
        self._sps = 1000.0                         # conservative sims/s, updated from `info nps`
        self._stop_event = threading.Event()
        self._search_thread: threading.Thread | None = None

    # ------------------------------------------------------------------ protocol
    def handle(self, line: str) -> None:
        parts = line.split()
        cmd = parts[0] if parts else ""
        if cmd == "uci":
            self._declare_options()
        elif cmd == "isready":
            emit("readyok")
        elif cmd == "setoption":
            self._pause_search()
            self._setoption(parts[1:])
        elif cmd == "ucinewgame":
            self._pause_search()
            self.board = chess.Board()
            self.mcts.clear_tree()
            self.mcts.clear_cache()
        elif cmd == "position":
            self._pause_search()
            self._set_position(parts[1:])
        elif cmd == "go":
            if self.threaded:
                self._start_search(parts[1:])
            else:
                self._stop_event.clear()
                self._go(parts[1:])
        elif cmd == "stop":
            self.request_stop()
        elif cmd == "quit":
            self.request_stop()
            self._pause_search()
            self.close()
            sys.exit(0)
        # ponderhit / debug ... -> ignored

    def close(self) -> None:
        if self.syzygy is not None:
            self.syzygy.close()

    def request_stop(self) -> None:
        """Ask the running search to return its best move as soon as it can."""
        self._stop_event.set()

    def _pause_search(self) -> None:
        """Stop and join a worker search before mutating engine state."""
        thread = self._search_thread
        if self.threaded and thread is not None and thread.is_alive():
            self._stop_event.set()
            thread.join(timeout=10.0)

    def _start_search(self, toks: list[str]) -> None:
        self._pause_search()
        self._stop_event.clear()
        self._search_thread = threading.Thread(
            target=self._run_search, args=(toks,), name="uci-search", daemon=True)
        self._search_thread.start()

    def _run_search(self, toks: list[str]) -> None:
        try:
            self._go(toks)
        except Exception as exc:                       # never leave the GUI waiting forever
            emit(f"info string error {type(exc).__name__}: {exc}")
            emit("bestmove 0000")

    def _declare_options(self) -> None:
        emit("id name chessbot")
        emit("id author tiel-coder")
        emit(f"option name SyzygyPath type string default {self.syzygy_path or ''}".rstrip())
        emit(f"option name Checkpoint type string default {self.ckpt or ''}".rstrip())
        emit(f"option name SearchMode type combo default {self.search_mode} "
             f"var simple var batched")
        emit(f"option name BatchSize type spin default {self.mcts.batch_size} "
             f"min 1 max 256")
        emit(f"option name Cpuct type string default {self.mcts.c_puct:g}")
        emit(f"option name TreeReuse type check default "
             f"{'true' if self.mcts.reuse else 'false'}")
        emit(f"option name MultiPV type spin default {self.multipv} "
             f"min 1 max {MAX_MULTIPV}")
        emit("uciok")

    def _setoption(self, toks: list[str]):
        name, value = parse_setoption(toks)
        if name is None:
            return
        key = name.lower()
        if key == "syzygypath":
            self.set_syzygy_path(value)
        elif key == "checkpoint":
            self.set_checkpoint(value)
        elif key == "searchmode":
            self.set_search_mode(value)
        elif key == "batchsize":
            self.set_batch_size(value)
        elif key == "cpuct":
            self.set_cpuct(value)
        elif key == "treereuse":
            self.set_tree_reuse(value)
        elif key == "multipv":
            self.set_multipv(value)
        # Unknown options are ignored, as UCI requires.

    def set_syzygy_path(self, path: str | None):
        """(Re)load tablebases from `path`; an empty value disables them."""
        path = (path or "").strip()
        if self.syzygy is not None:
            self.syzygy.close()
        self.syzygy_path = path or None
        self.syzygy = SyzygyTablebase(self.syzygy_path) if self.syzygy_path else None
        self.mcts.syzygy = self.syzygy
        if self.syzygy is None:
            emit("info string syzygy disabled")
        elif self.syzygy.enabled:
            kind = "WDL+DTZ" if self.syzygy.has_dtz else "WDL"
            emit(f"info string syzygy {self.syzygy_path} "
                 f"({self.syzygy.max_pieces} pieces, {kind})")
        else:
            emit(f"info string syzygy {self.syzygy_path} unavailable: {self.syzygy.reason}")

    def set_checkpoint(self, path: str | None) -> bool:
        """Hot-swap the network weights; the retained tree and cache belong to the old net."""
        path = (path or "").strip()
        if not path:
            emit("info string checkpoint unchanged")
            return False
        if not Path(path).is_file():
            emit(f"info string checkpoint {path} unavailable: file not found")
            return False
        try:
            model = load_model(path, self.device)
            warmup(model, self.device, self.dtype)
        except Exception as exc:
            emit(f"info string checkpoint {path} failed: {type(exc).__name__}: {exc}")
            return False
        self.model = model
        self.mcts.model = model
        self.mcts.clear_tree()
        self.mcts.clear_cache()
        with contextlib.suppress(Exception):
            import torch
            torch.cuda.empty_cache()
        self.ckpt = path
        emit(f"info string checkpoint {path}")
        return True

    def set_search_mode(self, value: str) -> None:
        mode = (value or "").strip().lower()
        if mode not in ("simple", "batched"):
            emit(f"info string searchmode {value!r} ignored (use simple or batched)")
            return
        self.search_mode = mode
        self.mcts.batched = mode == "batched"

    def set_batch_size(self, value: str) -> None:
        try:
            size = max(1, min(256, int(value)))
        except (TypeError, ValueError):
            emit(f"info string batchsize {value!r} ignored")
            return
        self.mcts.batch_size = size

    def set_cpuct(self, value: str) -> None:
        try:
            cpuct = float(value)
        except (TypeError, ValueError):
            emit(f"info string cpuct {value!r} ignored")
            return
        if not math.isfinite(cpuct) or cpuct <= 0:
            emit(f"info string cpuct {value!r} ignored (must be > 0)")
            return
        self.mcts.c_puct = cpuct

    def set_tree_reuse(self, value: str) -> None:
        enabled = parse_bool(value)
        if enabled is None:
            emit(f"info string treereuse {value!r} ignored (use true or false)")
            return
        self.mcts.reuse = enabled
        if not enabled:
            self.mcts.clear_tree()

    def set_multipv(self, value: str) -> None:
        try:
            k = int(value)
        except (TypeError, ValueError):
            emit(f"info string multipv {value!r} ignored")
            return
        self.multipv = max(1, min(MAX_MULTIPV, k))

    def _set_position(self, toks: list[str]):
        if toks and toks[0] == "startpos":
            self.board = chess.Board()
            rest = toks[1:]
        elif toks and toks[0] == "fen":
            after_fen = toks[1:]
            mi = after_fen.index("moves") if "moves" in after_fen else len(after_fen)
            self.board = chess.Board(" ".join(after_fen[:mi]))
            rest = after_fen[mi + 1:]
        else:
            self.board = chess.Board()
            rest = toks
        if rest and rest[0] == "moves":
            rest = rest[1:]
        for m in rest:
            try:
                self.board.push(chess.Move.from_uci(m))
            except ValueError:
                pass

    # ---------------------------------------------------------------------- go
    def _parse_go(self, toks):
        """-> dict with movetime/clock values in SECONDS, nodes/movestogo as numbers."""
        return parse_go(toks)

    def _overhead(self):
        """Seconds to keep in reserve: Python tree work + UCI I/O, plus up to one batch."""
        batch = self.mcts.batch_size if self.search_mode == "batched" else 1
        return min(0.2, max(0.05, 0.05 + batch / max(1.0, self._sps)))

    def _budget(self, g):
        """Soft/hard time limits, sims and min_sims for this move (see time_manager)."""
        return allocate(self.board, g, default_movetime=self.movetime, default_nodes=self.nodes,
                        default_sims=self.mcts.sims, overhead=self._overhead(),
                        min_sims=MIN_SIMS)

    @staticmethod
    def _emit_info(depth, nodes, dt, value, pv, tbhits=0, multipv=None):
        """One UCI `info` line; `multipv` is omitted for the classic single line."""
        value = max(-0.999, min(0.999, value))
        cp = int(400 * math.atanh(value))
        tb = f" tbhits {tbhits}" if tbhits else ""
        mp = f" multipv {multipv}" if multipv else ""
        d = f" depth {depth}" if depth else ""
        emit(f"info{d} nodes {nodes} time {int(dt * 1000)} nps {int(nodes / max(dt, 1e-6))} "
             f"score cp {cp}{tb}{mp} pv {' '.join(pv)}")

    def _go(self, toks: list[str]):
        legal = list(self.board.legal_moves)
        if not legal:
            emit("bestmove 0000")
            return
        if len(legal) == 1:
            emit(f"bestmove {legal[0].uci()}")
            return
        g = self._parse_go(toks)
        if g.get("infinite") and not self.threaded:
            emit("info string go infinite needs --async-search; using the default budget")
            g.pop("infinite", None)
        budget = self._budget(g)
        sims = budget.sims if budget.sims is not None else UNLIMITED
        t0 = time.time()
        # stop() is the hard limit; early_stop() is the soft limit and only fires when the top
        # move is already decided. Both are ignored until budget.min_sims simulations are done.
        hard = budget.hard
        if hard is None and not self.threaded:
            stop = None
        else:
            def stop():
                return self._stop_event.is_set() or (
                    hard is not None and time.time() - t0 >= hard)
        early = None
        if budget.early_stop:
            soft = budget.soft
            early = lambda root: time.time() - t0 >= soft and clear_winner(root)
        before = self.mcts.stats["reused_visits"]
        tb_before = self.mcts.stats.get("tb_hits", 0)
        tb_root_before = self.mcts.stats.get("tb_root_hits", 0)

        progress = None
        if self.progress:
            last = [0.0]

            def progress(root, done):
                """Opt-in streaming telemetry (used by the Web GUI); throttled to ~8 Hz."""
                now = time.time()
                if not done or now - last[0] < 0.12:
                    return
                last[0] = now
                n_now = max(0, sum(c.n for c in (root.children or {}).values()) - before)
                dt_now = max(now - t0, 1e-6)
                tb_now = self.mcts.stats.get("tb_hits", 0) - tb_before
                if self.multipv > 1:
                    for idx, (_move, v_line, pv_line) in enumerate(
                            ranked_lines(self.board, root, self.multipv), 1):
                        self._emit_info(len(pv_line), n_now, dt_now, v_line, pv_line,
                                        tb_now, idx)
                    return
                best_now = pick(root, 0.0)
                pv = principal_variation(self.board, root, best_now)
                self._emit_info(len(pv) if pv else None, n_now, dt_now, root.q(), pv, tb_now)

        root = self.mcts.search(self.board, sims=sims, stop=stop, min_sims=budget.min_sims,
                                batched=(self.search_mode == "batched"), early_stop=early,
                                batch_size=1 if budget.panic else None,
                                progress=progress)
        dt = max(time.time() - t0, 1e-6)
        tb_hits = self.mcts.stats.get("tb_hits", 0) - tb_before
        tb_root = self.mcts.stats.get("tb_root_hits", 0) - tb_root_before
        # Visits carried over by tree reuse are free, so nodes/nps report only this move's work.
        reused = self.mcts.stats["reused_visits"] - before
        n = max(0, sum(c.n for c in root.children.values()) - reused)
        if tb_root:
            n = 0                                  # an exact tablebase root costs no simulations
        elif n:
            self._sps = 0.7 * self._sps + 0.3 * (n / dt)
        best = pick(root, 0.0)
        if self.multipv > 1:
            lines = ranked_lines(self.board, root, self.multipv)
            if not lines:                          # e.g. a synthetic tablebase root
                lines = [(best, root.q(), [best.uci()])]
            for idx, (_move, v_line, pv_line) in enumerate(lines, 1):
                self._emit_info(1 if tb_root else len(pv_line), n, dt, v_line, pv_line,
                                tb_hits, idx)
        else:
            pv = principal_variation(self.board, root, best) or [best.uci()]
            self._emit_info(1 if tb_root else len(pv), n, dt, root.q(), pv, tb_hits)
        emit(f"bestmove {best.uci()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=200, help="default simulations for a bare `go`")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--multipv", type=int, default=1,
                    help="engine lines to report (1-10; MultiPV is derived from the tree)")
    ap.add_argument("--movetime", type=float, default=None,
                    help="default seconds per move for a bare `go` (overrides --sims)")
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--search", choices=["simple", "batched"], default="simple",
                    help="search mode: simple (one leaf per network call) or batched")
    ap.add_argument("--batch-size", type=int, default=16, help="leaves per network call (batched)")
    ap.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the search tree between moves (--no-reuse searches from scratch)")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
                    help="half-precision inference (default: on for CUDA, off elsewhere)")
    ap.add_argument("--syzygy-path", default=None,
                    help="Syzygy tablebase directory (default: SYZYGY_PATH, then "
                         "assets/syzygy when it contains .rtbw files)")
    ap.add_argument("--progress", action="store_true",
                    help="stream throttled `info` lines during the search (Web GUI telemetry; "
                         "off by default so evaluation harnesses keep one final report)")
    ap.add_argument("--async-search", action="store_true",
                    help="run `go` on a worker thread so stop/isready/quit work while thinking "
                         "(required for `go infinite`; Lapis Studio enables this)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    warmup(model, device, args.fp16)
    syzygy_path = args.syzygy_path if args.syzygy_path is not None else default_syzygy_path()
    srv = UciServer(model, device, args.sims, args.cpuct, movetime=args.movetime,
                    nodes=args.nodes, search=args.search, batch_size=args.batch_size,
                    reuse=args.reuse, dtype=args.fp16, syzygy_path=syzygy_path,
                    progress=args.progress, ckpt=args.ckpt, threaded=args.async_search,
                    multipv=args.multipv)
    if syzygy_path is not None:
        if srv.syzygy is not None and srv.syzygy.enabled:
            kind = "WDL+DTZ" if srv.syzygy.has_dtz else "WDL"
            print(f"syzygy: {syzygy_path} ({srv.syzygy.max_pieces} pieces, {kind})",
                  file=sys.stderr)
        else:
            reason = srv.syzygy.reason if srv.syzygy is not None else "not configured"
            print(f"syzygy: disabled ({reason})", file=sys.stderr)
    try:
        for line in sys.stdin:
            line = line.strip()
            if line:
                srv.handle(line)
    finally:
        srv.request_stop()
        srv._pause_search()
        srv.close()


if __name__ == "__main__":
    main()
