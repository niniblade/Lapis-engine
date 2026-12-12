"""Syzygy endgame tablebases (3-4-5 pieces) for the search, UCI server, eval and DAgger.

The wrapper is deliberately small and defensive: if no tables are configured (or the
directory is missing / unreadable), the object is simply disabled (`enabled=False`) and
every probe returns `None`, so callers never need to branch on "do I have tables?".

Two entry points are used by the search:

  probe_root(board)       -> (move, value_in_[-1, 1], dtz) | None
      Exact root move.  The value is from the *root side to move's* point of view.
      Winning moves are ordered by DTZ (fastest zeroing / mate), losing moves by
      maximum resistance, and draws are preferred over cursed wins.  The 50-move
      counter is respected: a "win" that cannot zero the counter before move 100 is
      scored as a draw.

  probe_wdl_value(board)  -> +1.0 | 0.0 | -1.0 | None
      O(1) leaf probe (WDL only when DTZ tables are absent).  Used to back up an
      exact value at an MCTS leaf instead of calling the network.

The 50-move handling follows python-chess: `probe_wdl`/`probe_dtz` assume the
halfmove clock is zero, and DTZ is measured in plies.  With a non-zero clock, a
line whose zeroing move cannot happen before the counter reaches 100 is a draw:

    halfmove_clock + abs(dtz) > 100   ->   draw (0.0)

Cursed wins / blessed losses (`wdl == ±1`) are draws under the 50-move rule and map
to 0.0 as well.

Threading: python-chess probing is thread-safe when every thread uses a distinct
`chess.Board` object.  `probe_root` only pushes/pops its own copies; it never mutates
the board it is given.  `close()` must not race a running search (the UCI loop is
synchronous, so this is only relevant if you call the wrapper from your own threads).
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import chess
import chess.syzygy

PIECE_LETTERS = "KQRBNP"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "assets" / "syzygy"

WDL_WIN = 2
WDL_DRAW = 0
WDL_LOSS = -2


# --------------------------------------------------------------------- paths ----
def default_syzygy_path() -> str | None:
    """`SYZYGY_PATH`, else `assets/syzygy` when it contains `.rtbw` tables, else None."""
    env = os.environ.get("SYZYGY_PATH")
    if env:
        return env
    if DEFAULT_DIR.is_dir() and any(DEFAULT_DIR.glob("*.rtbw")):
        return str(DEFAULT_DIR)
    return None


def split_paths(paths) -> list[str]:
    """Normalise `paths` (None / str / list) into a list of directories.

    None means "use the default" (env, then assets/syzygy).  An explicit empty
    string or empty list disables tablebases.
    """
    if paths is None:
        path = default_syzygy_path()
        return [path] if path else []
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out: list[str] = []
    for item in paths:
        for part in str(item).split(os.pathsep):
            part = part.strip()
            if part:
                out.append(os.path.expanduser(part))
    return out


def piece_count(tablename: str) -> int:
    """`KQvKR` -> 4 (the `v` separator is not a piece)."""
    return sum(c in PIECE_LETTERS for c in tablename)


def infer_max_pieces(names) -> int:
    """Largest material class among `.rtbw` filenames (0 if there are none)."""
    best = 0
    for name in names:
        if name.endswith(".rtbw"):
            best = max(best, piece_count(name[:-5]))
    return best


def _has_dtz(names) -> bool:
    return any(name.endswith(".rtbz") for name in names)


# ------------------------------------------------------------- 50-move rule ----
def clock_adjusted_wdl(wdl: int, dtz: int | None, halfmove_clock: int) -> int:
    """WDL from the side to move's perspective, *including* the 50-move rule.

    `wdl`/`dtz` are raw tablebase values (the probe assumes a fresh clock).  Cursed
    wins and blessed losses become draws.  A nominal win/loss whose zeroing move
    would only happen after the clock reaches 100 is also a draw.
    """
    if wdl == WDL_DRAW or wdl in (1, -1):
        return WDL_DRAW
    if dtz is not None and halfmove_clock + abs(dtz) > 100:
        return WDL_DRAW
    return wdl


def wdl_value(wdl: int) -> float:
    """WDL -> value in [-1, 1] from the same point of view."""
    if wdl == WDL_WIN:
        return 1.0
    if wdl == WDL_LOSS:
        return -1.0
    return 0.0


def is_probeable(board: chess.Board, max_pieces: int) -> bool:
    """Tablebases only cover positions without castling rights and within the table set."""
    return (max_pieces > 0
            and not board.castling_rights
            and board.halfmove_clock < 100
            and chess.popcount(board.occupied) <= max_pieces)


# ------------------------------------------------------------ root selection ----
def _zeroing(board: chess.Board, move: chess.Move) -> bool:
    """A capture or pawn move resets the halfmove clock (useful as a tie-break)."""
    piece = board.piece_at(move.from_square)
    return board.is_capture(move) or (piece is not None and piece.piece_type == chess.PAWN)


def choose_root_move(board: chess.Board, probe_wdl, probe_dtz=None):
    """Pick the tablebase move for `board`.

    Pure selection logic, injectable for tests:
      probe_wdl(child) -> int      (2/1/0/-1/-2, side to move at *child*)
      probe_dtz(child) -> int      (optional; missing table -> KeyError)

    Returns `(move, value, dtz)` from the root side's perspective, or None when no
    legal child could be probed (missing tables / no legal moves).

    Ordering:
      * win  (root outcome +2): fastest zeroing, i.e. smallest abs(child_dtz)
      * draw (root outcome  0): a true draw first, then a cursed win, then a
        blessed-loss escape; among them prefer the longest line
      * loss (root outcome -2): maximum resistance, i.e. largest abs(child_dtz)
      Captures/promotions win ties (they reset the 50-move counter); the remaining
      tie-break is the lexicographically smallest UCI move (deterministic).
    """
    best = None
    for move in sorted(board.legal_moves, key=lambda m: m.uci()):
        child = board.copy()
        child.push(move)
        try:
            raw = int(probe_wdl(child))
        except KeyError:
            continue                              # this material class is absent
        dtz = None
        if probe_dtz is not None:
            try:
                dtz = int(probe_dtz(child))
            except KeyError:
                dtz = None
        eff = clock_adjusted_wdl(raw, dtz, child.halfmove_clock)
        our = -eff                                # root point of view: +2 win, 0 draw, -2 loss

        if our > 0:
            category, sub = 3, 0                  # real win
            distance = -abs(dtz) if dtz is not None else 0
        elif our == 0:
            category = 2
            sub = {0: 2, -1: 1, 1: 0}.get(raw, 0)  # true draw > cursed win > blessed escape
            distance = abs(dtz) if dtz is not None else 0
        else:
            category, sub = 1, 0                  # unconditional loss
            distance = abs(dtz) if dtz is not None else 0
        key = (category, sub, distance, int(_zeroing(board, move)))
        if best is None or key > best[0]:
            best = (key, move, eff, dtz)

    if best is None:
        return None
    _, move, eff, dtz = best
    return move, wdl_value(-eff), (-dtz if dtz is not None else 0)


# ------------------------------------------------------------------ wrapper ----
class SyzygyTablebase:
    """A lazy wrapper around `chess.syzygy.Tablebase`.

    `paths` may be a directory, a `os.pathsep`-separated string, or a list.  With
    `None` the usual defaults apply (`SYZYGY_PATH`, then `assets/syzygy`).  A bad
    path never raises: the object is disabled and `reason` explains why.

    `max_fds=512` keeps the full 3-4-5 piece set resident: 145 material classes are
    290 `.rtbw`/`.rtbz` files, so every table can stay open together instead of being
    mmap'ed/unmapped on each probe (which caused descriptor churn and rare crashes).
    """

    def __init__(self, paths=None, *, max_fds: int = 512):
        self.paths = split_paths(paths)
        self.enabled = False
        self.max_pieces = 0
        self.has_dtz = False
        self.reason: str | None = None
        self._tb = None

        dirs = [p for p in self.paths if os.path.isdir(p)]
        if not dirs:
            self.reason = "no Syzygy directory configured"
            return
        names: list[str] = []
        first: str | None = None
        for d in dirs:
            try:
                listing = os.listdir(d)
            except OSError:
                continue
            names.extend(listing)
            if first is None and any(n.endswith(".rtbw") for n in listing):
                first = d
        if first is None:
            self.reason = "no .rtbw files found"
            return
        tb = None
        try:
            tb = chess.syzygy.open_tablebase(first, max_fds=max_fds)
            for d in dirs:
                if os.path.abspath(d) != os.path.abspath(first):
                    tb.add_directory(d)
        except Exception as exc:                  # noqa: BLE001 - degrade, never crash
            self.reason = f"{type(exc).__name__}: {exc}"
            if tb is not None:
                with contextlib.suppress(Exception):
                    tb.close()
            return

        self._tb = tb
        self.enabled = True
        self.max_pieces = infer_max_pieces(names)
        self.has_dtz = _has_dtz(names)

    # ------------------------------------------------------------- probing ----
    def probe_root(self, board: chess.Board):
        """Exact root move/value, or None when the position is not covered."""
        if not self.enabled or not is_probeable(board, self.max_pieces):
            return None
        if not any(True for _ in board.legal_moves):
            return None
        return choose_root_move(board, self._tb.probe_wdl,
                                self._tb.probe_dtz if self.has_dtz else None)

    def probe_wdl_value(self, board: chess.Board) -> float | None:
        """Exact leaf value (+1/0/-1) or None when the position is not covered."""
        if not self.enabled or not is_probeable(board, self.max_pieces):
            return None
        try:
            wdl = self._tb.probe_wdl(board)
        except KeyError:
            return None
        dtz = None
        if self.has_dtz:
            try:
                dtz = self._tb.probe_dtz(board)
            except KeyError:
                dtz = None
        return wdl_value(clock_adjusted_wdl(wdl, dtz, board.halfmove_clock))

    # ------------------------------------------------------------ lifecycle ----
    def close(self) -> None:
        if self._tb is not None:
            with contextlib.suppress(Exception):
                self._tb.close()
            self._tb = None
        self.enabled = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self) -> str:
        if self.enabled:
            return (f"SyzygyTablebase(paths={self.paths!r}, max_pieces={self.max_pieces}, "
                    f"dtz={self.has_dtz})")
        return f"SyzygyTablebase(disabled, paths={self.paths!r}, reason={self.reason!r})"
