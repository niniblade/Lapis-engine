"""A minimal UCI engine server for the bot, so it can be driven by cutechess-cli, the python
eval harness, or a Lichess bot runner. Reads UCI on stdin, writes to stdout.

Run:  uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --sims 200

How `go` is interpreted (an explicit `go` limit always beats the command-line defaults):
  go movetime T     T is in MILLISECONDS (UCI standard) -> search exactly until T ms elapsed
  go nodes N        N simulations                       -> (one simulation == one "node")
  go wtime.. btime  clock given -> dynamic time management (see chessbot/time_manager.py):
                    a soft limit (stop early once the best move is clearly ahead) and a hard
                    limit (never exceed it), from the remaining clock, the increment and an
                    estimate of the moves left; low on time it panics (fewer sims, batch size 1)
  go / go infinite  -> the defaults below: --movetime (seconds) > --nodes > --sims
If both movetime and nodes are given, whichever limit is hit first stops the search.
A minimum of MIN_SIMS simulations is always run so a tiny time budget still gives a real move,
and a position with a single legal move is played immediately.

Tree reuse is on by default: the subtree under the move actually played is kept for the next
`go`, so the previous search is not thrown away (pass --no-reuse to search every move from
scratch).  `--sims`/`go nodes` mean "new simulations" for the move being played, and
`info nodes/nps` count those new simulations (the tree itself can be larger).

Half precision (`--fp16`, default on CUDA) runs the network under torch.autocast; `--no-fp16`
forces float32. On CPU the default is float32 (fp16 autocast is usually slower there).
"""
import argparse
import math
import sys
import time

import chess

from .model import build_model
from .search import MCTS, clear_winner, pick
from .syzygy import SyzygyTablebase, default_syzygy_path
from .time_manager import allocate, parse_go

MIN_SIMS = 16
UNLIMITED = 10 ** 9


def load_model(ckpt, device):
    import torch
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model


def parse_setoption(toks: list[str]):
    """`setoption name X value Y Z` -> (name, value); value may contain spaces."""
    if not toks or toks[0].lower() != "name":
        return None, None
    lower = [t.lower() for t in toks]
    vi = lower.index("value") if "value" in lower else len(toks)
    name = " ".join(toks[1:vi])
    value = " ".join(toks[vi + 1:]) if vi < len(toks) else ""
    return name, value


class UciServer:
    def __init__(self, model, device, sims, c_puct, movetime=None, nodes=None, search="simple",
                 batch_size=16, reuse=True, dtype=None, syzygy_path=None):
        """movetime is in SECONDS here (command-line convention); UCI `go movetime` is ms.
        search: "simple" (original MCTS) or "batched" (batched leaf evaluation).
        reuse:  keep the tree between `go` commands (the played line becomes the new root).
        dtype:  inference precision (None/"auto": fp16 on CUDA, fp32 elsewhere).
        syzygy_path: an explicit tablebase path.  None disables tablebases here (main()
        resolves --syzygy-path / SYZYGY_PATH / assets/syzygy); an empty `setoption` value
        disables them at runtime.
        """
        self.syzygy_path = syzygy_path or None
        self.syzygy = SyzygyTablebase(self.syzygy_path) if self.syzygy_path else None
        self.mcts = MCTS(model, device, sims, c_puct, batch_size=batch_size,
                         batched=(search == "batched"), reuse=reuse, dtype=dtype,
                         syzygy=self.syzygy)
        self.board = chess.Board()
        self.movetime = movetime
        self.nodes = nodes
        self.search_mode = search
        self._sps = 1000.0                         # conservative sims/s, updated from `info nps`

    # ------------------------------------------------------------------ protocol
    def handle(self, line: str) -> None:
        parts = line.split()
        cmd = parts[0] if parts else ""
        if cmd == "uci":
            print("id name chessbot")
            print("id author tiel-coder")
            default = self.syzygy_path or ""
            print(f"option name SyzygyPath type string default {default}".rstrip())
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "setoption":
            self._setoption(parts[1:])
        elif cmd == "ucinewgame":
            self.board = chess.Board()
            self.mcts.clear_tree()
        elif cmd == "position":
            self._set_position(parts[1:])
        elif cmd == "go":
            self._go(parts[1:])
        elif cmd == "quit":
            if self.syzygy is not None:
                self.syzygy.close()
            sys.exit(0)
        # stop / ponderhit / debug ... -> ignored (search is synchronous)

    def _setoption(self, toks: list[str]):
        name, value = parse_setoption(toks)
        if name is not None and name.lower() == "syzygypath":
            self.set_syzygy_path(value)

    def set_syzygy_path(self, path: str | None):
        """(Re)load tablebases from `path`; an empty value disables them."""
        path = (path or "").strip()
        if self.syzygy is not None:
            self.syzygy.close()
        self.syzygy_path = path or None
        self.syzygy = SyzygyTablebase(self.syzygy_path) if self.syzygy_path else None
        self.mcts.syzygy = self.syzygy
        if self.syzygy is None:
            print("info string syzygy disabled", flush=True)
        elif self.syzygy.enabled:
            kind = "WDL+DTZ" if self.syzygy.has_dtz else "WDL"
            print(f"info string syzygy {self.syzygy_path} "
                  f"({self.syzygy.max_pieces} pieces, {kind})", flush=True)
        else:
            print(f"info string syzygy {self.syzygy_path} unavailable: {self.syzygy.reason}",
                  flush=True)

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

    def _go(self, toks: list[str]):
        legal = list(self.board.legal_moves)
        if not legal:
            print("bestmove 0000", flush=True)
            return
        if len(legal) == 1:
            print(f"bestmove {legal[0].uci()}", flush=True)
            return
        budget = self._budget(self._parse_go(toks))
        sims = budget.sims if budget.sims is not None else UNLIMITED
        t0 = time.time()
        # stop() is the hard limit; early_stop() is the soft limit and only fires when the top
        # move is already decided. Both are ignored until budget.min_sims simulations are done.
        stop = (lambda: time.time() - t0 >= budget.hard) if budget.hard is not None else None
        early = None
        if budget.early_stop:
            soft = budget.soft
            early = lambda root: time.time() - t0 >= soft and clear_winner(root)
        before = self.mcts.stats["reused_visits"]
        tb_before = self.mcts.stats.get("tb_hits", 0)
        tb_root_before = self.mcts.stats.get("tb_root_hits", 0)
        root = self.mcts.search(self.board, sims=sims, stop=stop, min_sims=budget.min_sims,
                                batched=(self.search_mode == "batched"), early_stop=early,
                                batch_size=1 if budget.panic else None)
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
        v = max(-0.999, min(0.999, root.q()))
        cp = int(400 * math.atanh(v))
        tb = f" tbhits {tb_hits}" if tb_hits else ""
        depth = " depth 1" if tb_root else ""
        print(f"info{depth} nodes {n} time {int(dt * 1000)} nps {int(n / dt)} "
              f"score cp {cp}{tb} pv {best.uci()}", flush=True)
        print("bestmove", best.uci(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=200, help="default simulations for a bare `go`")
    ap.add_argument("--cpuct", type=float, default=1.5)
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
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    syzygy_path = args.syzygy_path if args.syzygy_path is not None else default_syzygy_path()
    srv = UciServer(model, device, args.sims, args.cpuct, movetime=args.movetime,
                    nodes=args.nodes, search=args.search, batch_size=args.batch_size,
                    reuse=args.reuse, dtype=args.fp16, syzygy_path=syzygy_path)
    if syzygy_path is not None:
        if srv.syzygy is not None and srv.syzygy.enabled:
            kind = "WDL+DTZ" if srv.syzygy.has_dtz else "WDL"
            print(f"syzygy: {syzygy_path} ({srv.syzygy.max_pieces} pieces, {kind})",
                  file=sys.stderr)
        else:
            reason = srv.syzygy.reason if srv.syzygy is not None else "not configured"
            print(f"syzygy: disabled ({reason})", file=sys.stderr)
    for line in sys.stdin:
        line = line.strip()
        if line:
            srv.handle(line)


if __name__ == "__main__":
    main()
