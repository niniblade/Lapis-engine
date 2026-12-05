"""A minimal UCI engine server for the bot, so it can be driven by cutechess-cli, the python
eval harness, or a Lichess bot runner. Reads UCI on stdin, writes to stdout.

Run:  uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --sims 200

How `go` is interpreted (an explicit `go` limit always beats the command-line defaults):
  go movetime T     T is in MILLISECONDS (UCI standard) -> search until T ms elapsed
  go nodes N        N simulations                       -> (one simulation == one "node")
  go wtime.. btime  clock given -> budget = remaining/30 + increment/2 (never > 40% of clock)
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
from .search import MCTS, pick

MIN_SIMS = 16
UNLIMITED = 10 ** 9


def load_model(ckpt, device):
    import torch
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model


class UciServer:
    def __init__(self, model, device, sims, c_puct, movetime=None, nodes=None, search="simple",
                 batch_size=16, reuse=True, dtype=None):
        """movetime is in SECONDS here (command-line convention); UCI `go movetime` is ms.
        search: "simple" (original MCTS) or "batched" (batched leaf evaluation).
        reuse:  keep the tree between `go` commands (the played line becomes the new root).
        dtype:  inference precision (None/"auto": fp16 on CUDA, fp32 elsewhere).
        """
        self.mcts = MCTS(model, device, sims, c_puct, batch_size=batch_size,
                         batched=(search == "batched"), reuse=reuse, dtype=dtype)
        self.board = chess.Board()
        self.movetime = movetime
        self.nodes = nodes
        self.search_mode = search

    # ------------------------------------------------------------------ protocol
    def handle(self, line: str) -> None:
        parts = line.split()
        cmd = parts[0] if parts else ""
        if cmd == "uci":
            print("id name chessbot")
            print("id author tiel-coder")
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            self.board = chess.Board()
            self.mcts.clear_tree()
        elif cmd == "position":
            self._set_position(parts[1:])
        elif cmd == "go":
            self._go(parts[1:])
        elif cmd == "quit":
            sys.exit(0)
        # setoption / stop / ponderhit / debug ... -> ignored (search is synchronous)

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
        """-> dict with movetime (SECONDS), nodes, and clock values (seconds)."""
        out = {}
        keys = {"movetime": 1e-3, "wtime": 1e-3, "btime": 1e-3, "winc": 1e-3, "binc": 1e-3,
                "nodes": 1, "movestogo": 1}
        i = 0
        while i < len(toks):
            t = toks[i]
            if t in keys and i + 1 < len(toks):
                try:
                    out[t] = float(toks[i + 1]) * keys[t]
                except ValueError:
                    pass
                i += 2
            else:
                i += 1
        return out

    def _budget(self, g):
        """Resolve (seconds or None, sims cap) from the go parameters, then the defaults."""
        seconds = g.get("movetime")
        nodes = int(g["nodes"]) if "nodes" in g else None
        if seconds is None and nodes is None:
            me, inc = ("wtime", "winc") if self.board.turn == chess.WHITE else ("btime", "binc")
            if me in g:
                left, plus = g[me], g.get(inc, 0.0)
                seconds = min(left / g.get("movestogo", 30) + plus / 2, 0.4 * left)
                seconds = max(seconds, 0.01)
        if seconds is None and nodes is None:           # bare `go`: command-line defaults
            seconds, nodes = self.movetime, self.nodes
            if seconds is None and nodes is None:
                nodes = self.mcts.sims
        return seconds, nodes

    def _go(self, toks: list[str]):
        legal = list(self.board.legal_moves)
        if not legal:
            print("bestmove 0000", flush=True)
            return
        if len(legal) == 1:
            print(f"bestmove {legal[0].uci()}", flush=True)
            return
        seconds, nodes = self._budget(self._parse_go(toks))
        sims = nodes if nodes is not None else UNLIMITED
        t0 = time.time()
        # stop() is purely time based; search() ignores it until MIN_SIMS simulations are done
        # (it is polled per simulation in simple mode and per batch in batched mode).
        stop = (lambda: time.time() - t0 >= seconds) if seconds is not None else None
        before = self.mcts.stats["reused_visits"]
        root = self.mcts.search(self.board, sims=sims, stop=stop, min_sims=MIN_SIMS,
                                batched=(self.search_mode == "batched"))
        dt = max(time.time() - t0, 1e-6)
        # Visits carried over by tree reuse are free, so nodes/nps report only this move's work.
        reused = self.mcts.stats["reused_visits"] - before
        n = max(0, sum(c.n for c in root.children.values()) - reused)
        best = pick(root, 0.0)
        v = max(-0.999, min(0.999, root.q()))
        cp = int(400 * math.atanh(v))
        print(f"info nodes {n} time {int(dt * 1000)} nps {int(n / dt)} "
              f"score cp {cp} pv {best.uci()}", flush=True)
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
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    srv = UciServer(model, device, args.sims, args.cpuct, movetime=args.movetime,
                    nodes=args.nodes, search=args.search, batch_size=args.batch_size,
                    reuse=args.reuse, dtype=args.fp16)
    for line in sys.stdin:
        line = line.strip()
        if line:
            srv.handle(line)


if __name__ == "__main__":
    main()
