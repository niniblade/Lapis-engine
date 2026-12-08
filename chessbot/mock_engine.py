"""A deterministic fake UCI engine for the DAgger tests (no Stockfish needed).

Emits a fixed `info ... score cp ... pv ...` line and the first legal move as
`bestmove`; the score is a simple material count from the side to move's point of
view, so labelling is reproducible and meaningful enough to assert on.

Run:  python -m chessbot.mock_engine
"""
import sys

import chess

PIECES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def evaluate(board):
    """Material balance in centipawns from the side to move's point of view."""
    w = sum(v * len(board.pieces(pt, chess.WHITE)) for pt, v in PIECES.items())
    b = sum(v * len(board.pieces(pt, chess.BLACK)) for pt, v in PIECES.items())
    cp = 10 * (w - b)
    return cp if board.turn == chess.WHITE else -cp


def main():
    board = chess.Board()
    for line in sys.stdin:
        toks = line.split()
        if not toks:
            continue
        cmd = toks[0]
        if cmd == "uci":
            print("id name mock-engine")
            print("id author chessbot tests")
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            if toks[1:2] == ["startpos"]:
                board = chess.Board()
                rest = toks[2:]
            elif toks[1:2] == ["fen"]:
                after = toks[2:]
                mi = after.index("moves") if "moves" in after else len(after)
                board = chess.Board(" ".join(after[:mi]))
                rest = after[mi + 1:]
            else:
                board = chess.Board()
                rest = toks
            if rest and rest[0] == "moves":
                rest = rest[1:]
            for m in rest:
                try:
                    board.push(chess.Move.from_uci(m))
                except ValueError:
                    pass
        elif cmd == "go":
            moves = list(board.legal_moves)
            if not moves:
                print("bestmove 0000", flush=True)
                continue
            best = moves[0]
            print(f"info depth 8 score cp {evaluate(board)} pv {best.uci()}", flush=True)
            print(f"bestmove {best.uci()}", flush=True)
        elif cmd == "setoption":
            pass
        elif cmd == "quit":
            print("quit", flush=True)
            return


if __name__ == "__main__":
    main()
