"""A trivial UCI engine that plays random legal moves.

Useful for smoke-testing the eval harness / cutechess setup without Stockfish, and for
quick weak-opponent sanity checks. Not for strengthening the bot.

Run:  uv run python -m chessbot.random_engine
"""
import sys
import random

import chess


def main():
    board = chess.Board()
    for line in sys.stdin:
        line = line.strip()
        toks = line.split()
        if not toks:
            continue
        cmd = toks[0]
        if cmd == "uci":
            print("id name randombot")
            print("id author tiel-coder")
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
                af = toks[2:]
                mi = af.index("moves") if "moves" in af else len(af)
                board = chess.Board(" ".join(af[:mi]))
                rest = af[mi + 1:]
            else:
                rest = toks
            for m in rest:
                try:
                    board.push(chess.Move.from_uci(m))
                except ValueError:
                    pass
        elif cmd == "go":
            mv = random.choice(list(board.legal_moves))
            print("bestmove", mv.uci(), flush=True)
        elif cmd == "quit":
            print("quit", flush=True)
            sys.exit(0)


if __name__ == "__main__":
    main()
