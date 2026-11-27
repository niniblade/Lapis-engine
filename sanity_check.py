"""Run after ANY encoding change:  uv run python sanity_check.py"""
import random
import chess
import numpy as np
from chessbot.encoding import (NUM_MOVES, encode_board, index_to_move,
                               legal_mask, move_to_index)

SPECIAL = [
    "1n1n4/2P5/8/8/8/8/8/k1K5 w - - 0 1",            # white under/queen promotions + captures
    "k1K5/8/8/8/8/8/2p5/1N1N4 b - - 0 1",            # same for black
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",          # castling, white
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",          # castling, black
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",             # en passant
]

def check(b):
    moves = list(b.legal_moves)
    idxs = []
    for m in moves:
        i = move_to_index(m, b.turn)
        assert 0 <= i < NUM_MOVES
        assert index_to_move(i, b) == m, (b.fen(), m)
        idxs.append(i)
    assert len(set(idxs)) == len(moves), "two moves share one index"
    assert legal_mask(b).sum() == len(moves)
    mb = b.mirror()
    assert np.array_equal(encode_board(b), encode_board(mb)), ("mirror symmetry", b.fen())
    for m in moves:  # mirrored move must have the SAME class index
        mm = chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square),
                        promotion=m.promotion)
        assert move_to_index(m, b.turn) == move_to_index(mm, mb.turn)

def main():
    rng = random.Random(0)
    n = 0
    for fen in SPECIAL:
        check(chess.Board(fen)); n += 1
    for _ in range(300):
        b = chess.Board()
        for _ in range(rng.randint(0, 160)):
            if b.is_game_over(): break
            check(b); n += 1
            b.push(rng.choice(list(b.legal_moves)))
    print(f"OK - {n} positions checked, NUM_MOVES={NUM_MOVES}")

if __name__ == "__main__":
    main()
