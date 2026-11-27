import json
import numpy as np
import chess
from chessbot.encoding import PLANES, NUM_MOVES, UNDERPROMOS

n = json.load(open("data/processed/meta.json"))["n"]
x = np.memmap("data/processed/x.u8", dtype=np.uint8, mode="r", shape=(n, PLANES, 8, 8))
y = np.memmap("data/processed/y.i32", dtype=np.int32, mode="r", shape=(n,))

print("pieces in first position:", x[0, :12].sum())   # must be 32

counts = np.bincount(y, minlength=NUM_MOVES)
for idx in counts.argsort()[::-1][:10]:
    if idx < 4096:
        f, t = divmod(int(idx), 64)
        name = chess.square_name(f) + chess.square_name(t)
    else:
        f, t, p = UNDERPROMOS[idx - 4096]
        name = chess.square_name(f) + chess.square_name(t) + chess.piece_symbol(p)
    print(f"{name}: {counts[idx] / n:.2%}")
