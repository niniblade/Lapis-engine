"""PGN -> memmap files. Run once:
uv run python -m chessbot.preprocess --pgn data/raw/xxx.pgn.zst --max-games 150000 --min-elo 1800 --use-eval
"""
import argparse, io, json, math
from pathlib import Path
import chess, chess.pgn
import numpy as np
import zstandard as zstd
from tqdm import tqdm
from .encoding import encode_board, move_to_index

RESULT = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def _elo(s):
    try: return int(s)
    except (ValueError, TypeError): return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--max-games", type=int, default=150000)
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--use-eval", action="store_true",
                    help="blend Lichess [%%eval] annotations (when present) into the value target")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    n_pos = n_games = 0
    with open(args.pgn, "rb") as fh, \
         zstd.ZstdDecompressor().stream_reader(fh) as reader, \
         open(out / "x.u8", "wb") as fx, open(out / "y.i32", "wb") as fy, \
         open(out / "v.f4", "wb") as fv:
        text = io.TextIOWrapper(reader, encoding="utf-8")
        with tqdm(total=args.max_games, desc="games") as pbar:
            while n_games < args.max_games:
                game = chess.pgn.read_game(text)
                if game is None: break
                h = game.headers
                res = RESULT.get(h.get("Result"))
                if res is None: continue
                if min(_elo(h.get("WhiteElo")), _elo(h.get("BlackElo"))) < args.min_elo:
                    continue
                board, node = game.board(), game
                while node.variations:
                    nxt = node.variation(0)
                    z = res if board.turn == chess.WHITE else -res    # outcome for side to move
                    v = z
                    if args.use_eval:
                        ev = node.eval()
                        if ev is not None:
                            cp = ev.pov(board.turn).score(mate_score=10000)
                            v = 0.5 * z + 0.5 * math.tanh(cp / 400)
                    fx.write(encode_board(board).tobytes())
                    fy.write(np.int32(move_to_index(nxt.move, board.turn)).tobytes())
                    fv.write(np.float32(v).tobytes())
                    n_pos += 1
                    board.push(nxt.move); node = nxt
                n_games += 1; pbar.update(1)

    (out / "meta.json").write_text(json.dumps({"n": n_pos}))
    print(f"{n_games} games -> {n_pos} positions ({n_pos * 1152 / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
