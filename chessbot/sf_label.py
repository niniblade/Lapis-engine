"""Stockfish distillation / DAgger-style data generation.

The bot plays games (so we visit the positions IT actually reaches, including the bad ones
human databases never contain). Stockfish labels every position with its best move (policy
target) and evaluation (value target). Output has the same format as `preprocess`, so you can
train on  --data data/processed data/sf1 ...

uv run python -m chessbot.sf_label --engine "$SF" --ckpt checkpoints/best.pt --out data/sf1 --games 500
Run several copies with different --out/--seed to use more CPU cores.
"""
import argparse, json, math, os, random
from pathlib import Path
import chess, chess.engine
import numpy as np
import torch
from tqdm import tqdm
from .encoding import encode_board, encode_input, move_to_index, pick_move
from .model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="data/sf1")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--nodes", type=int, default=20000, help="Stockfish nodes per label")
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature of the bot's own moves")
    ap.add_argument("--eps", type=float, default=0.05, help="chance the Stockfish side plays a random move")
    ap.add_argument("--random-opening", type=int, default=6, help="max random plies at the start")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--resign-cp", type=int, default=1500, help="end the game when |eval| exceeds this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    engine.configure({"Threads": 1, "Hash": 64})
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    with open(out / "x.u8", "ab") as fx, open(out / "y.i32", "ab") as fy, open(out / "v.f4", "ab") as fv:
        for g in tqdm(range(args.games), desc="games"):
            board = chess.Board()
            bot = chess.WHITE if g % 2 == 0 else chess.BLACK
            for _ in range(random.randint(0, args.random_opening)):
                if board.is_game_over(): break
                board.push(random.choice(list(board.legal_moves)))
            while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                info = engine.analyse(board, chess.engine.Limit(nodes=args.nodes))
                best = info["pv"][0]
                cp = info["score"].pov(board.turn).score(mate_score=10000)
                fx.write(encode_board(board).tobytes())
                fy.write(np.int32(move_to_index(best, board.turn)).tobytes())
                fv.write(np.float32(math.tanh(cp / 400)).tobytes())
                if abs(cp) > args.resign_cp:
                    break
                if board.turn == bot:                       # the bot's own (possibly bad) choice
                    with torch.inference_mode():
                        x = torch.from_numpy(encode_input(board)).unsqueeze(0).to(device)
                        logits = model(x)[0][0].float().cpu().numpy()
                    mv = pick_move(logits, board, args.temp)
                elif random.random() < args.eps:
                    mv = random.choice(list(board.legal_moves))
                else:
                    mv = best
                board.push(mv)
    engine.quit()
    n = os.path.getsize(out / "y.i32") // 4
    (out / "meta.json").write_text(json.dumps({"n": n}))
    print(f"{out}: {n} labelled positions total")


if __name__ == "__main__":
    main()
