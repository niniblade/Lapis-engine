import math
import argparse
import chess, chess.engine
import torch
from .encoding import encode_input, pick_move
from .model import autocast, build_model
from .search import MCTS


def load_model(ckpt, device):
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model


def make_mover(model, device, sims, c_puct, search="simple", batch_size=16, reuse=True, dtype=None):
    """Returns f(board, temperature) -> move.  sims=0: raw policy.  sims>0: MCTS.
    search: "simple" (original MCTS) or "batched" (batched leaf evaluation).
    reuse:  keep the tree between moves (the played line becomes the new root).
    dtype:  inference precision (None/"auto": fp16 on CUDA, fp32 elsewhere).
    """
    mcts = (MCTS(model, device, sims, c_puct, batch_size=batch_size, batched=(search == "batched"),
                 reuse=reuse, dtype=dtype)
            if sims > 0 else None)

    @torch.inference_mode()
    def mover(board, temperature):
        if mcts is not None:
            return mcts.choose(board, temperature)
        x = torch.from_numpy(encode_input(board)).unsqueeze(0).to(device)
        with autocast(device, dtype):
            logits = model(x)[0][0].float().cpu().numpy()
        return pick_move(logits, board, temperature)
    return mover


def vs_human(mover, args):
    board = chess.Board()
    human = chess.WHITE if args.color == "white" else chess.BLACK
    while not board.is_game_over(claim_draw=True):
        print(board, "\n")
        if board.turn == human:
            try:
                s = input("your move (e.g. e4 or e2e4): ")
                try: mv = board.parse_san(s)
                except ValueError: mv = chess.Move.from_uci(s)
                if mv not in board.legal_moves: raise ValueError
            except (ValueError, chess.InvalidMoveError):
                print("illegal, try again"); continue
        else:
            mv = mover(board, args.temperature)
            print("bot plays:", board.san(mv))
        board.push(mv)
    print("result:", board.result())


def vs_stockfish(mover, args):
    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    print("engine:", engine.id.get("name", "?"))
    if args.elo:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": args.elo})
        label = f"UCI_Elo {args.elo}"
    else:
        engine.configure({"Skill Level": args.skill})
        label = f"Skill {args.skill}"

    w = d = l = 0
    for g in range(args.games):
        board = chess.Board()
        bot = chess.WHITE if g % 2 == 0 else chess.BLACK
        while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
            if board.turn == bot:
                t = args.opening_temp if board.ply() < args.opening_plies else args.temperature
                mv = mover(board, t)
            else:
                mv = engine.play(board, chess.engine.Limit(time=args.movetime)).move
            board.push(mv)

        r = board.result(claim_draw=True)
        if r == "*":                      # hit the ply cap -> count as draw
            r = "1/2-1/2"
        bot_win  = "1-0" if bot == chess.WHITE else "0-1"
        bot_loss = "0-1" if bot == chess.WHITE else "1-0"
        w += (r == bot_win); l += (r == bot_loss); d += (r == "1/2-1/2")
        side = "white" if bot == chess.WHITE else "black"
        print(f"game {g+1}: {r}  bot={side}  (W{w}/D{d}/L{l})", flush=True)
    engine.quit()

    n = w + d + l
    score = (w + 0.5 * d) / n
    print(f"\nvs {label}: {w}W {d}D {l}L   score {score:.1%} over {n} games")
    s = (w + 0.5 * d + 0.5) / (n + 1)     # keeps the log finite at 0% / 100%
    diff = -400 * math.log10(1 / s - 1)
    if args.elo:
        print(f"rough Elo ≈ {args.elo + diff:.0f}  (Stockfish-limited scale)")
    else:
        print(f"performance difference vs this setting: {diff:+.0f} Elo")
    if score in (0.0, 1.0):
        print("all-loss or all-win -> this is a BOUND, not a measurement.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--sims", type=int, default=0, help="MCTS simulations per move (0 = raw policy)")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--opening-plies", type=int, default=6)
    ap.add_argument("--opening-temp", type=float, default=1.0)
    ap.add_argument("--engine", default="stockfish", help="path to Stockfish binary")
    ap.add_argument("--elo", type=int, default=0, help="use UCI_Elo instead of Skill Level")
    ap.add_argument("--movetime", type=float, default=0.05)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--vs", choices=["human", "stockfish"], default="human")
    ap.add_argument("--color", choices=["white", "black"], default="white")
    ap.add_argument("--skill", type=int, default=0)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--search", choices=["simple", "batched"], default="simple",
                    help="search mode: simple (original MCTS) or batched (batched leaf eval)")
    ap.add_argument("--batch-size", type=int, default=16, help="leaves per network call (batched)")
    ap.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the search tree between moves (--no-reuse searches from scratch)")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
                    help="half-precision inference (default: on for CUDA, off elsewhere)")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mover = make_mover(load_model(args.ckpt, device), device, args.sims, args.cpuct, args.search,
                       args.batch_size, args.reuse, args.fp16)
    (vs_human if args.vs == "human" else vs_stockfish)(mover, args)


if __name__ == "__main__":
    main()
