"""DAgger step A: self-play rollout collection.

Plays games with the current Lapis checkpoint (MCTS, opening book, temperature +
opt-in Dirichlet root noise so games do not repeat) and records every position the
bot visits into a lightweight JSONL *harvest* that `dagger_label.py` turns into a
training shard in the exact format `train.py` / `Positions` consume.

Each harvest row:
  fen    position to label
  start  FEN the game started from (book position, or the initial position)
  moves  space-separated UCI prefix from `start` to `fen`, so the labeler can give
         Stockfish the full game history (repetition / 50-move resources are
         history-dependent: AGENTS.md invariant 4)
  hash   BLAKE2b-128 of the canonical `encode_board` bytes (dedup key)
  ply    board.ply() at the position
  side   "w" / "b" (side to move)
  value  Lapis's own root value (MCTS q, side-to-move perspective)
  top    Lapis's most-visited root move (UCI), or the policy argmax when --sims 0
  share  top move's share of the root visits (None for --sims 0)
  result final game result, filled in when the game ends
  game   game index

Guarantees:
  * Dedup by BLAKE2b over the canonical board bytes: a position and its colour
    mirror encode identically, so they collapse into one training row (correct -
    the side-to-move encoding makes them the same sample). The index is persistent
    and append-only (`data/dagger/seen.hash`), so later rounds never re-label old
    positions.
  * Trivial positions are never recorded: checkmate / stalemate / insufficient
    material / 50-move / threefold game-overs have nothing to learn.
  * Immutable output: one new `round_NN.jsonl` per run, never appended to.

Run:
  uv run python -m chessbot.dagger_collect --ckpt checkpoints/baseline_v2.pt \
      --games 200 --book assets/book.pgn --sims 100 --round auto
"""
import argparse
import hashlib
import json
import random
import re
from datetime import datetime
from pathlib import Path

import chess
import numpy as np
import torch
from tqdm import tqdm

from .encoding import encode_board, encode_input, move_to_index, pick_move
from .eval import book_for_game, load_openings_pgn
from .model import autocast, build_model
from .search import MCTS, pick
from .syzygy import SyzygyTablebase, default_syzygy_path


def position_hash(board):
    """BLAKE2b-128 of the canonical board bytes: the harvest dedup key."""
    return hashlib.blake2b(encode_board(board).tobytes(), digest_size=16).hexdigest()


def load_seen(path):
    """Persistent dedup index: one BLAKE2b hash per line (append-only)."""
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip()}


def append_seen(path, hashes):
    if hashes:
        with open(path, "a") as fh:
            fh.write("".join(h + "\n" for h in hashes))


def is_trivial(board):
    """Positions with nothing to label/learn: no legal move, or the game is over."""
    if not any(True for _ in board.legal_moves):
        return True
    return board.is_game_over(claim_draw=True)


def next_round(out_dir, spec):
    """`auto` -> one past the highest existing round_NN.jsonl; otherwise int(spec)."""
    if spec != "auto":
        return int(spec)
    n = 0
    if out_dir.exists():
        for p in out_dir.glob("round_*.jsonl"):
            m = re.fullmatch(r"round_(\d+)\.jsonl", p.name)
            if m:
                n = max(n, int(m.group(1)))
    return n + 1


def _root_stats(root):
    """(value, top move uci, top visit share) of a searched root."""
    children = root.children or {}
    if not children:
        return float(root.q()), None, None
    visits = sum(c.n for c in children.values())
    top_move, top = max(children.items(), key=lambda mc: (mc[1].n, mc[1].prior))
    return float(root.q()), top_move.uci(), (top.n / visits if visits else None)


def _raw_policy_stats(model, device, dtype, board, temperature):
    """--sims 0: one raw-policy forward. -> ((value, top, share), move)."""
    x = torch.from_numpy(encode_input(board)).unsqueeze(0).to(device)
    with torch.inference_mode(), autocast(device, dtype):
        logits, value = model(x)
    logits = logits[0].float().cpu().numpy()
    move = pick_move(logits, board, temperature)
    top = max(board.legal_moves, key=lambda m: logits[move_to_index(m, board.turn)]).uci()
    return (float(value[0]), top, None), move


def collect_game(model, device, args, seen, start_fen, game, tb=None):
    """One self-play game -> (harvest rows, new hashes, visited, skipped)."""
    board = chess.Board(start_fen)
    mcts = MCTS(model, device, args.sims, args.cpuct, batch_size=args.batch_size,
                batched=(args.search == "batched"), reuse=args.reuse, dtype=args.fp16,
                syzygy=tb)
    rows, new, hist = [], [], ""
    start_ply, visited, skipped = board.ply(), 0, 0
    while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
        diverse = board.ply() - start_ply < args.opening_plies
        noise = ((args.dirichlet, args.dirichlet_alpha)
                 if (diverse and args.dirichlet > 0) else None)
        temperature = args.opening_temp if diverse else args.temp
        if args.sims > 0:
            # A noised root must be freshly expanded, so the diverse (noised) opening
            # searches without tree reuse; afterwards reuse keeps the rollouts cheap.
            root = mcts.search(board, sims=args.sims,
                               reuse=(args.reuse and noise is None), root_noise=noise)
            move = pick(root, temperature)
            value, top, share = _root_stats(root)
        else:
            hit = tb.probe_root(board) if (tb is not None and tb.enabled) else None
            if hit is not None:
                move, value, _dtz = hit
                top, share = move.uci(), None
            else:
                (value, top, share), move = _raw_policy_stats(model, device, args.fp16, board,
                                                              temperature)
        visited += 1
        if is_trivial(board):
            skipped += 1
        else:
            h = position_hash(board)
            if h in seen:
                skipped += 1
            else:
                seen.add(h)
                new.append(h)
                rows.append(dict(fen=board.fen(), start=start_fen, moves=hist, hash=h,
                                 ply=board.ply(), side="w" if board.turn else "b",
                                 value=value, top=top, share=share, game=game))
        hist = f"{hist} {move.uci()}".strip()
        board.push(move)
    result = board.result(claim_draw=True)
    if result == "*":                       # hit --max-plies: count as a draw
        result = "1/2-1/2"
    for r in rows:
        r["result"] = result
    return rows, new, visited, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/baseline_v2.pt")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=100, help="MCTS simulations/move (0 = raw policy)")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--search", choices=["simple", "batched"], default="batched")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--book", default="assets/book.pgn",
                    help="opening-book PGN (make_book); missing/empty -> initial position")
    ap.add_argument("--book-depth", type=int, default=10)
    ap.add_argument("--opening-plies", type=int, default=8,
                    help="diverse plies after the book (high temp + Dirichlet noise)")
    ap.add_argument("--opening-temp", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.3, help="temperature after the opening")
    ap.add_argument("--dirichlet", type=float, default=0.25,
                    help="Dirichlet noise epsilon on root priors (0 = off)")
    ap.add_argument("--dirichlet-alpha", type=float, default=1.0)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", default="auto", help="round number, or auto = next free")
    ap.add_argument("--out-dir", default="data/dagger/harvest")
    ap.add_argument("--seen", default="data/dagger/seen.hash")
    ap.add_argument("--syzygy-path", default=None,
                    help="Syzygy tablebase directory for the rollouts; default: SYZYGY_PATH, then "
                         "assets/syzygy when it contains .rtbw files")
    args = ap.parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.dirichlet > 0 and args.sims == 0:
        ap.error("--dirichlet needs --sims > 0 (it perturbs MCTS root priors)")
    if args.syzygy_path is None:
        args.syzygy_path = default_syzygy_path()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])
    print(f"loaded {args.ckpt} on {device}, sims={args.sims}, search={args.search}")

    tb = SyzygyTablebase(args.syzygy_path) if args.syzygy_path else None
    if tb is not None:
        if tb.enabled:
            kind = "WDL+DTZ" if tb.has_dtz else "WDL"
            print(f"syzygy: {args.syzygy_path} ({tb.max_pieces} pieces, {kind})")
        else:
            print(f"syzygy: disabled ({tb.reason})")

    book = None
    if args.book and Path(args.book).exists():
        book = load_openings_pgn(args.book, args.book_depth, args.seed)
        print(f"book: {len(book)} unique openings from {args.book}")
    else:
        print("no opening book -> every game starts from the initial position")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rnd = next_round(out_dir, args.round)
    out = out_dir / f"round_{rnd:02d}.jsonl"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out} (harvests are immutable; "
                         f"use --round auto)")
    seen_path = Path(args.seen)
    seen_path.parent.mkdir(parents=True, exist_ok=True)
    seen = load_seen(seen_path)
    print(f"round {rnd:02d}: {len(seen):,} positions already in {seen_path}")

    total_rows = total_visited = total_skipped = 0
    try:
        with open(out, "a") as fh:
            for g in tqdm(range(args.games), desc=f"round {rnd:02d}"):
                start = book_for_game(book, g) if book else chess.Board().fen()
                rows, new, visited, skipped = collect_game(model, device, args, seen, start, g,
                                                           tb=tb)
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                append_seen(seen_path, new)
                total_rows += len(rows)
                total_visited += visited
                total_skipped += skipped
    finally:
        if tb is not None:
            tb.close()

    meta = dict(round=rnd, ckpt=args.ckpt, games=args.games, sims=args.sims,
                search=args.search, book=args.book if book else None,
                book_depth=args.book_depth, opening_plies=args.opening_plies,
                opening_temp=args.opening_temp, temp=args.temp, dirichlet=args.dirichlet,
                dirichlet_alpha=args.dirichlet_alpha, seed=args.seed, rows=total_rows,
                visited=total_visited, skipped=total_skipped,
                syzygy_path=args.syzygy_path,
                syzygy_max_pieces=tb.max_pieces if tb is not None else 0,
                created=datetime.now().isoformat(timespec="seconds"))
    (out_dir / f"round_{rnd:02d}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{out}: {total_rows:,} rows ({total_visited:,} visited, {total_skipped:,} "
          f"trivial/seen); seen index now {len(seen):,}")


if __name__ == "__main__":
    main()


