"""DAgger round orchestrator: collect -> label -> train, one round at a time.

Round N:
  1. collect  self-play harvest          -> data/dagger/harvest/round_NN.jsonl
  2. label    Stockfish -> shard         -> data/dagger/round_NN/
  3. train    union of the baseline + every completed round, weighted, cosine LR
                                         -> checkpoints/dagger_round_NN.pt

The baseline Lichess shard stays in every round's mixture (anti-forgetting), the
DAgger shards are upweighted with --dagger-weight, and fine-tuning uses a gentle
schedule (cosine, --lr 2e-4 by default) so the pretrained weights are not
destabilised by a OneCycle warm-up.

Test the wiring without running anything:
  uv run python -m chessbot.dagger --stage all --round 03 --engine sf --dry-run

Run a real round:
  uv run python -m chessbot.dagger --round auto --engine "$SF" --games 200 --nodes 20000
  uv run python -m chessbot.dagger --stage train --round auto --epochs 3
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def _run(cmd, dry=False):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def next_round(root):
    """One past the highest round seen as either a harvest file or a shard directory."""
    n = 0
    if (root / "harvest").exists():
        for p in (root / "harvest").glob("round_*.jsonl"):
            m = re.fullmatch(r"round_(\d+)\.jsonl", p.name)
            if m:
                n = max(n, int(m.group(1)))
    if root.exists():
        for p in root.iterdir():
            m = re.fullmatch(r"round_(\d+)", p.name)
            if m and p.is_dir():
                n = max(n, int(m.group(1)))
    return n + 1


def latest_harvest(root):
    n = 0
    if (root / "harvest").exists():
        for p in (root / "harvest").glob("round_*.jsonl"):
            m = re.fullmatch(r"round_(\d+)\.jsonl", p.name)
            if m:
                n = max(n, int(m.group(1)))
    return n


def rounds(root):
    """Existing round shard directories with a meta.json, sorted by round number."""
    out = []
    if root.exists():
        for p in root.iterdir():
            if p.is_dir() and re.fullmatch(r"round_\d+", p.name) and (p / "meta.json").exists():
                out.append(p)
    return sorted(out, key=lambda p: int(p.name.split("_")[1]))


def ensure_holdout(baseline, out, count=20000):
    """Create a fixed validation shard from a deterministic stride sample of `baseline`.
    Write-once: never overwrites an existing holdout."""
    if (out / "meta.json").exists():
        print(f"holdout: {out} exists, reusing")
        return out
    if out.exists():
        raise SystemExit(f"{out} exists but is not a complete holdout; delete it and re-run")
    import numpy as np
    from .dataset import Positions

    ds = Positions(str(baseline))
    idx = np.unique(np.linspace(0, len(ds) - 1, min(count, len(ds))).astype(np.int64))
    out.mkdir(parents=True)
    np.asarray(ds.x[idx]).astype(np.uint8).tofile(str(out / "x.u8"))
    np.asarray(ds.y[idx]).astype(np.int32).tofile(str(out / "y.i32"))
    np.asarray(ds.v[idx]).astype(np.float32).tofile(str(out / "v.f4"))
    (out / "meta.json").write_text(json.dumps(
        dict(n=len(idx), source=str(baseline), kind="holdout")))
    print(f"holdout: {len(idx):,} positions from {baseline} -> {out}")
    return out


# -------------------------------------------------------------------- stages
def stage_collect(args, rnd):
    cmd = [sys.executable, "-m", "chessbot.dagger_collect",
           "--ckpt", args.ckpt, "--games", str(args.games), "--sims", str(args.sims),
           "--search", args.search, "--book", args.book,
           "--book-depth", str(args.book_depth), "--opening-plies", str(args.opening_plies),
           "--opening-temp", str(args.opening_temp), "--temp", str(args.temp),
           "--dirichlet", str(args.dirichlet), "--dirichlet-alpha", str(args.dirichlet_alpha),
           "--max-plies", str(args.max_plies), "--seed", str(args.seed),
           "--round", str(rnd), "--out-dir", str(args.harvest_dir), "--seen", str(args.seen)]
    if args.fp16 is not None:
        cmd.append("--fp16" if args.fp16 else "--no-fp16")
    _run(cmd, args.dry_run)


def stage_label(args, rnd):
    cmd = [sys.executable, "-m", "chessbot.dagger_label", "--engine", args.engine,
           "--round", str(rnd), "--root", str(args.root), "--jobs", str(args.jobs),
           "--hash", str(args.hash), "--seed", str(args.seed)]
    if args.depth is not None:
        cmd += ["--depth", str(args.depth)]
    else:
        cmd += ["--nodes", str(args.nodes)]
    if args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    if args.prioritize:
        cmd.append("--prioritize")
    _run(cmd, args.dry_run)


def stage_train(args, rnd):
    shards = rounds(Path(args.root))               # D_0 U D_1 U ... (all completed rounds)
    if not shards:
        raise SystemExit(f"no completed round shards under {args.root}; run collect+label first")
    data = [str(args.baseline)] + [str(s) for s in shards]
    weights = [str(args.baseline_weight)] + [str(args.dagger_weight)] * len(shards)
    out_ckpt = args.out_ckpt or str(Path(args.ckpt_dir) / f"dagger_round_{rnd:02d}.pt")
    cmd = [sys.executable, "-m", "chessbot.train", "--data", *data, "--weights", *weights,
           "--init", args.ckpt, "--lr", str(args.lr), "--sched", args.sched,
           "--epochs", str(args.epochs), "--batch", str(args.batch), "--ckpt", out_ckpt]
    if args.holdout and not args.no_holdout:
        cmd += ["--val-data", str(args.holdout)]
    _run(cmd, args.dry_run)
    print(f"fine-tuned checkpoint: {out_ckpt}")
    print("next: evaluate it, e.g.\n"
          f"  uv run python -m chessbot.eval --ckpt {out_ckpt} --opp-ckpt {args.ckpt} "
          f"--sims 200 --games 200 --book assets/book.pgn")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "collect", "label", "train"], default="all")
    ap.add_argument("--round", default="auto")
    ap.add_argument("--root", default="data/dagger")
    ap.add_argument("--harvest-dir", default=None, help="default: <root>/harvest")
    ap.add_argument("--seen", default=None, help="default: <root>/seen.hash")
    ap.add_argument("--baseline", default="data/processed")
    ap.add_argument("--ckpt", default="checkpoints/baseline_v2.pt")
    ap.add_argument("--engine", default="stockfish")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--search", choices=["simple", "batched"], default="batched")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--book", default="assets/book.pgn")
    ap.add_argument("--book-depth", type=int, default=10)
    ap.add_argument("--opening-plies", type=int, default=8)
    ap.add_argument("--opening-temp", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--dirichlet", type=float, default=0.25)
    ap.add_argument("--dirichlet-alpha", type=float, default=1.0)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prioritize", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sched", choices=["onecycle", "cosine", "const"], default="cosine")
    ap.add_argument("--baseline-weight", type=float, default=1.0)
    ap.add_argument("--dagger-weight", type=float, default=1.0)
    ap.add_argument("--holdout", default="data/dagger/holdout")
    ap.add_argument("--holdout-count", type=int, default=20000)
    ap.add_argument("--no-holdout", action="store_true")
    ap.add_argument("--out-ckpt", default=None)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.root)
    args.harvest_dir = args.harvest_dir or str(root / "harvest")
    args.seen = args.seen or str(root / "seen.hash")
    if args.round == "auto":
        if args.stage == "label":
            rnd = latest_harvest(root)
            if not rnd:
                raise SystemExit(f"no harvest under {root / 'harvest'}; run --stage collect")
        elif args.stage == "train":
            done = rounds(root)
            rnd = int(done[-1].name.split("_")[1]) if done else 1
        else:                                  # collect/all: the next free round
            rnd = next_round(root)
    else:
        rnd = int(args.round)

    if args.stage in ("all", "collect"):
        print(f"== round {rnd:02d}: collect ==")
        stage_collect(args, rnd)
    if args.stage in ("all", "label"):
        print(f"== round {rnd:02d}: label ==")
        stage_label(args, rnd)
    if args.stage in ("all", "train"):
        print(f"== round {rnd:02d}: train ==")
        if not args.no_holdout:
            if args.dry_run:
                print(f"+ holdout: {args.holdout} (skipped in --dry-run)")
            else:
                ensure_holdout(Path(args.baseline), Path(args.holdout), args.holdout_count)
        stage_train(args, rnd)


if __name__ == "__main__":
    main()

