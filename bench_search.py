"""Benchmark simple vs batched search on a real checkpoint (run this on your GPU machine).

    uv run python bench_search.py --ckpt checkpoints/best.pt --sims 400
    uv run python bench_search.py --ckpt checkpoints/best.pt --sims 400 --dtype fp32,fp16

For each configuration it searches the same positions and reports simulations per second, time
per move, how often it picks the same move as the simple search, and how similar the visit
distributions are. Batching changes the search a little (that is the price of parallelism), so
the number that finally matters is strength at equal TIME; see the SPRT command printed at the end.

`--dtype` selects the inference precision (`auto` = fp16 on CUDA, fp32 elsewhere) and accepts a
comma-separated list, so one run compares float32 against fp16/bf16 side by side.
"""
import argparse
import time

import chess
import numpy as np

from chessbot.model import resolve_precision
from chessbot.search import MCTS, pick

FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R b KQkq - 0 5",
    "r2q1rk1/ppp2ppp/2n1bn2/3pp3/1b1P4/2NBPN2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    "2r2rk1/pp2bppp/2n1pn2/q2p4/3P4/2NBPN2/PP2QPPP/2RR2K1 w - - 4 14",
    "8/5pk1/6p1/8/3R4/6P1/5PK1/8 w - - 0 40",
]
CONFIGS = [("simple", dict()),
           ("batched x8", dict(batch_size=8, batched=True)),
           ("batched x16", dict(batch_size=16, batched=True)),
           ("batched x32", dict(batch_size=32, batched=True)),
           ("batched x64", dict(batch_size=64, batched=True))]


def visits(root):
    return {m.uci(): c.n for m, c in root.children.items()}


def bench(model, device, sims, fens=FENS, configs=CONFIGS, dtypes=("auto",), log=print):
    results = {}
    for dtype in dtypes:
        label = resolve_precision(device, dtype)[2]
        MCTS(model, device, 32, batched=True, dtype=dtype).search(chess.Board(fens[0]))  # warm-up
        ref = {}
        for name, kw in configs:
            t_all = n_all = same = 0; overlap = []
            for fen in fens:
                m = MCTS(model, device, sims, dtype=dtype, **kw)   # fresh cache: honest speed
                t = time.perf_counter(); root = m.search(chess.Board(fen)); t_all += time.perf_counter() - t
                n_all += sims
                if name == "simple":
                    ref[fen] = root
                else:
                    same += pick(root) == pick(ref[fen])
                    a, b = visits(root), visits(ref[fen]); overlap.append(sum(min(a[k], b[k]) for k in a) / sims)
            key = f"{name} {label}"
            results[key] = dict(sps=n_all / t_all, ms=1000 * t_all / len(fens), same=same, overlap=np.mean(overlap) if overlap else 1.0)
            r = results[key]
            log(f"{key:<18} {r['sps']:8.0f} sims/s  {r['ms']:7.0f} ms/move  "
                f"{'(reference)' if name == 'simple' else f'same best move {same}/{len(fens)}, visit overlap {r['overlap']:.0%}'}")
    return results


def main():
    import torch
    from chessbot.play import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--dtype", default="auto",
                    help="inference precision: auto, fp32, fp16, bf16 "
                         "(comma-separated to compare, e.g. fp32,fp16)")
    args = ap.parse_args()
    dtypes = [d.strip() for d in args.dtype.split(",") if d.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seen, uniq = set(), []
    for d in dtypes:                       # "auto" and "fp16" are the same row on CUDA
        label = resolve_precision(device, d)[2]
        if label not in seen:
            seen.add(label); uniq.append(d)
    dtypes = uniq
    model = load_model(args.ckpt, device)
    print(f"{args.ckpt} on {device}, {args.sims} sims per position, {len(FENS)} positions, "
          f"dtype {','.join(dtypes)}\n")
    res = bench(model, device, args.sims, dtypes=dtypes)
    best = max((k for k in res if not k.startswith("simple")), key=lambda k: res[k]["sps"])
    base = f"simple {resolve_precision(device, dtypes[0])[2]}"
    print(f"\nfastest: {best} ({res[best]['sps'] / res[base]['sps']:.1f}x the simple search)")
    print("\nDoes the speedup turn into strength? Play batched against simple at EQUAL TIME, same weights:\n"
          f"  uv run python -m chessbot.eval --ckpt {args.ckpt} --opp-ckpt {args.ckpt} \\\n"
          "      --search batched --search2 simple --mode time --movetime 0.5 \\\n"
          "      --games 200 --book assets/book.pgn --sprt 0 15")


if __name__ == "__main__":
    main()
