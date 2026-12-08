"""DAgger step B: Stockfish oracle labeling.

Turns a `dagger_collect` harvest (JSONL of FENs + full move prefixes) into an
immutable training shard in the exact format `train.py` / `Positions` consume:

  x.u8   (n, 18, 8, 8) uint8    canonical side-to-move board encoding
  y.i32  (n,)          int32    SF best-move class index (move_to_index)
  v.f4   (n,)          float32  tanh(cp / 400) POV side to move, mates clamped to +-1.0
  meta.json                     {"n": n, ...provenance}

Stockfish runs as `--jobs` single-threaded processes (Threads=1 -> deterministic),
each labelling its own chunk; results stream back in harvest order, so a shard is
reproducible. When a row carries its game's move prefix ("start" + "moves"), the
worker replays it first so Stockfish sees the real history (repetition and the
50-move rule are history-dependent: AGENTS.md invariant 4).

The round directory is write-once: it is never appended to or overwritten. A
sidecar `divergence.jsonl` keeps Lapis vs Stockfish disagreement per position
(SF best move, SF cp, Lapis value/top move) for analysis; train.py ignores it.

Run:
  uv run python -m chessbot.dagger_label --engine "$SF" --round auto --jobs 8
"""
import argparse
import json
import math
import multiprocessing as mp
import queue
import re
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

import chess
import chess.engine
import numpy as np
from tqdm import tqdm

from .encoding import encode_board, move_to_index


MATE_CP = 9000          # |cp| at/after which a score is treated as a forced mate


def value_target(cp, mate):
    """Dense value target in [-1, 1] from the side-to-move's perspective.

    Forced mates (a mate distance, or |cp| past MATE_CP) map to exactly +-1.0; quiet
    scores use tanh(cp / 400), the same mapping preprocess.py / sf_label.py use.
    """
    if mate is not None:
        return 1.0 if mate > 0 else -1.0
    if cp >= MATE_CP:
        return 1.0
    if cp <= -MATE_CP:
        return -1.0
    return math.tanh(cp / 400.0)


def label_board(board, info):
    """One Stockfish analysis -> the (x, y, v) row plus the raw score, or None.

    `info` is the dict from engine.analyse (with "score" and "pv"); the score is read
    from the side to move's point of view, exactly like sf_label.py.
    """
    pv, score = info.get("pv"), info.get("score")
    if not pv or score is None:
        return None
    score = score.pov(board.turn)
    mate = score.mate()
    cp = None if mate is not None else score.score()
    return dict(x=encode_board(board).tobytes(),
                y=move_to_index(pv[0], board.turn),
                v=value_target(cp, mate),
                cp=cp, mate=mate, move=pv[0].uci())


# Worker state: one Stockfish process per worker, created once by the Pool initializer.
_ENGINE = None
_LIMIT = None


def _init_worker(engine_cmd, hash_mb, nodes, depth):
    """Threads=1 keeps analysis deterministic and lets --jobs processes use the cores."""
    global _ENGINE, _LIMIT
    _ENGINE = chess.engine.SimpleEngine.popen_uci(engine_cmd)
    cfg = {}
    if "Threads" in _ENGINE.options:
        cfg["Threads"] = 1
    if "Hash" in _ENGINE.options:
        cfg["Hash"] = hash_mb
    if cfg:
        _ENGINE.configure(cfg)
    _LIMIT = chess.engine.Limit(depth=depth) if depth else chess.engine.Limit(nodes=nodes)


def _label_one(payload):
    """Worker entry point: replay the row's history, label it, return the row or None."""
    fen, start, moves = payload
    try:
        if start and moves is not None:
            board = chess.Board(start)
            for uci in moves.split():
                board.push(chess.Move.from_uci(uci))
            if board.fen() != fen:              # defensive: a bad prefix -> fresh board
                board = chess.Board(fen)
        else:
            board = chess.Board(fen)
        return label_board(board, _ENGINE.analyse(board, _LIMIT))
    except Exception:                           # one bad row must not kill the run
        return None


def shutdown_engine():
    """Close the worker's Stockfish process (python-chess runs its loop in a thread)."""
    global _ENGINE
    if _ENGINE is not None:
        try:
            _ENGINE.quit()
            _ENGINE.close()
        except Exception:
            pass
        _ENGINE = None


def _worker_loop(engine_cmd, hash_mb, nodes, depth, tasks, results):
    """One labelling process: a single engine, tasks until None, then a clean quit.

    python-chess drives UCI on a background thread, so a worker that merely returned from
    its task would never exit; quitting the engine here lets the process end (and never
    leaves an orphaned Stockfish behind).
    """
    _init_worker(engine_cmd, hash_mb, nodes, depth)
    try:
        while True:
            item = tasks.get()
            if item is None:
                break
            i, payload = item
            results.put((i, _label_one(payload)))
    finally:
        shutdown_engine()


def select_records(records, limit=None, prioritize=False):
    """Trim the harvest: uncertainty-first when --prioritize, else file order."""
    if prioritize:
        # A low top-move share means Lapis was unsure where to go: the most useful
        # rows for DAgger. Rows without a share (raw-policy harvests) go last.
        records = sorted(records, key=lambda r: (r.get("share") is None,
                                                 r.get("share") if r.get("share") is not None else 1.0))
    if limit is not None:
        records = records[:limit]
    return records


def _latest_round(harvest_dir):
    n = 0
    for p in harvest_dir.glob("round_*.jsonl"):
        m = re.fullmatch(r"round_(\d+)\.jsonl", p.name)
        if m:
            n = max(n, int(m.group(1)))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="Stockfish command/path")
    ap.add_argument("--round", default="auto", help="round NN (auto = latest harvest)")
    ap.add_argument("--root", default="data/dagger", help="harvest/round root directory")
    ap.add_argument("--harvest", default=None, help="override the harvest JSONL path")
    ap.add_argument("--out", default=None, help="override the shard directory")
    ap.add_argument("--nodes", type=int, default=20000, help="Stockfish nodes per label")
    ap.add_argument("--depth", type=int, default=None, help="depth limit (overrides --nodes)")
    ap.add_argument("--jobs", type=int, default=4, help="Stockfish processes (Threads=1 each)")
    ap.add_argument("--hash", type=int, default=64, help="hash MB per Stockfish process")
    ap.add_argument("--limit", type=int, default=None, help="label at most this many rows")
    ap.add_argument("--prioritize", action="store_true",
                    help="rank rows by Lapis uncertainty (low top-move share) first")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    root = Path(args.root)
    if args.harvest:
        harvest = Path(args.harvest)
        m = re.search(r"round_(\d+)", harvest.name)
        rnd = int(m.group(1)) if m else (0 if args.round == "auto" else int(args.round))
    elif args.round == "auto":
        rnd = _latest_round(root / "harvest")
        if not rnd:
            raise SystemExit(f"no round_*.jsonl harvests under {root / 'harvest'}")
        harvest = root / "harvest" / f"round_{rnd:02d}.jsonl"
    else:
        rnd = int(args.round)
        harvest = root / "harvest" / f"round_{rnd:02d}.jsonl"
    out = Path(args.out) if args.out else root / f"round_{rnd:02d}"
    if not harvest.exists():
        raise SystemExit(f"harvest not found: {harvest}")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out} (round shards are immutable; "
                         f"use a new --round or delete it first)")

    records = []
    with open(harvest) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{harvest}:{ln}: bad JSON ({exc})")
            if "fen" not in rec:
                raise SystemExit(f"{harvest}:{ln}: missing 'fen'")
            records.append(rec)
    total = len(records)
    records = select_records(records, args.limit, args.prioritize)
    if not records:
        raise SystemExit(f"{harvest}: nothing to label")
    order = "uncertainty-first" if args.prioritize else "file order"
    print(f"{harvest}: {total:,} harvested, labelling {len(records):,} ({order})")

    out.mkdir(parents=True)
    engine_cmd = shlex.split(args.engine)
    payloads = [(r["fen"], r.get("start"), r.get("moves")) for r in records]
    n = skipped = 0
    t0 = time.time()
    with open(out / "x.u8", "wb") as fx, open(out / "y.i32", "wb") as fy, \
            open(out / "v.f4", "wb") as fv, open(out / "divergence.jsonl", "w") as fd:
        pending, cursor = {}, 0                 # rows wait here until their turn (worker order)

        def drain():
            """Write every row from `cursor` onward that has already arrived."""
            nonlocal n, skipped, cursor
            while cursor in pending:
                row = pending.pop(cursor)
                if row is None:
                    skipped += 1
                else:
                    rec = records[cursor]
                    fx.write(row["x"])
                    fy.write(np.int32(row["y"]).tobytes())
                    fv.write(np.float32(row["v"]).tobytes())
                    fd.write(json.dumps(dict(
                        fen=rec["fen"], sf_move=row["move"], sf_cp=row["cp"],
                        sf_mate=row["mate"], sf_value=row["v"],
                        lapis_value=rec.get("value"), lapis_top=rec.get("top"),
                        agree=(rec.get("top") == row["move"]),
                    )) + "\n")
                    n += 1
                cursor += 1

        bar = tqdm(total=len(payloads), desc="label")
        if args.jobs > 1:
            # Ordered hand-off: each worker labels its own chunk and the parent reassembles
            # the rows by index, so a shard is reproducible regardless of scheduling.
            ctx = mp.get_context()
            tasks, results_q = ctx.Queue(), ctx.Queue()
            procs = [ctx.Process(target=_worker_loop, daemon=True,
                                 args=(engine_cmd, args.hash, args.nodes, args.depth,
                                       tasks, results_q))
                     for _ in range(min(args.jobs, len(payloads)))]
            for p in procs:
                p.start()
            for i, payload in enumerate(payloads):
                tasks.put((i, payload))
            for _ in procs:
                tasks.put(None)
            received = 0
            while received < len(payloads):
                try:
                    i, row = results_q.get(timeout=120)
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        raise SystemExit("labelling workers exited early; check --engine")
                    continue
                pending[i] = row
                received += 1
                drain()
                bar.update(1)
            for p in procs:
                p.join(timeout=30)
                if p.is_alive():                # an engine that ignored quit
                    p.terminate(); p.join()
        else:
            _init_worker(engine_cmd, args.hash, args.nodes, args.depth)
            try:
                for i, payload in enumerate(payloads):
                    pending[i] = _label_one(payload)
                    drain()
                    bar.update(1)
            finally:
                shutdown_engine()
        bar.close()

    dt = time.time() - t0
    limit_label = f"depth {args.depth}" if args.depth else f"nodes {args.nodes}"
    meta = dict(n=n, round=rnd, engine=args.engine, nodes=None if args.depth else args.nodes,
                depth=args.depth, jobs=args.jobs, hash=args.hash, harvest=str(harvest),
                limit=args.limit, prioritize=args.prioritize, skipped=skipped,
                created=datetime.now().isoformat(timespec="seconds"), seconds=round(dt, 1))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    rate = n / dt if dt else 0.0
    print(f"{out}: {n:,} labelled positions ({skipped} skipped) in {dt:.1f}s "
          f"({rate:.1f} pos/s, {args.jobs} job(s), {limit_label})")


if __name__ == "__main__":
    main()

