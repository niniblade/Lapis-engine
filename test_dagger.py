"""Regression tests for the DAgger pipeline.  Run:  uv run python test_dagger.py

Covers: value targets and mate clamping, canonical mirror dedup, the trivial-position
filter, self-play harvest collection, multi-process mock-Stockfish labelling and the
shard format, round immutability, MCTS root noise, and the train.py
--weights / --sched cosine / --val-data path.  Needs no GPU and no real Stockfish.
"""
import contextlib
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from chessbot import dagger, dagger_collect as C, dagger_label as L
from chessbot.dataset import Positions
from chessbot.encoding import (NUM_MOVES, encode_board, encode_input, index_to_move,
                               move_to_index)
from chessbot.mock_engine import evaluate as mock_eval
from chessbot.model import build_model
from chessbot.search import MCTS

N = 0
def ok(cond, msg):
    global N
    assert cond, "FAILED: " + msg
    N += 1; print("  ok -", msg)


print("value targets")
V = L.value_target
ok(V(0, None) == 0.0, "cp 0 -> 0.0")
ok(abs(V(400, None) - math.tanh(1.0)) < 1e-12, "cp 400 -> tanh(1)")
ok(abs(V(-400, None) + math.tanh(1.0)) < 1e-12, "cp -400 -> -tanh(1)")
ok(V(10000, None) == 1.0 and V(-9999, None) == -1.0, "huge cp clamps to +/-1")
ok(V(0, 2) == 1.0 and V(0, -2) == -1.0, "mate distances map to +/-1")
ok(all(-1.0 <= V(cp, None) <= 1.0 for cp in range(-20000, 20001, 500)),
   "every cp stays inside [-1, 1]")

print("label_board")
b = chess.Board()
mv = next(iter(b.legal_moves))
info = {"pv": [mv], "score": chess.engine.PovScore(chess.engine.Cp(123), chess.WHITE)}
row = L.label_board(b, info)
ok(row["x"] == encode_board(b).tobytes() and row["y"] == move_to_index(mv, b.turn),
   "x is the canonical board bytes and y the move index")
ok(abs(row["v"] - math.tanh(123 / 400)) < 1e-12 and row["cp"] == 123,
   "v follows tanh(cp / 400)")
b2 = chess.Board("7k/5ppp/8/8/8/8/8/R3K3 b - - 0 1")
info2 = {"pv": [next(iter(b2.legal_moves))],
         "score": chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE)}
ok(L.label_board(b2, info2)["v"] == -1.0, "a mate for the opponent is -1.0 from the mover's POV")
ok(L.label_board(b, {"pv": [], "score": info["score"]}) is None, "a missing PV is skipped")
ok(L.label_board(b, {"pv": [mv], "score": None}) is None, "a missing score is skipped")

print("canonical dedup")
rng = random.Random(3)

def random_boards(k):
    out = []
    while len(out) < k:
        bb = chess.Board()
        for _ in range(rng.randint(2, 40)):
            if bb.is_game_over():
                break
            bb.push(rng.choice(list(bb.legal_moves)))
        if not bb.is_game_over(claim_draw=True):
            out.append(bb)
    return out

for bb in random_boards(6):
    ok(C.position_hash(bb) == C.position_hash(bb.mirror()),
       f"a position and its mirror share one hash ({bb.fen()[:26]}...)")
    ok(C.position_hash(bb) == C.position_hash(chess.Board(bb.fen())),
       "the hash is stable across a FEN round-trip")

print("trivial positions")
ok(C.is_trivial(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")), "checkmate is trivial")
ok(C.is_trivial(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")), "stalemate is trivial")
ok(C.is_trivial(chess.Board("8/8/8/4k3/8/8/4K3/8 w - - 0 1")), "insufficient material is trivial")
ok(not C.is_trivial(chess.Board()), "the initial position is harvestable")

print("MCTS root noise")
class FakeNet:
    """Deterministic network: the policy and value are pure functions of the input tensor."""
    def __call__(self, x):
        a = x.numpy(); B = len(a)
        logits = np.empty((B, NUM_MOVES), np.float32); val = np.empty(B, np.float32)
        for i in range(B):
            seed = int(hashlib.md5(a[i].tobytes()).hexdigest()[:8], 16)
            logits[i] = np.random.default_rng(seed).normal(0, 1, NUM_MOVES)
            val[i] = np.tanh(np.random.default_rng(seed + 1).normal())
        return torch.from_numpy(logits), torch.from_numpy(val)

def root_priors(mcts, board, **kw):
    root = mcts.search(board, **kw)
    return {mv.uci(): c.prior for mv, c in root.children.items()}

b0 = chess.Board()
np.random.seed(0)
p_plain = root_priors(MCTS(FakeNet(), "cpu", sims=16, batched=True), b0, sims=16)
np.random.seed(0)
p_none = root_priors(MCTS(FakeNet(), "cpu", sims=16, batched=True), b0, sims=16, root_noise=None)
ok(p_plain == p_none, "root_noise=None leaves the priors bit-identical")
np.random.seed(0)
p_noise = root_priors(MCTS(FakeNet(), "cpu", sims=16, batched=True), b0, sims=16,
                      root_noise=(0.25, 1.0))
ok(any(abs(p_noise[k] - p_plain[k]) > 1e-9 for k in p_plain),
   "root_noise perturbs the root priors")
ok(abs(sum(p_noise.values()) - 1.0) < 1e-6, "noised priors still sum to 1")
np.random.seed(42)
p_zero = root_priors(MCTS(FakeNet(), "cpu", sims=16, batched=True), b0, sims=16,
                     root_noise=(0.0, 1.0))
ok(p_zero == p_plain, "epsilon 0 is exactly a no-op")
np.random.seed(3)
m = MCTS(FakeNet(), "cpu", sims=8, batched=True, reuse=True)
p1 = root_priors(m, b0, sims=8, root_noise=(0.3, 1.0))
p2 = root_priors(m, b0, sims=8)
ok(p1 == p2, "a reused root keeps its noised priors (noise never compounds)")

tmp = Path(tempfile.mkdtemp(dir="/tmp/opencode", prefix="dagger_"))
ckpt = tmp / "random.pt"
torch.manual_seed(0)
torch.save({"model": build_model().state_dict()}, ckpt)

print("self-play collection")
harvest = tmp / "harvest"
base_args = ["--ckpt", str(ckpt), "--out-dir", str(harvest), "--seen", str(tmp / "seen.hash"),
             "--book", "", "--sims", "0", "--max-plies", "12", "--dirichlet", "0", "--seed", "0"]
with contextlib.redirect_stdout(io.StringIO()):
    C.main(base_args + ["--games", "1", "--round", "1"])
h1 = harvest / "round_01.jsonl"
rows1 = [json.loads(line) for line in h1.read_text().splitlines() if line.strip()]
ok(len(rows1) > 0, f"a raw-policy game harvests positions ({len(rows1)})")
need = {"fen", "start", "moves", "hash", "ply", "side", "value", "top", "share", "result", "game"}
ok(need <= set(rows1[0]), "harvest rows carry the full schema")
ok(rows1[0]["side"] == "w" and rows1[0]["value"] == rows1[0]["value"],
   "the first row is white to move with a finite value")
ok(rows1[0]["share"] is None and rows1[0]["top"] in
   {m.uci() for m in chess.Board(rows1[0]["fen"]).legal_moves},
   "--sims 0 rows have no visit share but a legal top move")
ok(len({r["hash"] for r in rows1}) == len(rows1), "one row per unique position")
bad = 0
for r in rows1:
    bb = chess.Board(r["start"])
    for uci in r["moves"].split():
        bb.push(chess.Move.from_uci(uci))
    bad += bb.fen() != r["fen"]
ok(bad == 0, "each row's start+moves prefix replays to its fen")
ok(all(r["result"] == rows1[0]["result"] for r in rows1), "the result is filled in for every row")
with contextlib.redirect_stdout(io.StringIO()):
    C.main(base_args + ["--games", "1", "--round", "2"])
h2 = harvest / "round_02.jsonl"
ok(h2.exists() and h2.read_text().strip() == "",
   "replaying the same game harvests nothing (persistent dedup)")
with contextlib.redirect_stdout(io.StringIO()):
    C.main(["--ckpt", str(ckpt), "--out-dir", str(harvest), "--seen", str(tmp / "seen.hash"),
            "--book", "", "--sims", "4", "--batch-size", "4", "--max-plies", "8",
            "--dirichlet", "0.25", "--opening-plies", "4", "--seed", "1",
            "--games", "1", "--round", "3"])
rows3 = [json.loads(line) for line in (harvest / "round_03.jsonl").read_text().splitlines()
         if line.strip()]
ok(len(rows3) > 0 and all(r["share"] is not None for r in rows3),
   "MCTS harvests record the top-move visit share")
ok(all(0.0 <= r["share"] <= 1.0 for r in rows3), "shares are in [0, 1]")
ok(C.next_round(harvest, "auto") == 4, "auto rounds continue past the existing harvests")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        C.main(base_args + ["--games", "1", "--round", "1"])
    ok(False, "collection refuses to overwrite a harvest")
except SystemExit as exc:
    ok("refusing" in str(exc), "collection refuses to overwrite a harvest")

print("Stockfish labelling")
root = tmp / "rounds"
engine = f"{sys.executable} -m chessbot.mock_engine"
with contextlib.redirect_stdout(io.StringIO()):
    L.main(["--engine", engine, "--round", "1", "--root", str(root), "--harvest", str(h1),
            "--jobs", "2", "--nodes", "1", "--hash", "16"])
out = root / "round_01"
meta = json.loads((out / "meta.json").read_text())
n = meta["n"]
ok(n == len(rows1), f"every harvested position is labelled ({n})")
ok((out / "x.u8").stat().st_size == n * 18 * 8 * 8, "x.u8 is (n, 18, 8, 8) uint8")
ok((out / "y.i32").stat().st_size == n * 4, "y.i32 is n int32")
ok((out / "v.f4").stat().st_size == n * 4, "v.f4 is n float32")
ds = Positions(str(out))
ok(len(ds) == n, "the shard reloads through Positions")
x, y, v = ds[0]
bb = chess.Board(rows1[0]["fen"])
ok(np.array_equal(x.numpy(), encode_input(bb)), "x is the canonical side-to-move encoding")
best = next(iter(bb.legal_moves))
ok(y == move_to_index(best, bb.turn), "y is the class index of Stockfish's best move")
ok(abs(v.item() - math.tanh(mock_eval(bb) / 400.0)) < 1e-6,
   "v follows tanh(cp / 400) from the side-to-move's POV")
div = [json.loads(line) for line in (out / "divergence.jsonl").read_text().splitlines()]
ok(len(div) == n and all("sf_move" in d and "agree" in d for d in div),
   "divergence.jsonl keeps one Lapis-vs-SF record per position")
ok(meta["engine"] == engine and meta["jobs"] == 2 and meta["harvest"] == str(h1),
   "meta.json records the provenance")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        L.main(["--engine", engine, "--round", "1", "--root", str(root), "--harvest", str(h1),
                "--jobs", "1", "--nodes", "1"])
    ok(False, "labelling refuses to overwrite a round shard")
except SystemExit as exc:
    ok("refusing" in str(exc), "labelling refuses to overwrite a round shard")

print("weighted fine-tuning")
def write_shard(path, count, seed):
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    rng.integers(0, 256, (count, 18, 8, 8), dtype=np.uint8).tofile(str(path / "x.u8"))
    rng.integers(0, NUM_MOVES, count, dtype=np.int32).tofile(str(path / "y.i32"))
    rng.uniform(-1, 1, count).astype(np.float32).tofile(str(path / "v.f4"))
    (path / "meta.json").write_text(json.dumps({"n": count}))

base = tmp / "base"
write_shard(base, 64, 1)
hold = tmp / "hold"
write_shard(hold, 16, 2)
env = dict(os.environ, PYTHONPATH=str(Path.cwd()) + os.pathsep + os.environ.get("PYTHONPATH", ""))
cp = subprocess.run([sys.executable, "-m", "chessbot.train", "--data", str(base), str(out),
                     "--weights", "1.0", "2.0", "--sched", "cosine", "--val-data", str(hold),
                     "--epochs", "1", "--batch", "32", "--workers", "0", "--lr", "1e-4",
                     "--ckpt", str(tmp / "trained.pt")],
                    capture_output=True, text=True, cwd=str(tmp), env=env)
ok(cp.returncode == 0, "train.py runs with --weights/--sched cosine/--val-data"
   + ("" if cp.returncode == 0 else f"\n{cp.stdout}\n{cp.stderr}"))
ok("weight 2.0" in cp.stdout, "train.py reports the per-shard sampling weight")
ok((tmp / "trained.pt").exists(), "fine-tuning writes its checkpoint")

print("orchestrator dry run")
orc = tmp / "orchestra"
(orc / "round_01").mkdir(parents=True)
(orc / "round_01" / "meta.json").write_text(json.dumps({"n": 4}))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    dagger.main(["--stage", "all", "--round", "7", "--root", str(orc), "--baseline", str(base),
                 "--ckpt", str(ckpt), "--engine", "mock-sf", "--no-holdout", "--dry-run",
                 "--out-ckpt", str(tmp / "dry.pt")])
log = buf.getvalue()
ok("chessbot.dagger_collect" in log and "--round 7" in log,
   "the collect stage is wired with the round")
ok("chessbot.dagger_label" in log and "--engine mock-sf" in log,
   "the label stage receives the engine")
ok("chessbot.train" in log and "--sched cosine" in log and "--lr 0.0002" in log,
   "fine-tuning defaults to cosine at 2e-4")
ok("--weights 1.0 1.0" in log, "train weights the baseline plus every round shard")
ok(dagger.next_round(orc) == 2, "the next round continues past completed shards")
ok(not (tmp / "dry.pt").exists(), "--dry-run runs nothing")

print(f"\nall {N} checks passed")
