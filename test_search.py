"""Regression tests for chessbot.search (simple + batched MCTS).  Run:  uv run python test_search.py
Uses a deterministic fake network, so it needs no GPU or checkpoint."""
import hashlib, random, sys, threading, time

try:
    import torch
    torch.zeros(1)
except Exception:                                   # no (working) torch: use a tiny numpy shim
    import shim, torch                              # noqa: F401  (shim.py sits next to this file)

import numpy as np
import chess
from chessbot.encoding import NUM_MOVES
from chessbot.search import MCTS, Node, pick, summarize

N = 0
def ok(cond, msg):
    global N
    assert cond, "FAILED: " + msg
    N += 1; print("  ok -", msg)

W = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)
class FakeNet:
    """Deterministic: random-looking policy and a material-based value, both a pure function of
    the input tensor. Optional latency simulates a GPU call (fixed cost + tiny per-item cost)."""
    def __init__(self, latency=0.0, per_item=0.0, flat=False):
        self.calls = self.items = 0; self.latency, self.per_item, self.flat = latency, per_item, flat
    def __call__(self, x):
        a = x.numpy(); B = len(a); self.calls += 1; self.items += B
        if self.latency: time.sleep(self.latency + self.per_item * B)
        logits = np.empty((B, NUM_MOVES), np.float32); val = np.empty(B, np.float32)
        for i in range(B):
            seed = int(hashlib.md5(a[i].tobytes()).hexdigest()[:8], 16)
            logits[i] = 0 if self.flat else np.random.default_rng(seed).normal(0, 1, NUM_MOVES)
            val[i] = np.tanh(((a[i, :6].sum((1, 2)) - a[i, 6:12].sum((1, 2))) * W).sum() / 6)
        return torch.from_numpy(logits), torch.from_numpy(val)

def random_positions(k, seed=5):
    rng = random.Random(seed); out = []
    while len(out) < k:
        b = chess.Board()
        for _ in range(rng.randint(8, 60)):
            if b.is_game_over(): break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over(claim_draw=True): out.append(b)
    return out

def visits(root): return {m.uci(): c.n for m, c in root.children.items()}

def check_tree(node, root=False):
    """Every expanded node: visits = 1 (its own expansion) + visits of its children, and
    |w| <= n (a leftover virtual loss would break one of these)."""
    if node.children:
        assert node.n == 1 + sum(c.n for c in node.children.values()), "visit count mismatch"
        assert abs(node.w) <= node.n + 1e-6, "value out of range (virtual loss left behind?)"
        for c in node.children.values(): check_tree(c)
    return True

print("tactics (both colours, both modes)")
mates = [("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "a1a8"), ("k7/8/1K6/8/8/8/8/7R w - - 0 1", "h1h8")]
for fen, best in mates:
    for b in (chess.Board(fen), chess.Board(fen).mirror()):
        want = chess.Move.from_uci(best)
        if b.turn == chess.BLACK:
            want = chess.Move(chess.square_mirror(want.from_square), chess.square_mirror(want.to_square))
        for batched in (False, True):
            m = MCTS(FakeNet(flat=True), "cpu", sims=200, batched=batched)
            ok(m.choose(b) == want, f"{'batched' if batched else 'simple '} finds mate in 1 as {'Black' if b.turn == chess.BLACK else 'White'} ({want.uci()})")

print("batched with batch_size=1 == simple (exact same visit counts)")
for i, b in enumerate(random_positions(8)):
    a = MCTS(FakeNet(), "cpu", sims=60).search(b)
    c = MCTS(FakeNet(), "cpu", sims=60, batch_size=1, batched=True).search(b)
    assert visits(a) == visits(c), f"position {i}: {visits(a)} != {visits(c)}"
ok(True, "8 random positions: identical visit counts")

print("batched invariants")
for bs in (4, 16, 64):
    for b in random_positions(4, seed=bs):
        root = MCTS(FakeNet(), "cpu", sims=120, batch_size=bs, batched=True).search(b)
        assert root.n == 121 and sum(c.n for c in root.children.values()) == 120
        check_tree(root)
    ok(True, f"batch_size={bs}: exact simulation count, consistent tree, no virtual loss left")

print("agreement with the simple search (bigger batches search slightly differently)")
agree, overlap = 0, []
pos = random_positions(12, seed=11)
for b in pos:
    a = MCTS(FakeNet(), "cpu", sims=200).search(b); c = MCTS(FakeNet(), "cpu", sims=200, batch_size=16, batched=True).search(b)
    agree += pick(a) == pick(c)
    va, vc = visits(a), visits(c); overlap.append(sum(min(va[m], vc[m]) for m in va) / 200)
print(f"     same best move in {agree}/12 positions, visit-distribution overlap {np.mean(overlap):.0%}")
ok(np.mean(overlap) > 0.6, "batch_size=16 visit distribution overlaps the simple search")

print("cache")
net = FakeNet(); m = MCTS(net, "cpu", sims=100, batch_size=16, batched=True); b = random_positions(1)[0]
m.search(b); first = net.items
m.search(b); second = net.items - first
ok(second < first * 0.5, f"second search of the same position needs far fewer evaluations ({first} -> {second})")
m2 = MCTS(FakeNet(), "cpu", sims=100, batch_size=8, cache_size=50, batched=True); m2.search(b)
ok(len(m2.cache) <= 50, "cache is bounded (LRU)")
w = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1"); bl = w.mirror()
mm = MCTS(FakeNet(), "cpu", sims=40, batched=True); mm.search(w); r = mm.search(bl)
ok(all(mv in bl.legal_moves for mv in r.children), "a position and its colour-mirror do not share cache entries")

print("repetition / draw scoring (regression: the simple search once lost this)")
b = chess.Board()
for u in ("g1f3", "g8f6", "f3g1"):
    b.push_uci(u)
ok(MCTS._terminal_value(b) is None, "a position seen for the first time is playable")
b.push_uci("f6g8")                                  # back to the starting position: 2nd occurrence
ok(MCTS._terminal_value(b) == 0.0, "a repeated position is scored as a draw (2-fold, as in the original search)")
fifty = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 100 80")
ok(MCTS._terminal_value(fifty) == 0.0, "50-move rule is scored as a draw")

print("stop / min_sims / progress / errors")
for batched in (False, True):
    root = MCTS(FakeNet(), "cpu", sims=500, batched=batched).search(chess.Board(), stop=lambda: True, min_sims=20)
    ok(20 <= root.n - 1 <= 20 + 16, f"{'batched' if batched else 'simple '}: stop() is ignored until min_sims (ran {root.n - 1})")
    seen = []
    MCTS(FakeNet(), "cpu", sims=60, batched=batched).search(chess.Board(), progress=lambda r, d: seen.append(d), every=10)
    ok(seen[0] == 0 and seen[-1] == 60 and seen == sorted(seen), f"{'batched' if batched else 'simple '}: progress goes 0 -> 60 monotonically")
try:
    MCTS(FakeNet(), "cpu").search(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), batched=True); ok(False, "no error")
except ValueError:
    ok(True, "searching a position without legal moves raises ValueError")
root = MCTS(FakeNet(), "cpu", sims=80, batched=True).search(chess.Board())
s = summarize(chess.Board(), root, 80); ok(s["rows"][0]["pv"] and -1 <= s["value"] <= 1, "summarize() works on a batched root (gui2 uses it)")

print("two searches sharing one MCTS object in two threads (the GUI does this)")
shared = MCTS(FakeNet(), "cpu", sims=80, batch_size=8, batched=True); errs = []
def worker(b):
    try:
        for _ in range(3): shared.search(b)
    except Exception as e: errs.append(e)
ts = [threading.Thread(target=worker, args=(b,)) for b in random_positions(3, seed=21)]
[t.start() for t in ts]; [t.join() for t in ts]
ok(not errs, f"no exceptions from concurrent searches {errs[:1]}")

print("speed (SIMULATED network: 4 ms per call + 0.1 ms per position - not your real GPU)")
b = chess.Board(); res = {}
for name, kw in (("simple", dict()), ("batched x16", dict(batch_size=16, batched=True)), ("batched x32", dict(batch_size=32, batched=True))):
    net = FakeNet(latency=0.004, per_item=0.0001); m = MCTS(net, "cpu", sims=160, **kw)
    t = time.time(); m.search(b); dt = time.time() - t; res[name] = 160 / dt
    print(f"     {name:<12} {res[name]:7.0f} sims/s   ({net.calls} network calls)")
ok(res["batched x16"] > 3 * res["simple"], "with a fixed per-call cost, batching multiplies sims/s")
print(f"\nall {N} checks passed")
