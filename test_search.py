"""Regression tests for chessbot.search (simple + batched MCTS).  Run:  uv run python test_search.py
Uses a deterministic fake network, so it needs no GPU or checkpoint."""
import contextlib, hashlib, io, random, sys, threading, time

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

print("tree reuse")
def line_in_tree(root):
    """The most-visited (move, reply) pair the tree already searched, with the reply's node."""
    best = None
    for m, node in root.children.items():
        if not node.children:
            continue
        for r, rn in node.children.items():
            if rn.n > 0 and (best is None or rn.n > best[2].n):
                best = (m, r, rn)
    return best

b = chess.Board()
m = MCTS(FakeNet(), "cpu", sims=120, batch_size=8, batched=True, reuse=True)
r1 = m.search(b)
found = line_in_tree(r1)
ok(found is not None, "the search expanded at least one reply to some move")
mv, reply, child = found
b2 = b.copy(); b2.push(mv); b2.push(reply)
before = child.n
r2 = m.search(b2, sims=40)
ok(r2 is child, "reuse promotes the node of the played line to the root (same object)")
ok(m.stats["reuse_hits"] == 1 and m.stats["reused_visits"] == before - 1,
   f"reuse carries over the subtree's visits ({before - 1})")
check_tree(r2)
ok(set(r2.children) == set(b2.legal_moves),
   "a reused root has exactly the legal moves as children")

# Reuse must carry the statistics over unchanged (not recompute or rescale them).
m0 = MCTS(FakeNet(), "cpu", sims=120, batch_size=8, batched=True, reuse=True)
mv0, reply0, child0 = line_in_tree(m0.search(b))
saved = (child0.n, child0.w)
b0 = b.copy(); b0.push(mv0); b0.push(reply0)
promoted = m0.search(b0, sims=50, stop=lambda: True, min_sims=0)      # zero new simulations
ok(promoted is child0 and (promoted.n, promoted.w) == saved,
   "a reused root keeps exactly the retained visits and value")

# The simple search reuses too (it uses the same root acquisition).
m1 = MCTS(FakeNet(), "cpu", sims=120, reuse=True)
s1 = m1.search(b)
mv1, reply1, child1 = line_in_tree(s1)
b1 = b.copy(); b1.push(mv1); b1.push(reply1)
ok(m1.search(b1, sims=30) is child1 and set(b1.legal_moves) == set(child1.children),
   "the simple search reuses the played line as well")

# A played move that was never searched: re-root at its (empty, zero-visit) node.
m2 = MCTS(FakeNet(), "cpu", sims=60, batch_size=8, batched=True, reuse=True)
r3 = m2.search(b)
chosen = pick(r3)
zero = [mm for mm, cc in r3.children[chosen].children.items() if cc.n == 0]
b3 = b.copy(); b3.push(chosen); b3.push(zero[0])
r4 = m2.search(b3, sims=30)
ok(m2.stats["reuse_hits"] == 1 and r4.n == 31 and set(r4.children) == set(b3.legal_moves),
   "an unvisited reply is reused and initialised exactly like a fresh root (30 + 1 root visit)")

# summarize() is called with done=0 (and on such a re-rooted, not-yet-searched move), so it
# must not assume the root was expanded.
snap0 = summarize(chess.Board(), Node(1.0), 0)
ok(snap0["rows"] == [] and snap0["visits"] == 0, "summarize handles an unexpanded root")

# A different line / different start is a miss: fresh tree, exact simulation count.
m3 = MCTS(FakeNet(), "cpu", sims=60, batch_size=8, batched=True, reuse=True)
m3.search(b)
other = b.copy(); other.push_uci("e2e4"); other.push_uci("c7c5"); other.push_uci("g1f3")
r5 = m3.search(other, sims=25)
ok(m3.stats["reuse_hits"] == 0 and r5.n == 26, "a different move prefix starts a fresh tree")
m3.search(b, sims=10)                                   # m3's anchor is `other`; b is shorter
ok(m3.stats["reuse_hits"] == 0, "a shorter move history (new game) is not reused")
ok(m3._reuse_root(chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")) is None,
   "a different starting position is not reused")

# Repetition history: the same FEN after a different (longer) move order is not the root.
cycle = chess.Board()
for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
    cycle.push_uci(u)
ok(cycle.root().fen() == chess.Board().root().fen() and cycle.is_repetition(2),
   "the cycle board starts from the same position but has a repeated history")
m4 = MCTS(FakeNet(), "cpu", sims=1, batch_size=1, batched=True, reuse=True)
m4.search(chess.Board())
ok(m4._reuse_root(cycle) is None, "a same-FEN position with a longer history is not the root")

# Off by default; per-call override works; clear_tree() forgets everything.
m5 = MCTS(FakeNet(), "cpu", sims=40, batch_size=8, batched=True)
m5.search(b); m5.search(b)
ok(m5.stats["reuse_hits"] == 0, "reuse is off by default (callers search from scratch)")
m5.stats["reuse_hits"] = 0
m5.search(b, reuse=True); m5.search(b, reuse=True)
ok(m5.stats["reuse_hits"] == 1, "reuse=True can be passed per search")
m5.clear_tree()
ok(m5._reuse_root(b) is None, "clear_tree() drops the retained subtree")
try:
    m5.search(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), reuse=True)
    ok(False, "no error")
except ValueError:
    ok(True, "a terminal position still raises ValueError on the reuse path")

print("tree reuse in the uci loop")
from chessbot.uci_server import UciServer           # imports torch through model.py

def uci_go(srv, line):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        srv.handle(line)
    for ln in out.getvalue().splitlines():
        if ln.startswith("bestmove"):
            return ln.split()[1]
    return None

srv = UciServer(None, "cpu", sims=80, c_puct=1.5, search="batched", batch_size=8, reuse=True)
srv.mcts = MCTS(FakeNet(), "cpu", sims=80, batch_size=8, batched=True, reuse=True)
srv.handle("position startpos")
bm = uci_go(srv, "go nodes 80")
ok(bm is not None and chess.Move.from_uci(bm) in chess.Board().legal_moves,
   "go returns a legal bestmove")
pair = line_in_tree(srv.mcts._tree_root)
ok(pair is not None, "the uci search produced a visited line")
mv, reply, node = pair
before = node.n
srv.handle(f"position startpos moves {mv.uci()} {reply.uci()}")
uci_go(srv, "go nodes 40")
ok(srv.mcts.stats["reuse_hits"] == 1 and srv.mcts.stats["reused_visits"] == before - 1,
   "the uci loop continues from the previous move's tree")
srv.handle("ucinewgame")
ok(srv.mcts._tree_root is None, "ucinewgame drops the retained tree")
uci_go(srv, "go nodes 40")
ok(srv.mcts.stats["reuse_hits"] == 1, "no reuse after ucinewgame")

print("gui2 analyzer (reuse across positions)")
from chessbot.gui2 import Analyzer

def wait_done(a, timeout=15.0):
    t0 = time.time()
    while a.state == "running" and time.time() - t0 < timeout:
        time.sleep(0.005)
    return a.state

gm = MCTS(FakeNet(), "cpu", sims=40, batch_size=8, batched=True, reuse=True)
an = Analyzer(gm, batched=True)
start = chess.Board()
an.start(start, 0)
ok(wait_done(an) == "done" and an.snap["visits"] == 40 and an.snap["done"] == 40,
   "the analyzer finishes a search and reports its visits")
old_root = an.root
mv = pick(old_root)
node = old_root.children[mv]
reply = max(node.children, key=lambda m: node.children[m].n) if node.children else None
ok(reply is not None, "the analyzer's tree has a visited reply to play on")
before = node.children[reply].n
carried = before - 1                       # root visits = the children's visits
nxt = start.copy(); nxt.push(mv); nxt.push(reply)
an.start(nxt, 2)
wait_done(an)
ok(gm.stats["reuse_hits"] == 1 and an.root is node.children[reply],
   "the analyzer reuses the tree after a move is played")
ok(an.snap["visits"] == carried + 40 and an.snap["cursor"] == 2,
   f"the analyzer continues the visits on the new position ({carried} + 40)")
an.start(chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1"), 0)
wait_done(an)
ok(gm.stats["reuse_hits"] == 1 and an.snap["visits"] == 40,
   "a new position (different base) starts a fresh analysis tree")

# Playing a move the engine never searched used to crash the progress snapshot
# ("NoneType has no attribute items") and show "search failed" in the GUI.
an.start(start, 0)
wait_done(an)
unvisited = [mm for mm, cc in an.root.children.items() if cc.n == 0]
ok(bool(unvisited), "the analyzed position still has moves with zero visits")
nxt = start.copy(); nxt.push(unvisited[0])
an.start(nxt, 1)
ok(wait_done(an) == "done" and an.err is None,
   "playing a move the engine did not anticipate does not fail the analyzer")
ok(an.root.children is not None and an.snap["visits"] == 40 and an.snap["cursor"] == 1,
   "the unvisited move becomes a normal expanded root and the panel shows it")
an.cancel()

print("dynamic time management")
import chessbot.time_manager as T

g = T.parse_go("go wtime 60000 btime 45000 winc 600 binc 300 movestogo 30 nodes 500 depth 9".split())
ok(g["wtime"] == 60 and g["btime"] == 45 and g["winc"] == 0.6 and g["binc"] == 0.3
   and g["nodes"] == 500 and g["movestogo"] == 30 and "depth" not in g,
   "go parsing converts clock values to seconds and keeps counts, ignoring the rest")
ok(T.parse_go("movetime 1500 junk wtime".split()) == {"movetime": 1.5},
   "go parsing skips unknown tokens and missing values")
ok(T.estimate_moves(chess.Board()) >= 35, "the opening estimates many moves left (~40)")
ok(T.estimate_moves(chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 40")) == 10,
   "a late endgame estimates few moves left (clamped to 10)")
ok(T.estimate_moves(chess.Board(), movestogo=25) == 25, "an explicit movestogo wins")

base = chess.Board()
clock = dict(wtime=60.0, btime=60.0, winc=0.6, binc=0.6, movestogo=30)
b = T.allocate(base, clock, overhead=0.05)
ok(b.early_stop and b.sims is None and 2.0 < b.soft < 3.0,
   f"baseline allocation gives one move's share (soft {b.soft:.2f}s)")
ok(b.soft < b.hard <= 0.8 * (60 - 0.05) and b.hard >= 3 * b.soft - 1e-9,
   "the hard limit is a real ceiling, never past the usable clock")
b0 = T.allocate(base, dict(wtime=60.0, btime=60.0, winc=0.0, binc=0.0, movestogo=30), overhead=0.05)
ok(b0.soft < b.soft, "an increment raises the per-move budget")
ok(b.hard <= 60 - 0.05, "the hard limit keeps the clock reserve")
panic = T.allocate(base, dict(wtime=0.2, btime=60.0, winc=0.0, binc=0.0), overhead=0.05)
ok(panic.panic and panic.min_sims == 1 and panic.soft < panic.hard <= 0.2,
   "low time triggers panic mode: tiny budget, one simulation minimum")
zero = T.allocate(base, dict(wtime=0.0, btime=60.0, winc=0.0, binc=0.0), overhead=0.05)
ok(zero.panic and zero.soft > 0 and zero.hard >= zero.soft,
   "a zero clock still yields a positive, safe budget")

mt = T.allocate(base, dict(movetime=0.25), overhead=0.05)
ok(mt.soft == mt.hard == 0.25 and not mt.early_stop and mt.min_sims == 16,
   "explicit go movetime is unchanged (one exact limit, no early stop)")
nd = T.allocate(base, dict(nodes=80), overhead=0.05)
ok(nd.sims == 80 and nd.hard is None and not nd.early_stop,
   "explicit go nodes is unchanged (an exact simulation count)")
both = T.allocate(base, dict(movetime=0.25, nodes=80), overhead=0.05)
ok(both.sims == 80 and both.hard == 0.25 and not both.early_stop,
   "movetime + nodes together still stop at whichever limit comes first")
bare = T.allocate(base, {}, default_sims=200, overhead=0.05)
ok(bare.sims == 200 and not bare.early_stop, "a bare go still uses the command-line default")

class StubMCTS:
    def __init__(self):
        self.sims, self.batch_size = 200, 8
        self.stats = dict(reused_visits=0)
        self.calls = []
    def search(self, board, **kw):
        self.calls.append(kw)
        root = Node(1.0); root.children = {m: Node(0.1) for m in board.legal_moves}
        next(iter(root.children.values())).n = 10; root.n = 11
        return root

srv = UciServer(None, "cpu", 200, 1.5); srv.mcts = StubMCTS()
srv.handle("position startpos")
uci_go(srv, "go wtime 60000 btime 60000 winc 600 binc 600 movestogo 30")
c = srv.mcts.calls[-1]
ok(c["stop"] is not None and c["early_stop"] is not None and c["min_sims"] >= 1,
   "a clock go passes both a hard stop and a soft early stop into MCTS")
uci_go(srv, "go movetime 100")
c = srv.mcts.calls[-1]
ok(c["stop"] is not None and c["early_stop"] is None and c["min_sims"] == 16,
   "go movetime still passes only a hard time stop (backwards compatible)")
uci_go(srv, "go nodes 80")
c = srv.mcts.calls[-1]
ok(c["sims"] == 80 and c["stop"] is None and c["early_stop"] is None,
   "go nodes still passes an exact simulation count (backwards compatible)")

def winner(*counts):
    r = Node(1.0); r.children = {chess.Move.from_uci(u): Node(0.1)
                                 for u in ("e2e4", "d2d4", "g1f3", "b1c3")[:len(counts)]}
    for c, n in zip(r.children.values(), counts):
        c.n = n
    return r
from chessbot.search import clear_winner
ok(clear_winner(winner(100, 40)), "clear_winner fires when the best move is far ahead")
ok(not clear_winner(winner(50, 45)), "clear_winner stays quiet when the top two are close")
ok(not clear_winner(winner(10, 1)), "clear_winner respects the minimum visit count")

stopped = []
def early_true(root):
    stopped.append(1)
    return True
m = MCTS(FakeNet(), "cpu", sims=200, batch_size=4, batched=True)
r = m.search(chess.Board(), sims=200, min_sims=20, early_stop=early_true)
ok(stopped and sum(c.n for c in r.children.values()) < 200,
   "early_stop ends a batched search before its simulation cap")
ok(sum(c.n for c in r.children.values()) >= 20,
   "early_stop is not honoured before min_sims")
net = FakeNet()
m = MCTS(net, "cpu", sims=8, batch_size=16, batched=True)
m.search(chess.Board(), sims=8, batch_size=1)
ok(net.calls == net.items, "a per-search batch_size override evaluates one position per call")
m = MCTS(FakeNet(), "cpu", sims=60, batch_size=4, batched=True)
r = m.search(chess.Board(), sims=60, early_stop=early_true)
ok(sum(c.n for c in r.children.values()) < 60,
   "early_stop also works in batched mode with the default min_sims")

print("mixed precision (fp16 inference)")
import torch
from chessbot.model import autocast, resolve_precision

ok(resolve_precision("cpu", None)[1:] == (None, "fp32"),
   "auto precision keeps float32 on CPU (fp16 autocast is slower there)")
ok(resolve_precision("cuda", None)[1:] == (torch.float16, "fp16"),
   "auto precision selects float16 on CUDA")
ok(resolve_precision("cpu", False)[2] == "fp32" and resolve_precision("cpu", True)[2] == "fp16",
   "--fp16 / --no-fp16 map to fp16 / fp32")
try:
    resolve_precision("cpu", "fp8")
    ok(False, "an unknown precision is rejected")
except ValueError:
    ok(True, "an unknown precision is rejected")

class TinyChessNet(torch.nn.Module):
    """Small conv/BN/linear/tanh net with the same output contract as the real model."""
    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv2d(18, 8, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(8), torch.nn.ReLU())
        self.policy = torch.nn.Linear(8 * 64, NUM_MOVES)
        self.value = torch.nn.Sequential(torch.nn.Linear(8 * 64, 32), torch.nn.ReLU(),
                                         torch.nn.Linear(32, 1), torch.nn.Tanh())

    def forward(self, x):
        h = self.stem(x).flatten(1)
        return self.policy(h), self.value(h).squeeze(1)

torch.manual_seed(0)
tiny = TinyChessNet().eval()
xs = torch.randn(8, 18, 8, 8)
with torch.inference_mode():
    l32, v32 = tiny(xs)
    with autocast("cpu", "fp16"):
        l16, v16 = tiny(xs)
ok(torch.isfinite(l16).all() and torch.isfinite(v16).all(),
   "fp16 autocast produces finite policy logits and values")
ok((l32 - l16.float()).abs().max() < 1e-2 and (v32 - v16.float()).abs().max() < 1e-2,
   "fp16 logits/values stay close to float32 (BatchNorm and tanh remain fp32)")
ok((l32.argmax(1) == l16.argmax(1)).all(), "fp16 keeps the same argmax logits")

p32 = MCTS(tiny, "cpu", sims=24, batch_size=8, batched=True, dtype="fp32")
p16 = MCTS(tiny, "cpu", sims=24, batch_size=8, batched=True, dtype="fp16")
ra, rb = p32.search(chess.Board()), p16.search(chess.Board())
va, vb = visits(ra), visits(rb)
overlap = sum(min(va[k], vb[k]) for k in va) / 24
ok(all(np.isfinite([c.q() for c in rb.children.values()])) and np.isfinite(rb.q()),
   "an fp16 search has no NaN/Inf values")
ok(overlap > 0.8, f"fp16 and float32 searches agree ({overlap:.0%} visit overlap)")

q1 = MCTS(tiny, "cpu", sims=12, dtype="fp16")
q2 = MCTS(tiny, "cpu", sims=12, batch_size=1, batched=True, dtype="fp16")
r1, r2 = q1.search(chess.Board()), q2.search(chess.Board())
ok(visits(r1) == visits(r2),
   "under fp16, batch_size=1 still matches the simple search exactly")

print("speed (SIMULATED network: 4 ms per call + 0.1 ms per position - not your real GPU)")
b = chess.Board(); res = {}
for name, kw in (("simple", dict()), ("batched x16", dict(batch_size=16, batched=True)), ("batched x32", dict(batch_size=32, batched=True))):
    net = FakeNet(latency=0.004, per_item=0.0001); m = MCTS(net, "cpu", sims=160, **kw)
    t = time.time(); m.search(b); dt = time.time() - t; res[name] = 160 / dt
    print(f"     {name:<12} {res[name]:7.0f} sims/s   ({net.calls} network calls)")
ok(res["batched x16"] > 3 * res["simple"], "with a fixed per-call cost, batching multiplies sims/s")
print(f"\nall {N} checks passed")
