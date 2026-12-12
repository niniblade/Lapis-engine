"""AlphaZero-style PUCT Monte-Carlo tree search driven by the policy + value heads.

Two interchangeable search modes behind one class (`MCTS`):

  simple   one leaf per network call. The reference implementation.
  batched  collects up to `batch_size` leaves per network call, using *virtual loss* so the
           leaves in one batch are different, and a *transposition cache* (an LRU of
           position -> (value, priors)) so a position reached twice is only evaluated once,
           including across consecutive moves of a game.

With batch_size=1 the batched mode is mathematically identical to the simple mode (same visit
counts), which is what the tests check; larger batches trade a little search quality per
simulation for many more simulations per second on a GPU.

Tree reuse (`reuse=True`, on by default in the UCI server, in play.py and in the analysis board)
keeps the tree between moves instead of throwing it away: after a move is played the subtree
rooted at it becomes the new root, so the simulations already spent on that line are not repeated.
Reuse is accepted only along the exact same move history (same root position and same moves),
because repetition and 50-move scoring depend on the history, not just on the position: a different
line or a new game starts a fresh tree, while a played-but-never-searched reply is simply an empty
subtree.

Conventions
  * Node.w / Node.q() are from the point of view of the side to move AT that node, so a parent
    scores a child as -child.q().
  * A terminal position is scored exactly (checkmate -1, draws 0), not by the network.
  * `search(..., stop=fn)`: fn() is polled between simulations (simple) / between batches
    (batched); it is ignored until `min_sims` simulations are done.
  * `search(..., root_noise=(eps, alpha))` (default None): opt-in AlphaZero-style Dirichlet
    noise mixed into the root's policy priors when it is first expanded (rollout diversity);
    a reused root keeps the priors it was expanded with.
  * With reuse the requested `sims` are *new* simulations on top of the retained visits.
  * dtype selects the inference precision (None/"auto": fp16 on CUDA, fp32 elsewhere). The model
    call runs under torch.autocast, so BatchNorm/reductions stay float32; the policy softmax and
    the values are converted to float32 before they enter the tree.
  * `syzygy` (default None) is an optional `chessbot.syzygy.SyzygyTablebase`.  A root hit returns
    the exact tablebase move/value immediately (no simulations, no network calls, `tb_root_hits`);
    a leaf hit backs up an exact +1/0/-1 instead of calling the network (`tb_hits`).  Passing None
    (or a disabled tablebase) is bit-identical to the previous behaviour.
"""
import contextlib
import math
import threading
from collections import OrderedDict

import chess
import numpy as np
import torch

from .encoding import encode_board, move_to_index
from .model import autocast, resolve_precision


class Node:
    __slots__ = ("prior", "n", "w", "children")

    def __init__(self, prior):
        self.prior, self.n, self.w, self.children = prior, 0, 0.0, None

    def q(self):                       # value from the point of view of the side to move AT this node
        return self.w / self.n if self.n else 0.0


def pick(root, temperature=0.0):
    """Choose a root move from visit counts (t=0: most visited)."""
    moves = list(root.children)
    visits = np.array([root.children[m].n for m in moves], dtype=np.float64)
    if temperature <= 0:
        return moves[int(visits.argmax())]
    p = visits ** (1.0 / temperature); p /= p.sum()
    return moves[int(np.random.choice(len(moves), p=p))]


def _pv(board, move, node, length):
    """Principal variation (SAN list) following the most-visited children."""
    b, sans = board.copy(), []
    while True:
        sans.append(b.san(move)); b.push(move)
        if len(sans) >= length or not node.children:
            break
        move, node = max(node.children.items(), key=lambda mc: mc[1].n)
        if node.n == 0:
            break
    return sans


def clear_winner(root, min_visits=32, lead=2.0, margin=8.0, share=0.5):
    """True when the most-visited root move already looks decided.

    Used for soft time management: the search may stop at its soft limit once
      n1 >= min_visits,  n1 >= lead * n2 + margin,  and  n1 >= share * total_visits.
    It reads the *current* tree, so it works after tree reuse too (retained visits count).
    """
    children = root.children or {}
    if len(children) < 2:
        return False
    visits = sorted((c.n for c in children.values()), reverse=True)
    n1, n2 = visits[0], visits[1]
    return (n1 >= min_visits and n1 >= lead * n2 + margin
            and n1 >= share * sum(visits))


def summarize(board, root, done, k=5, pv_len=6):
    """Snapshot of a (possibly still running) search, for display."""
    children = root.children or {}                  # an unexpanded root has no children yet
    visits = sum(c.n for c in children.values())
    total = max(1, visits)
    top = sorted(children.items(), key=lambda mc: (mc[1].n, mc[1].prior), reverse=True)[:k]
    rows = [dict(move=m, san=board.san(m), prior=c.prior, visits=c.n, share=c.n / total,
                 q=(-c.q() if c.n else None), pv=_pv(board, m, c, pv_len) if c.n else [])
            for m, c in top]
    v = root.q()
    return dict(rows=rows, done=done, visits=visits, value=v,
                white_value=v if board.turn == chess.WHITE else -v)


class MCTS:
    def __init__(self, model, device, sims=200, c_puct=1.5, batch_size=16, cache_size=50_000,
                 batched=False, reuse=False, dtype=None, syzygy=None):
        """batched: the default mode for search()/choose() when they are not told otherwise.
        reuse:   keep the tree between moves and continue from the played line (see _reuse_root).
        dtype:   inference precision: None/"auto" (fp16 on CUDA, fp32 elsewhere), "fp16",
                 "bf16" or "fp32" (see model.resolve_precision).
        syzygy:  optional SyzygyTablebase (see chessbot.syzygy); None disables tablebases.
        """
        self.model, self.device = model, device
        self.sims, self.c_puct = sims, c_puct
        self.batch_size, self.cache_size, self.batched = batch_size, cache_size, batched
        self.cache = OrderedDict()                 # key -> (value, moves, priors)
        self._lock = threading.Lock()              # the GUI may run two searches on one instance
        self._reuse_lock = threading.Lock()        # one reuse-enabled search at a time
        self.stats = dict(nn_calls=0, nn_positions=0, cache_hits=0, reuse_hits=0,
                          reused_visits=0, tb_hits=0, tb_root_hits=0)
        self.reuse = reuse
        self.dtype = dtype
        self.syzygy = syzygy
        self.precision = resolve_precision(device, dtype)[2]
        self._tree_root = None                     # last returned root, kept for the next search
        self._tree_anchor = None                   # (root-position FEN, tuple of uci moves)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _terminal_value(board):
        """Exact value for the side to move, or None if the game goes on."""
        if board.is_checkmate():
            return -1.0
        if (board.is_stalemate() or board.is_insufficient_material()
                or board.halfmove_clock >= 100 or board.is_repetition(2)):
            return 0.0
        return None

    def _tb_leaf_value(self, board, tb):
        """Exact tablebase value at a leaf, or None when the position is not covered.

        The call is O(1) and never touches the network.  Only hits are counted in
        `stats["tb_hits"]` (ineligible positions don't inflate the counter).
        """
        if tb is None or not getattr(tb, "enabled", False):
            return None
        v = tb.probe_wdl_value(board)
        if v is not None:
            self.stats["tb_hits"] += 1
        return v

    @staticmethod
    def _tb_root(board, tb):
        """Exact root move/value, or None. Never mutates `board`."""
        if tb is None or not getattr(tb, "enabled", False):
            return None
        hit = tb.probe_root(board)
        if hit is None:
            return None
        move, value, _dtz = hit
        return move, float(value)

    @staticmethod
    def _backup(path, v):
        for nd in reversed(path):                  # flip sign at every ply
            nd.n += 1; nd.w += v; v = -v

    @staticmethod
    def _expand_with(node, moves, priors):
        node.children = {m: Node(float(p)) for m, p in zip(moves, priors)}

    @staticmethod
    def _add_root_noise(root, eps, alpha):
        """Mix Dirichlet noise into the root's policy priors (opt-in via search(root_noise=...)).

        Applied once, when the root's children are first expanded: a reused root keeps the
        (already noised) priors it was expanded with, so noise never compounds. Uses the global
        numpy RNG, like pick_move/pick; seed np.random for reproducible rollouts.
        """
        if not root.children:
            return
        noise = np.random.dirichlet([alpha] * len(root.children))
        for c, e in zip(root.children.values(), noise):
            c.prior = (1.0 - eps) * c.prior + eps * float(e)

    def _select(self, node):
        """PUCT: returns (move, child)."""
        sqrt_n = math.sqrt(max(1, node.n))
        fpu = node.q() - 0.2           # pessimistic value for unvisited children
        best_s, best = -1e9, None
        for m, c in node.children.items():
            q = -c.q() if c.n else fpu
            s = q + self.c_puct * c.prior * sqrt_n / (1 + c.n)
            if s > best_s:
                best_s, best = s, (m, c)
        return best

    # -------------------------------------------------------------- simple mode
    @torch.inference_mode()
    def _evaluate(self, board):
        x = torch.from_numpy(self._input(board)[1]).unsqueeze(0).to(self.device)
        with autocast(self.device, self.dtype):
            logits, value = self.model(x)
        logits = logits[0].float().cpu().numpy()
        moves = list(board.legal_moves)
        l = logits[[move_to_index(m, board.turn) for m in moves]]
        p = np.exp(l - l.max()); p /= p.sum()
        return moves, p, float(value[0])

    def _expand(self, node, board):
        moves, p, v = self._evaluate(board)
        self._expand_with(node, moves, p)
        return v

    def _search_simple(self, root, board, sims, stop, progress, every, min_sims,
                       early_stop=None, tb=None):
        done = 0
        for _ in range(sims):
            if done >= min_sims:
                if stop is not None and stop():
                    break
                if early_stop is not None and early_stop(root):
                    break
            node, path, pushed = root, [root], 0
            while node.children:
                m, node = self._select(node)
                board.push(m); pushed += 1; path.append(node)
            v = self._terminal_value(board)
            if v is None:
                v = self._tb_leaf_value(board, tb)
            if v is None:
                v = self._expand(node, board)
            self._backup(path, v)
            for _ in range(pushed):
                board.pop()
            done += 1
            if progress and done % every == 0:
                progress(root, done)
        return done

    # ------------------------------------------------------------- batched mode
    @staticmethod
    def _input(board):
        """-> (cache key, float32 network input). The key includes the side to move because
        the canonical encoding maps a position and its colour-mirror to the same tensor."""
        x8 = encode_board(board)
        x = x8.astype(np.float32)
        x[17] /= 100.0
        return (board.turn, x8.tobytes()), x

    def _cache_get(self, key):
        with self._lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.cache.move_to_end(key)
            return hit

    def _cache_put(self, key, val):
        with self._lock:
            self.cache[key] = val
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def _forward(self, batch):
        """(B,18,8,8) float32 numpy -> (logits (B,NUM_MOVES) numpy, values (B,) numpy).
        With dtype=fp16/bf16 the model call runs under autocast; results stay float32."""
        x = torch.from_numpy(batch).to(self.device)
        with torch.inference_mode(), autocast(self.device, self.dtype):
            logits, value = self.model(x)
        self.stats["nn_calls"] += 1
        self.stats["nn_positions"] += len(batch)
        return logits.float().cpu().numpy(), value.float().cpu().numpy().reshape(-1)

    def _resolve(self, pending):
        """Evaluate pending leaves in ONE network call, expand them, undo their virtual loss
        and back their values up."""
        uniq, xs = {}, []
        for _, _, key, x, _, _ in pending:         # identical positions in a batch: one slot
            if key not in uniq:
                uniq[key] = len(xs); xs.append(x)
        logits, values = self._forward(np.stack(xs))
        stored = set()
        for node, path, key, _, moves, idxs in pending:
            j = uniq[key]
            l = logits[j][idxs]
            p = np.exp(l - l.max()); p /= p.sum()
            v = float(values[j])
            if key not in stored:
                stored.add(key); self._cache_put(key, (v, moves, p))
            self._expand_with(node, moves, p)
            for nd in path[1:]:                     # remove the virtual loss
                nd.n -= 1; nd.w -= 1.0
            self._backup(path, v)

    def _init_root(self, root, board):
        moves = list(board.legal_moves)
        if not moves:
            raise ValueError("position has no legal moves")
        key, x = self._input(board)
        hit = self._cache_get(key)
        if hit is None:
            self._resolve([(root, [root], key, x, moves, [move_to_index(m, board.turn) for m in moves])])
        else:
            v, cmoves, p = hit
            self._expand_with(root, moves, p if cmoves == moves else
                              [p[cmoves.index(m)] for m in moves])
            self._backup([root], v)

    # -------------------------------------------------------------- tree reuse
    def clear_tree(self):
        """Drop the retained tree (new game, new weights, memory pressure)."""
        with self._lock:
            self._tree_root, self._tree_anchor = None, None

    def clear_cache(self):
        """Drop the transposition cache (used when the weights change)."""
        with self._lock:
            self.cache.clear()

    def _retain(self, board, root):
        """Remember `root` (and the history it belongs to) for the next search."""
        anchor = (board.root().fen(), tuple(m.uci() for m in board.move_stack))
        with self._lock:
            self._tree_root, self._tree_anchor = root, anchor

    def _reuse_root(self, board):
        """The retained node that is exactly this position, or None.

        The tree is keyed by paths, not positions: a node's visits and values were produced with
        a particular move history, and repetition / 50-move / halfmove-clock scoring depends on
        that history.  Reuse therefore demands the same starting position AND the same moves.
        Then every reused node was, and still is, reached by exactly the same history, so its
        statistics remain exactly what a fresh search would have produced.  Anything else (a
        transposition, a new game, an unvisited reply) is a miss and gets a fresh tree.
        """
        with self._lock:
            node, anchor = self._tree_root, self._tree_anchor
        if node is None or anchor is None:
            return None
        base_fen, prefix = anchor
        if board.root().fen() != base_fen:          # different starting position
            return None
        stack = board.move_stack
        if len(stack) < len(prefix):                # game reset / shorter history
            return None
        if tuple(m.uci() for m in stack[:len(prefix)]) != prefix:
            return None
        for move in stack[len(prefix):]:            # every move since then must be in the tree
            if not node.children:
                return None
            node = node.children.get(move)
            if node is None:
                return None
        return node

    def _collect(self, root, board, want, tb=None):
        """Select up to `want` leaves. Terminal positions and cache hits are finished on the
        spot; the rest are returned for one batched network call, each with a virtual loss
        applied along its path so the next selection avoids it."""
        pending, pending_ids, finished = [], set(), 0
        for _ in range(want):
            node, path, pushed = root, [root], 0
            while node.children:
                m, node = self._select(node)
                board.push(m); pushed += 1; path.append(node)
            collision = False
            v = self._terminal_value(board)
            if v is None:
                v = self._tb_leaf_value(board, tb)
            if v is not None:
                self._backup(path, v); finished += 1
            elif id(node) in pending_ids:           # already waiting for evaluation
                collision = True
            else:
                key, x = self._input(board)
                hit = self._cache_get(key)
                if hit is not None:
                    v, moves, p = hit
                    self._expand_with(node, moves, p)
                    self._backup(path, v); finished += 1
                    self.stats["cache_hits"] += 1
                else:
                    moves = list(board.legal_moves)
                    idxs = [move_to_index(m, board.turn) for m in moves]
                    pending.append((node, path, key, x, moves, idxs))
                    pending_ids.add(id(node))
                    for nd in path[1:]:             # virtual loss: looks like a win for the
                        nd.n += 1; nd.w += 1.0      # side to move there, i.e. bad for the parent
            for _ in range(pushed):
                board.pop()
            if collision:
                break
        return pending, finished

    def _search_batched(self, root, board, sims, stop, progress, every, min_sims,
                        early_stop=None, batch_size=None, tb=None):
        batch_size = self.batch_size if batch_size is None else max(1, int(batch_size))
        done, next_report = 0, every
        while done < sims:
            if done >= min_sims:
                if stop is not None and stop():
                    break
                if early_stop is not None and early_stop(root):
                    break
            pending, finished = self._collect(root, board, min(batch_size, sims - done), tb=tb)
            if pending:
                self._resolve(pending)
            done += finished + len(pending)
            if progress and done >= next_report:
                progress(root, done)
                while next_report <= done:
                    next_report += every
        return done

    # ------------------------------------------------------------------- public
    def search(self, board, sims=None, stop=None, progress=None, every=10, batched=None,
               min_sims=0, reuse=None, early_stop=None, batch_size=None, root_noise=None,
               syzygy=None):
        """Returns the root Node (root.children[move] -> Node with .n visits).

        sims      simulations to run (default self.sims); with reuse these are *new* sims on
                  top of the visits carried over from the previous move
        stop      callable -> True aborts the search (honoured once `min_sims` are done)
        early_stop callable(root) -> True stops early (soft limit; also gated by `min_sims`)
        progress  callable(root, sims_done), about every `every` simulations
        batched   True/False to override the mode chosen in the constructor
        batch_size per-search override (e.g. 1 in low-time panic mode)
        reuse     continue from the previous search's tree if this board descends from it
                  exactly (default self.reuse)
        root_noise None (default) or (eps, alpha): opt-in Dirichlet noise mixed into the root's
                  policy priors when it is first expanded (rollout diversity). Default None
                  changes nothing (see _add_root_noise).
        syzygy    per-search override for self.syzygy (None keeps the constructor's tablebase).
        """
        sims = sims or self.sims
        batched = self.batched if batched is None else batched
        reuse = self.reuse if reuse is None else reuse
        tb = self.syzygy if syzygy is None else syzygy
        board = board.copy()                        # keeps the move stack: repetitions need it
        if not any(True for _ in board.legal_moves):
            raise ValueError("position has no legal moves")
        # Exact tablebase root: return immediately, without simulations or network calls.
        # The tree is synthetic (root.n == 1, one child with n == 1); `root.q()` is the exact
        # value, `pick()` returns the tablebase move and `summarize()` works as usual.
        hit = self._tb_root(board, tb)
        if hit is not None:
            move, value = hit
            root, child = Node(1.0), Node(1.0)
            child.n, child.w = 1, -value
            root.children = {move: child}
            root.n, root.w = 1, value
            self.stats["tb_hits"] += 1
            self.stats["tb_root_hits"] += 1
            if progress:
                progress(root, 0)
            return root
        # A retained tree is mutable state, so reuse-enabled searches on one instance are
        # serialised; reuse-disabled searches stay concurrent (separate trees).
        with (self._reuse_lock if reuse else contextlib.nullcontext()):
            root = self._reuse_root(board) if reuse else None
            if root is None:
                root = Node(1.0)
            else:
                root.prior = 1.0                    # a root never has a PUCT prior
                self.stats["reuse_hits"] += 1
                if root.children:
                    self.stats["reused_visits"] += sum(c.n for c in root.children.values())
            if root.children is None:
                # A fresh root, or a re-rooted move that was played before it was ever searched:
                # expand it exactly as a fresh search would (policy priors + one value backup),
                # so progress/summarize/pick have a real root from the first report on.
                if batched:
                    self._init_root(root, board)
                else:
                    root.w, root.n = self._expand(root, board), 1
                if root_noise is not None:
                    self._add_root_noise(root, root_noise[0], root_noise[1])
            if progress:
                progress(root, 0)
            run = self._search_batched if batched else self._search_simple
            if batched:
                done = run(root, board, sims, stop, progress, every, min_sims,
                           early_stop=early_stop, batch_size=batch_size, tb=tb)
            else:
                done = run(root, board, sims, stop, progress, every, min_sims,
                           early_stop=early_stop, tb=tb)
            if progress:
                progress(root, done)
            if reuse:
                self._retain(board, root)
            return root

    def choose(self, board, temperature=0.0, batched=None, **kw):
        return pick(self.search(board, batched=batched, **kw), temperature)
