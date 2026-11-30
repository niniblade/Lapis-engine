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

Conventions
  * Node.w / Node.q() are from the point of view of the side to move AT that node, so a parent
    scores a child as -child.q().
  * A terminal position is scored exactly (checkmate -1, draws 0), not by the network.
  * `search(..., stop=fn)`: fn() is polled between simulations (simple) / between batches
    (batched); it is ignored until `min_sims` simulations are done.
"""
import math
import threading
from collections import OrderedDict

import chess
import numpy as np
import torch

from .encoding import encode_board, move_to_index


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


def summarize(board, root, done, k=5, pv_len=6):
    """Snapshot of a (possibly still running) search, for display."""
    total = max(1, sum(c.n for c in root.children.values()))
    top = sorted(root.children.items(), key=lambda mc: (mc[1].n, mc[1].prior), reverse=True)[:k]
    rows = [dict(move=m, san=board.san(m), prior=c.prior, visits=c.n, share=c.n / total,
                 q=(-c.q() if c.n else None), pv=_pv(board, m, c, pv_len) if c.n else [])
            for m, c in top]
    v = root.q()
    return dict(rows=rows, done=done, value=v, white_value=v if board.turn == chess.WHITE else -v)


class MCTS:
    def __init__(self, model, device, sims=200, c_puct=1.5, batch_size=16, cache_size=50_000,
                 batched=False):
        """batched: the default mode for search()/choose() when they are not told otherwise."""
        self.model, self.device = model, device
        self.sims, self.c_puct = sims, c_puct
        self.batch_size, self.cache_size, self.batched = batch_size, cache_size, batched
        self.cache = OrderedDict()                 # key -> (value, moves, priors)
        self._lock = threading.Lock()              # the GUI may run two searches on one instance
        self.stats = dict(nn_calls=0, nn_positions=0, cache_hits=0)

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

    @staticmethod
    def _backup(path, v):
        for nd in reversed(path):                  # flip sign at every ply
            nd.n += 1; nd.w += v; v = -v

    @staticmethod
    def _expand_with(node, moves, priors):
        node.children = {m: Node(float(p)) for m, p in zip(moves, priors)}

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

    def _search_simple(self, root, board, sims, stop, progress, every, min_sims):
        done = 0
        for _ in range(sims):
            if stop is not None and done >= min_sims and stop():
                break
            node, path, pushed = root, [root], 0
            while node.children:
                m, node = self._select(node)
                board.push(m); pushed += 1; path.append(node)
            v = self._terminal_value(board)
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
        """(B,18,8,8) float32 numpy -> (logits (B,NUM_MOVES) numpy, values (B,) numpy)."""
        x = torch.from_numpy(batch).to(self.device)
        with torch.inference_mode():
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

    def _collect(self, root, board, want):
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

    def _search_batched(self, root, board, sims, stop, progress, every, min_sims):
        done, next_report = 0, every
        while done < sims:
            if stop is not None and done >= min_sims and stop():
                break
            pending, finished = self._collect(root, board, min(self.batch_size, sims - done))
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
               min_sims=0):
        """Returns the root Node (root.children[move] -> Node with .n visits).

        sims      simulations to run (default self.sims)
        stop      callable -> True aborts the search (honoured once `min_sims` are done)
        progress  callable(root, sims_done), about every `every` simulations
        batched   True/False to override the mode chosen in the constructor
        """
        sims = sims or self.sims
        batched = self.batched if batched is None else batched
        board = board.copy()                        # keeps the move stack: repetitions need it
        root = Node(1.0)
        if batched:
            self._init_root(root, board)
        else:
            if not any(True for _ in board.legal_moves):
                raise ValueError("position has no legal moves")
            root.w, root.n = self._expand(root, board), 1
        if progress:
            progress(root, 0)
        run = self._search_batched if batched else self._search_simple
        done = run(root, board, sims, stop, progress, every, min_sims)
        if progress:
            progress(root, done)
        return root

    def choose(self, board, temperature=0.0, batched=None, **kw):
        return pick(self.search(board, batched=batched, **kw), temperature)
