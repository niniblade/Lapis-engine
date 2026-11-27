"""AlphaZero-style PUCT Monte-Carlo tree search driven by the policy + value heads."""
import math
import chess
import numpy as np
import torch
from .encoding import encode_input, move_to_index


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
    v = root.q()                                           # side-to-move point of view
    return dict(rows=rows, done=done, value=v, white_value=v if board.turn == chess.WHITE else -v)


class MCTS:
    def __init__(self, model, device, sims=200, c_puct=1.5):
        self.model, self.device, self.sims, self.c_puct = model, device, sims, c_puct

    @torch.inference_mode()
    def _evaluate(self, board):
        x = torch.from_numpy(encode_input(board)).unsqueeze(0).to(self.device)
        logits, value = self.model(x)
        logits = logits[0].float().cpu().numpy()
        moves = list(board.legal_moves)
        l = logits[[move_to_index(m, board.turn) for m in moves]]
        p = np.exp(l - l.max()); p /= p.sum()
        return moves, p, float(value[0])

    def _expand(self, node, board):
        moves, p, v = self._evaluate(board)
        node.children = {m: Node(float(pr)) for m, pr in zip(moves, p)}
        return v

    def _select(self, node):
        sqrt_n = math.sqrt(max(1, node.n))
        fpu = node.q() - 0.2           # pessimistic value for unvisited children
        best_s, best = -1e9, None
        for m, c in node.children.items():
            q = -c.q() if c.n else fpu
            s = q + self.c_puct * c.prior * sqrt_n / (1 + c.n)
            if s > best_s:
                best_s, best = s, (m, c)
        return best

    def search(self, board, sims=None, stop=None, progress=None, every=10):
        """stop(): return True to abort early.  progress(root, sims_done): called every `every` sims."""
        sims = sims or self.sims
        board = board.copy()
        root = Node(1.0)
        root.w, root.n = self._expand(root, board), 1      # root counts as visited once
        done = 0
        if progress: progress(root, done)
        for _ in range(sims):
            if stop is not None and stop():
                break
            node, path, pushed = root, [root], 0
            while node.children:
                m, node = self._select(node)
                board.push(m); pushed += 1; path.append(node)
            if board.is_checkmate():
                v = -1.0
            elif (board.is_stalemate() or board.is_insufficient_material()
                  or board.halfmove_clock >= 100 or board.is_repetition(2)):
                v = 0.0
            else:
                v = self._expand(node, board)
            for nd in reversed(path):  # flip sign at every ply
                nd.n += 1; nd.w += v; v = -v
            for _ in range(pushed):
                board.pop()
            done += 1
            if progress and done % every == 0:
                progress(root, done)
        if progress: progress(root, done)
        return root

    def choose(self, board, temperature=0.0):
        return pick(self.search(board), temperature)
