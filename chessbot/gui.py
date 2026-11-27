"""Board + live analysis viewer.
Run:  uv run python -m chessbot.gui --engine random                 # no torch needed
      uv run python -m chessbot.gui --sims 400                      # model + MCTS analysis
      uv run python -m chessbot.gui --sims 0                        # raw policy only (instant)
Keys: R reset · U undo · A toggle arrows · Esc quit. Promotions auto-queen.

Right of the board: eval bar (white at the bottom), the net's evaluation, the top moves found by
the search (share of visits, value for the mover, principal variation) and the raw policy.
The search runs in a background thread and updates live; it also runs on YOUR turn so you can
see the analysis of your own position.
"""
import argparse
import threading
from pathlib import Path

import chess
import numpy as np
import pygame

from .encoding import NUM_MOVES, encode_board, index_to_move, legal_mask

SQ = 84
BOARD = 8 * SQ
BAR = 22
PANEL = 390
LIGHT, DARK = (240, 217, 181), (181, 136, 99)
PIECE_DIR = Path("assets/pieces")


class RandomEngine:
    name = "random (no torch)"
    mcts = None

    def policy(self, board):
        m = legal_mask(board)
        return m / m.sum()


class ModelEngine:
    def __init__(self, ckpt, sims, cpuct):
        import torch  # lazy: random mode works without torch installed
        from .model import build_model
        from .search import MCTS
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_model().to(self.device).eval()
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device)["model"])
        self.mcts = MCTS(self.model, self.device, sims, cpuct) if sims > 0 else None
        self.name = f"{Path(ckpt).name} @ {self.device}" + (f" · {sims} sims" if sims else " · raw policy")

    def policy(self, board):
        torch = self.torch
        x = torch.from_numpy(encode_board(board).astype(np.float32))
        x[17] /= 100.0
        with torch.inference_mode():
            logits = self.model(x.unsqueeze(0).to(self.device))[0][0].float().cpu().numpy()
        logits = np.where(legal_mask(board), logits, -np.inf).astype(np.float64)
        p = np.exp(logits - logits.max())
        return p / p.sum()


class Analyzer:
    """Runs MCTS for the current position in a background thread; restarts when the position changes."""

    def __init__(self, mcts):
        self.mcts, self.gen, self.snap, self.root = mcts, 0, None, None

    def start(self, board):
        from .search import summarize
        self.gen += 1
        gen, b = self.gen, board.copy()
        self.snap, self.root = None, None

        def progress(root, done):
            if gen == self.gen:
                self.snap = dict(summarize(b, root, done), gen=gen, total=self.mcts.sims, finished=False)

        def run():
            root = self.mcts.search(b, stop=lambda: gen != self.gen, progress=progress)
            if gen == self.gen:
                self.snap = dict(self.snap, finished=True)
                self.root = root

        threading.Thread(target=run, daemon=True).start()

    def cancel(self):
        self.gen += 1
        self.snap = self.root = None

    @property
    def finished(self):
        return self.root is not None


def top_moves(board, p, k):
    out = []
    for i in np.argsort(p)[::-1][:k]:
        if p[i] <= 0:
            break
        mv = index_to_move(int(i), board)
        out.append((mv, float(p[i]), board.san(mv)))  # SAN computed now, while legal
    return out


def choose(board, p, temperature):
    if temperature <= 0:
        return index_to_move(int(p.argmax()), board)
    q = p ** (1.0 / temperature)
    q /= q.sum()
    return index_to_move(int(np.random.choice(NUM_MOVES, p=q)), board)


def try_move(board, f, t):
    for promo in (None, chess.QUEEN):
        mv = chess.Move(f, t, promotion=promo)
        if mv in board.legal_moves:
            return mv
    return None


def sq_rect(sq):
    return pygame.Rect(chess.square_file(sq) * SQ, (7 - chess.square_rank(sq)) * SQ, SQ, SQ)


def load_pieces():
    imgs = {}
    for color in ("w", "b"):
        for s in "PNBRQK":
            f = PIECE_DIR / f"{color}{s}.png"
            if f.exists():
                img = pygame.image.load(str(f)).convert_alpha()
                imgs[color + s] = pygame.transform.smoothscale(img, (SQ - 10, SQ - 10))
    return imgs


def wrap(text, width):
    lines, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["model", "random"], default="model")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--color", choices=["white", "black"], default="white")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--sims", type=int, default=400, help="MCTS simulations per position (0 = raw policy only)")
    ap.add_argument("--cpuct", type=float, default=1.5)
    args = ap.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((BOARD + BAR + PANEL, BOARD))
    pygame.display.set_caption("chessbot — analysis")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("dejavusansmono", 20)
    small = pygame.font.SysFont("dejavusansmono", 16)
    images = load_pieces()

    engine = RandomEngine() if args.engine == "random" else ModelEngine(args.ckpt, args.sims, args.cpuct)
    analyzer = Analyzer(engine.mcts) if engine.mcts else None
    human = chess.WHITE if args.color == "white" else chess.BLACK
    board = chess.Board()
    selected = None
    show_arrows = True
    cached_fen, probs, raw_tops = None, None, []

    running = True
    while running:
        fen = board.fen()
        if fen != cached_fen:  # recompute policy + restart analysis only when the position changes
            cached_fen = fen
            if board.is_game_over(claim_draw=True):
                probs, raw_tops = None, []
                if analyzer: analyzer.cancel()
            else:
                probs = engine.policy(board)
                raw_tops = top_moves(board, probs, args.topk)
                if analyzer: analyzer.start(board)

        # --- bot move (after the search finishes, or instantly with the raw policy) ---
        if probs is not None and board.turn != human:
            if analyzer is None:
                board.push(choose(board, probs, args.temperature)); selected = None
                continue
            if analyzer.finished:
                from .search import pick
                board.push(pick(analyzer.root, args.temperature)); selected = None
                continue

        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_r:
                    board.reset(); selected = None
                elif e.key == pygame.K_u:
                    if board.move_stack: board.pop()
                    if board.move_stack and board.turn != human: board.pop()
                    selected = None
                elif e.key == pygame.K_a:
                    show_arrows = not show_arrows
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                x, y = e.pos
                if x < BOARD and probs is not None and board.turn == human:
                    sq = chess.square(x // SQ, 7 - y // SQ)
                    if selected is None:
                        pc = board.piece_at(sq)
                        if pc and pc.color == human:
                            selected = sq
                    else:
                        mv = try_move(board, selected, sq)
                        if mv:
                            board.push(mv); selected = None
                        else:
                            pc = board.piece_at(sq)
                            selected = sq if pc and pc.color == human else None

        snap = analyzer.snap if analyzer else None
        # what to show: search rows if available, otherwise the raw policy
        if snap and snap["rows"] and snap["done"] > 0:
            tops = [(r["move"], r["share"], r["san"]) for r in snap["rows"]]
        else:
            tops = raw_tops

        # --- draw board ---
        for sq in chess.SQUARES:
            dark = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 0
            pygame.draw.rect(screen, DARK if dark else LIGHT, sq_rect(sq))
        if board.move_stack:
            lm = board.peek()
            for s in (lm.from_square, lm.to_square):
                pygame.draw.rect(screen, (205, 210, 106), sq_rect(s))
        if selected is not None:
            pygame.draw.rect(screen, (130, 170, 220), sq_rect(selected))
            for mv in board.legal_moves:
                if mv.from_square == selected:
                    pygame.draw.circle(screen, (90, 90, 90), sq_rect(mv.to_square).center, 8)
        for sq, pc in board.piece_map().items():
            key = ("w" if pc.color == chess.WHITE else "b") + pc.symbol().upper()
            r = sq_rect(sq)
            if key in images:
                img = images[key]
                screen.blit(img, img.get_rect(center=r.center))
            else:
                white = pc.color == chess.WHITE
                fill, edge = ((245, 245, 245), (20, 20, 20)) if white else ((45, 45, 45), (240, 240, 240))
                pygame.draw.circle(screen, fill, r.center, SQ // 2 - 8)
                pygame.draw.circle(screen, edge, r.center, SQ // 2 - 8, 2)
                t = font.render(pc.symbol().upper(), True, edge)
                screen.blit(t, t.get_rect(center=r.center))
        if show_arrows and tops:
            ov = pygame.Surface((BOARD, BOARD), pygame.SRCALPHA)
            for i, (mv, pr, _) in enumerate(tops):
                col = (40, 170, 60, 210) if i == 0 else (60, 110, 200, 130)
                a, b = sq_rect(mv.from_square).center, sq_rect(mv.to_square).center
                w = max(3, int(pr * 14))
                pygame.draw.line(ov, col, a, b, w)
                pygame.draw.circle(ov, col, b, w + 4)
            screen.blit(ov, (0, 0))

        # --- eval bar (white at the bottom) ---
        wexp = 0.5 if not snap else (snap["white_value"] + 1) / 2
        pygame.draw.rect(screen, (60, 60, 64), (BOARD, 0, BAR, BOARD))
        h = int(BOARD * wexp)
        pygame.draw.rect(screen, (235, 235, 235), (BOARD, BOARD - h, BAR, h))
        pygame.draw.line(screen, (200, 60, 60), (BOARD, BOARD // 2), (BOARD + BAR, BOARD // 2), 2)

        # --- side panel ---
        px = BOARD + BAR + 14
        pygame.draw.rect(screen, (30, 30, 34), (BOARD + BAR, 0, PANEL, BOARD))
        y = 12
        screen.blit(small.render(engine.name[:40], True, (170, 170, 170)), (px, y)); y += 28
        if snap:
            wv = snap["white_value"]
            screen.blit(font.render(f"eval {wv:+.2f}  (white {wexp:.0%})", True, (240, 240, 240)), (px, y)); y += 24
            state = "done" if snap["finished"] else "searching"
            screen.blit(small.render(f"{state}: {snap['done']}/{snap['total']} sims", True, (140, 140, 140)), (px, y))
            y += 26
        else:
            screen.blit(font.render("eval  n/a", True, (140, 140, 140)), (px, y)); y += 50
        screen.blit(font.render("search (visits, Q):" if snap else "policy:", True, (230, 230, 230)), (px, y)); y += 28
        rows = snap["rows"] if snap and snap["rows"] and snap["done"] > 0 else None
        if rows:
            for i, r in enumerate(rows):
                col = (120, 230, 130) if i == 0 else (200, 200, 200)
                q = f"{r['q']:+.2f}" if r["q"] is not None else "  ? "
                screen.blit(font.render(f"{i+1}. {r['san']:<6}{r['share']:5.0%} {q}", True, col), (px, y))
                pygame.draw.rect(screen, (70, 130, 80) if i == 0 else (60, 80, 120),
                                 (px, y + 22, int(r["share"] * (PANEL - 40)), 5))
                y += 34
            y += 4
            screen.blit(small.render("best line:", True, (170, 170, 170)), (px, y)); y += 20
            for line in wrap(" ".join(rows[0]["pv"]), 38)[:3]:
                screen.blit(small.render(line, True, (120, 230, 130)), (px, y)); y += 18
        else:
            for i, (mv, pr, san) in enumerate(raw_tops):
                col = (120, 230, 130) if i == 0 else (200, 200, 200)
                screen.blit(font.render(f"{i+1}. {san:<6} {pr:6.1%}", True, col), (px, y)); y += 34
        # raw policy (what the net "feels" before any search)
        if rows and raw_tops:
            y = max(y + 8, BOARD - 250)
            screen.blit(small.render("raw policy: " + "  ".join(f"{s} {p:.0%}" for _, p, s in raw_tops[:3]),
                                     True, (130, 150, 190)), (px, y))
        if probs is None:
            status = "game over: " + board.result(claim_draw=True)
        elif board.turn == human:
            status = "your turn"
        else:
            status = "bot thinking..."
        screen.blit(font.render(status, True, (250, 220, 100)), (px, BOARD - 110))
        hy = BOARD - 70
        for line in ("click piece, click target", "R reset  U undo  A arrows", "promotions auto-queen"):
            screen.blit(small.render(line, True, (140, 140, 140)), (px, hy))
            hy += 20
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
