"""Analysis board.

Usage
  uv run python -m chessbot.gui2 --ckpt checkpoints/best.pt --sims 400
  uv run python -m chessbot.gui2 --sims 0            # raw policy only
  uv run python -m chessbot.gui2 --engine random     # no torch needed
  uv run python -m chessbot.gui2 --sims 800 --search batched   # batched leaf evaluation

Manual by default: you play BOTH sides. The engine is a tool you reach for:
  Space / Best button  -> bot plays the best move for the side to move (one shot)
  E / Engine switch    -> continuous background analysis on/off
  1..4 / Off-W-B-Both  -> autoplay: bot takes over that side when analysis finishes
Left/Right/Home/End navigate history; playing from the past truncates the future.
F flip · A arrows · M mute · N new · U undo · C copy FEN · V load FEN · P copy PGN
F11 fullscreen · ? help

The analysis keeps its tree when the game advances (the subtree under the played line becomes the
next root), so playing a move continues the search instead of starting over. --no-reuse disables
that; new game / load FEN always start a fresh tree.

--fp16 uses half-precision inference (default: on for CUDA, off elsewhere); --no-fp16 forces
float32. The panel shows the active precision next to the search mode.
"""
import argparse
import datetime
import io
import math
import threading
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pygame

from .encoding import NUM_MOVES, encode_input, index_to_move, legal_mask

# ---------------------------------------------------------------- layout ----
W, H = 1280, 800
SQ = 84
BOARD = 8 * SQ
BX, BY = 34, 64
BARX, BARW = 8, 18
NAV_Y = 748
PX, PW = 718, 554
EVAL_R = pygame.Rect(PX, 64, PW, 64)
LINES_Y = 138
CTRL_R = pygame.Rect(PX, 364, PW, 172)
MOVES_R = pygame.Rect(PX, 544, PW, 172)
GRAPH_R = pygame.Rect(PX, 724, PW, 68)
PIECE_DIR = Path("assets/pieces")

# ---------------------------------------------------------------- palette ---
BG0, BG1 = (18, 21, 32), (11, 13, 20)
SURF = (26, 31, 43)
SURF2 = (32, 38, 53)
BORDER = (46, 54, 74)
TXT = (232, 236, 244)
TXT2 = (154, 163, 181)
TXT3 = (108, 116, 136)
LIGHT_SQ = (240, 217, 181)
DARK_SQ = (181, 136, 99)
CYAN = (53, 208, 186)
GREEN = (70, 196, 110)
BLUE = (91, 141, 239)
AMBER = (245, 185, 66)
RED = (229, 72, 77)
WHITE_BAR = (242, 240, 233)
BLACK_BAR = (34, 37, 47)
SCRIM = (8, 10, 16, 190)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c0, c1, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c0, c1))


# ------------------------------------------------------------------ sound ---
class Sounds:
    """Synthesized board sounds -- no assets. Master mute kills everything."""

    def __init__(self):
        self.ok = False
        self.muted = False
        self.bank = {}
        try:
            pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=256)
            self.ok = True
        except pygame.error:
            return
        rng = np.random.default_rng(7)
        sr = 22050

        def tone(freq, dur, decay, amp=0.5, noise=0.0, delay=0.0):
            n = int(sr * dur)
            t = np.arange(n) / sr
            w = np.sin(2 * np.pi * freq * t) * np.exp(-t / decay)
            if noise:
                w = w + noise * rng.normal(size=n) * np.exp(-t / 0.008)
            w *= amp
            out = np.zeros(int(sr * (dur + delay)))
            out[int(sr * delay):int(sr * delay) + n] += w
            return out

        def add(*ws):
            n = max(len(w) for w in ws)
            out = np.zeros(n)
            for w in ws:
                out[:len(w)] += w
            return out

        def mk(w):
            a = (np.clip(w, -1, 1) * 32000).astype(np.int16)
            cfg = pygame.mixer.get_init()      # (freq, size, channels) actually opened
            if cfg and cfg[2] == 2:
                a = np.column_stack((a, a))    # mono -> L/R
            return pygame.sndarray.make_sound(a)

        move = tone(210, 0.07, 0.018, 0.55, noise=0.22)
        cap = add(tone(130, 0.12, 0.03, 0.7, noise=0.4),
                  tone(90, 0.1, 0.025, 0.4, delay=0.035))
        t = np.arange(int(sr * 0.16)) / sr
        chk = 0.35 * np.sin(2 * np.pi * (880 - 1400 * t) * t) * np.exp(-t / 0.05)
        end = add(*(tone(f, 0.4, 0.14, 0.22) for f in (523.25, 659.25, 783.99)))
        ill = 0.25 * np.sign(np.sin(2 * np.pi * 110 * t[:int(sr * 0.09)])) * np.exp(
            -t[:int(sr * 0.09)] / 0.04)
        tick = tone(1200, 0.025, 0.008, 0.18)
        self.bank = {
            "move": mk(move),
            "capture": mk(cap),
            "castle": mk(add(move, tone(210, 0.07, 0.018, 0.5, noise=0.2, delay=0.06))),
            "check": mk(chk), "end": mk(end), "illegal": mk(ill), "tick": mk(tick),
        }

    def play(self, name):
        if self.ok and not self.muted and name in self.bank:
            self.bank[name].play()

    def toggle(self):
        if not self.ok:
            return False
        self.muted = not self.muted
        if self.muted:
            pygame.mixer.stop()
        return True


# ---------------------------------------------------------------- engines ---
class RandomEngine:
    name = "random · no model"
    mcts = None
    search = "simple"
    precision = "fp32"

    def policy(self, board):
        m = legal_mask(board).astype(np.float64)
        return m / m.sum()

    def rebuild(self, sims, cpuct):
        pass


class ModelEngine:
    def __init__(self, ckpt, sims, cpuct, search="simple", reuse=True, dtype=None):
        import torch
        from .model import build_model, resolve_precision
        from .search import MCTS
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_model().to(self.device).eval()
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device)["model"])
        self.sims, self.cpuct = sims, cpuct
        self.search = search
        self.reuse = reuse
        self.dtype = dtype
        self.precision = resolve_precision(self.device, dtype)[2]
        self.mcts = (MCTS(self.model, self.device, sims, cpuct, reuse=reuse, dtype=dtype)
                     if sims > 0 else None)
        self.name = f"{Path(ckpt).name} @ {self.device}"

    def policy(self, board):
        torch = self.torch
        from .model import autocast
        x = torch.from_numpy(encode_input(board))
        with torch.inference_mode(), autocast(self.device, self.dtype):
            logits = self.model(x.unsqueeze(0).to(self.device))[0][0].float().cpu().numpy()
        logits = np.where(legal_mask(board), logits, -np.inf).astype(np.float64)
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def rebuild(self, sims, cpuct):
        from .search import MCTS
        self.sims, self.cpuct = sims, cpuct
        self.mcts = (MCTS(self.model, self.device, sims, cpuct, reuse=self.reuse, dtype=self.dtype)
                     if sims > 0 else None)


class Analyzer:
    """Background MCTS for one position; generation counter cancels stale work.
    `batched` is forwarded to MCTS.search -- this is what makes --search work."""

    def __init__(self, mcts, batched=False):
        self.mcts = mcts
        self.batched = batched
        self.gen = 0
        self.cursor = 0
        self.snap = None
        self.root = None
        self.state = "idle"          # idle | running | done | error
        self.err = None

    def start(self, board, cursor):
        from .search import summarize
        if self.mcts is None:
            return
        self.gen += 1
        gen = self.gen
        self.cursor = cursor
        self.snap, self.root, self.state, self.err = None, None, "running", None
        b = board.copy()

        def progress(root, done):
            if gen == self.gen:
                self.snap = dict(summarize(b, root, done), gen=gen, cursor=cursor,
                                 total=self.mcts.sims, finished=False)

        def run():
            try:
                root = self.mcts.search(b, stop=lambda: gen != self.gen,
                                        progress=progress, batched=self.batched)
            except Exception as exc:                      # never leave state="running"
                if gen == self.gen:
                    self.err = f"{type(exc).__name__}: {exc}"
                    self.state = "error"
                return
            if gen == self.gen:
                if self.snap is None:
                    self.snap = dict(summarize(b, root, self.mcts.sims), gen=gen,
                                     cursor=cursor, total=self.mcts.sims)
                self.snap = dict(self.snap, finished=True)
                self.root = root
                self.state = "done"

        threading.Thread(target=run, daemon=True).start()

    def cancel(self):
        self.gen += 1
        self.snap, self.root, self.state, self.err = None, None, "idle", None

    @property
    def finished(self):
        return self.state == "done" and self.root is not None


# ---------------------------------------------------------------- widgets ---
class Button:
    def __init__(self, rect, text, kind="ghost", small=False):
        self.r = pygame.Rect(rect)
        self.text, self.kind, self.small = text, kind, small
        self.active = False
        self.enabled = True

    def draw(self, s, fonts, mouse):
        hov = self.enabled and self.r.collidepoint(mouse)
        if self.kind == "primary":
            bg = mix(CYAN, (255, 255, 255), 0.12 if hov else 0)
            fg = (10, 16, 18)
        elif self.kind == "toggle" and self.active:
            bg = mix(SURF2, CYAN, 0.4 if hov else 0.28)
            fg = CYAN
        else:
            bg = mix(SURF2, BORDER, 0.6 if hov else 0)
            fg = TXT if self.enabled else TXT3
        pygame.draw.rect(s, bg, self.r, border_radius=8)
        edge = (mix(BORDER, CYAN, 0.5) if (self.kind == "toggle" and self.active)
                else BORDER)
        pygame.draw.rect(s, edge, self.r, 1, border_radius=8)
        f = fonts["s"] if self.small else fonts["m"]
        t = f.render(self.text, True, fg)
        s.blit(t, t.get_rect(center=self.r.center))


class Slider:
    def __init__(self, rect, label, lo, hi, val, step, fmt, live=True):
        self.r = pygame.Rect(rect)
        self.label, self.lo, self.hi = label, lo, hi
        self.val = max(lo, min(hi, val))
        self.step, self.fmt, self.live = step, fmt, live
        self.dragging = False

    def track(self):
        return pygame.Rect(self.r.x + 78, self.r.centery - 3, self.r.w - 78 - 58, 6)

    def set_from_x(self, x):
        tr = self.track()
        t = max(0.0, min(1.0, (x - tr.x) / tr.w))
        v = self.lo + t * (self.hi - self.lo)
        self.val = round(v / self.step) * self.step
        self.val = max(self.lo, min(self.hi, self.val))

    def draw(self, s, fonts, mouse):
        s.blit(fonts["s"].render(self.label, True, TXT2), (self.r.x, self.r.y + 4))
        tr = self.track()
        pygame.draw.rect(s, BORDER, tr, border_radius=3)
        t = (self.val - self.lo) / (self.hi - self.lo)
        pygame.draw.rect(s, CYAN, pygame.Rect(tr.x, tr.y, int(tr.w * t), tr.h),
                         border_radius=3)
        cx = tr.x + int(tr.w * t)
        hov = self.dragging or self.r.collidepoint(mouse)
        pygame.draw.circle(s, mix(CYAN, (255, 255, 255), 0.25 if hov else 0),
                           (cx, tr.centery), 8)
        pygame.draw.circle(s, BG0, (cx, tr.centery), 8, 2)
        vt = fonts["mono_s"].render(self.fmt.format(self.val), True, TXT)
        s.blit(vt, vt.get_rect(midright=(self.r.right - 4, self.r.centery)))


class Switch:
    def __init__(self, rect, label, val):
        self.r = pygame.Rect(rect)
        self.label, self.val = label, val

    def pill(self):
        return pygame.Rect(self.r.right - 52, self.r.centery - 12, 46, 24)

    def draw(self, s, fonts, mouse):
        s.blit(fonts["s"].render(self.label, True, TXT2), (self.r.x, self.r.y + 4))
        p = self.pill()
        bg = mix(SURF2, CYAN, 0.55) if self.val else BORDER
        if p.collidepoint(mouse):
            bg = mix(bg, (255, 255, 255), 0.08)
        pygame.draw.rect(s, bg, p, border_radius=12)
        kx = p.right - 12 if self.val else p.x + 12
        pygame.draw.circle(s, TXT if self.val else TXT2, (kx, p.centery), 9)


class Stepper:
    def __init__(self, rect, label, lo, hi, val):
        self.r = pygame.Rect(rect)
        self.label, self.lo, self.hi = label, lo, hi
        self.val = max(lo, min(hi, val))
        self.minus = pygame.Rect(self.r.right - 100, self.r.y, 30, 30)
        self.plus = pygame.Rect(self.r.right - 30, self.r.y, 30, 30)

    def draw(self, s, fonts, mouse):
        s.blit(fonts["s"].render(self.label, True, TXT2), (self.r.x, self.r.y + 6))
        for b, ch in ((self.minus, "-"), (self.plus, "+")):
            hov = b.collidepoint(mouse)
            pygame.draw.rect(s, mix(SURF2, BORDER, 0.6 if hov else 0), b, border_radius=7)
            pygame.draw.rect(s, BORDER, b, 1, border_radius=7)
            t = fonts["m"].render(ch, True, TXT)
            s.blit(t, t.get_rect(center=b.center))
        vt = fonts["mono_s"].render(str(self.val), True, TXT)
        s.blit(vt, vt.get_rect(center=(self.r.right - 50, self.r.centery)))


class Segmented:
    def __init__(self, rect, options, idx=0):
        self.r = pygame.Rect(rect)
        self.options, self.idx = options, idx
        w = self.r.w // len(options)
        self.cells = [pygame.Rect(self.r.x + i * w, self.r.y, w, self.r.h)
                      for i in range(len(options))]

    def draw(self, s, fonts, mouse):
        pygame.draw.rect(s, SURF2, self.r, border_radius=8)
        pygame.draw.rect(s, BORDER, self.r, 1, border_radius=8)
        for i, (c, (label, _)) in enumerate(zip(self.cells, self.options)):
            if i == self.idx:
                pygame.draw.rect(s, mix(SURF2, CYAN, 0.35), c.inflate(-2, -2),
                                 border_radius=7)
            elif c.collidepoint(mouse):
                pygame.draw.rect(s, mix(SURF2, BORDER, 0.5), c.inflate(-2, -2),
                                 border_radius=7)
            t = fonts["s"].render(label, True, CYAN if i == self.idx else TXT2)
            s.blit(t, t.get_rect(center=c.center))

    @property
    def value(self):
        return self.options[self.idx][1]


# ------------------------------------------------------------------ pieces --
GLYPH = {"P": "\u2659", "N": "\u2658", "B": "\u2657",
         "R": "\u2656", "Q": "\u2655", "K": "\u2654"}


def load_pieces(fonts):
    imgs = {}
    for color in ("w", "b"):
        for s in "PNBRQK":
            f = PIECE_DIR / f"{color}{s}.png"
            if f.exists():
                img = pygame.image.load(str(f)).convert_alpha()
                imgs[color + s] = pygame.transform.smoothscale(img, (SQ - 8, SQ - 8))
    if len(imgs) == 12:
        return imgs
    imgs = {}
    gf = fonts["glyph"]
    for color in ("w", "b"):
        for s in "PNBRQK":
            fill = (250, 248, 240) if color == "w" else (38, 40, 50)
            edge = (30, 32, 40) if color == "w" else (215, 220, 232)
            base = gf.render(GLYPH[s], True, fill)
            out = pygame.Surface((base.get_w() + 4, base.get_h() + 4), pygame.SRCALPHA)
            shadow = gf.render(GLYPH[s], True, edge)
            for dx, dy in ((0, 1), (0, 3), (1, 2), (3, 2), (2, 0), (2, 4), (4, 1), (4, 3)):
                out.blit(shadow, (dx, dy))
            out.blit(base, (2, 2))
            imgs[color + s] = out
    return imgs


# ------------------------------------------------------------------- app ----
class App:
    def __init__(self, args):
        pygame.init()
        self.fullscreen = args.fullscreen
        size = (0, 0) if self.fullscreen else (W, H)   # (0,0) = desktop resolution
        self.screen = pygame.display.set_mode(
            size, pygame.FULLSCREEN if self.fullscreen else 0)
        self.canvas = pygame.Surface((W, H))
        self._update_view()
        pygame.display.set_caption("lapis engine — analysis board")
        self.fonts = {
            "title": pygame.font.SysFont("dejavusans", 21, bold=True),
            "h": pygame.font.SysFont("dejavusans", 18, bold=True),
            "m": pygame.font.SysFont("dejavusans", 17),
            "s": pygame.font.SysFont("dejavusans", 15),
            "xs": pygame.font.SysFont("dejavusans", 13),
            "mono": pygame.font.SysFont("dejavusansmono", 19),
            "mono_s": pygame.font.SysFont("dejavusansmono", 14),
            "big": pygame.font.SysFont("dejavusansmono", 30, bold=True),
            "glyph": pygame.font.SysFont("dejavusans,freeserif", SQ - 14),
        }
        self.clock = pygame.time.Clock()
        self.sounds = Sounds()
        self.pieces = load_pieces(self.fonts)
        try:
            pygame.scrap.init()
            self.clip_ok = pygame.scrap.get_init()
        except pygame.error:
            self.clip_ok = False

        if args.engine == "random":
            self.engine = RandomEngine()
        else:
            self.engine = ModelEngine(args.ckpt, args.sims, args.cpuct, args.search, args.reuse,
                                      args.fp16)
        self.analyzer = Analyzer(self.engine.mcts, self.engine.search == "batched")

        # board / history state
        self.start_board = chess.Board()
        self.board = chess.Board()
        self.moves, self.sans = [], []
        self.evals = [None]
        self.cursor = 0

        # ui state
        self.flipped = False
        self.show_arrows = True
        self.show_coords = True
        self.engine_on = self.engine.mcts is not None
        self.pending_best = False
        self.next_random_bot = 0.0
        self.selected = None
        self.drag_from = None
        self.dragging = False
        self.drag_pos = (0, 0)
        self.promo = None                    # (from, to) awaiting piece choice
        self.overlay = None                  # 'help' | 'fen'
        self.toasts = []
        self.disp_eval = 0.0
        self.cached_fen = None
        self.probs, self.raw_tops = None, []
        self.legal_targets = []
        self.handled_gen = -1
        self.err_gen = -1
        self.moves_scroll = 0
        self.thumb_drag = False
        self.graph_drag = False
        self.active_slider = None
        self.mouse = (0, 0)

        # widgets — header
        y, h, gap = 10, 32, 8
        x = W - 12

        def hb(w, text, kind="ghost"):
            nonlocal x
            x -= w
            b = Button((x, y, w, h), text, kind, small=True)
            x -= gap
            return b

        self.b_help = hb(34, "?")
        self.b_sound = hb(40, "\u266a", "toggle")
        self.b_sound.active = self.sounds.ok and not self.sounds.muted
        self.b_pgn = hb(56, "PGN")
        self.b_loadfen = hb(88, "Load FEN")
        self.b_copyfen = hb(88, "Copy FEN")
        self.b_flip = hb(56, "Flip")
        self.b_new = hb(56, "New")

        # widgets — nav row
        nx = BARX
        self.nav_btns = []
        for txt in ("|<", "<", ">", ">|"):
            self.nav_btns.append(Button((nx, NAV_Y, 36, 36), txt, small=True))
            nx += 42
        nx += 10
        self.b_best = Button((nx, NAV_Y, 118, 36), "\u25b6 Best", "primary")
        nx += 128
        self.sw_engine = Switch((nx, NAV_Y, 112, 36), "Engine", self.engine_on)
        nx += 122
        self.seg_auto = Segmented(
            (nx, NAV_Y, 196, 36),
            [("Off", "off"), ("W", "white"), ("B", "black"), ("Both", "both")])

        # widgets — controls card
        cw = (PW - 36) // 2
        cx0, cx1 = PX + 12, PX + 24 + cw
        r1, r2, r3 = CTRL_R.y + 14, CTRL_R.y + 66, CTRL_R.y + 118
        self.sl_sims = Slider((cx0, r1, cw, 34), "Sims", 50, max(1600, args.sims),
                              max(50, args.sims), 50, "{:.0f}", live=False)
        self.sl_cpuct = Slider((cx1, r1, cw, 34), "c-puct", 0.5, 4.0,
                               args.cpuct, 0.1, "{:.1f}", live=False)
        self.sl_temp = Slider((cx0, r2, cw, 34), "Temp", 0.0, 1.5,
                              args.temperature, 0.05, "{:.2f}")
        self.st_lines = Stepper((cx1, r2, cw, 34), "Lines", 1, 5, args.lines)
        self.sw_arrows = Switch((cx0, r3, cw, 34), "Arrows", True)
        self.sw_coords = Switch((cx1, r3, cw, 34), "Coords", True)
        self.sliders = [self.sl_sims, self.sl_cpuct, self.sl_temp]

        self.running = True
        self.t0 = time.time()
        self.position_changed()

    # ------------------------------------------------------------ view / util --
    def _update_view(self):
        sw, sh = self.screen.get_size()
        self.view_scale = min(sw / W, sh / H)
        self.view_off = (int((sw - W * self.view_scale) / 2),
                         int((sh - H * self.view_scale) / 2))

    def to_canvas(self, pos):
        ox, oy = self.view_off
        return (int((pos[0] - ox) / self.view_scale),
                int((pos[1] - oy) / self.view_scale))

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        size = (0, 0) if self.fullscreen else (W, H)
        self.screen = pygame.display.set_mode(
            size, pygame.FULLSCREEN if self.fullscreen else 0)
        self._update_view()

    def toast(self, text, color=TXT):
        self.toasts.append([text, time.time(), color])
        self.toasts = self.toasts[-3:]

    def sq_rect(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        c = 7 - f if self.flipped else f
        rr = r if self.flipped else 7 - r
        return pygame.Rect(BX + c * SQ, BY + rr * SQ, SQ, SQ)

    def sq_at(self, pos):
        x, y = pos
        if not (BX <= x < BX + BOARD and BY <= y < BY + BOARD):
            return None
        c, rr = (x - BX) // SQ, (y - BY) // SQ
        f = 7 - c if self.flipped else c
        r = rr if self.flipped else 7 - rr
        return chess.square(f, r)

    def game_over(self):
        return self.board.is_game_over(claim_draw=True)

    def autoplay_side(self):
        v = self.seg_auto.value
        if v == "white":
            return chess.WHITE
        if v == "black":
            return chess.BLACK
        if v == "both":
            return self.board.turn
        return None

    # ------------------------------------------------------------- history --
    def position_changed(self):
        self.cached_fen = None
        self.selected = None
        self.drag_from = None
        self.dragging = False
        self.promo = None
        self.pending_best = False
        self.analyzer.cancel()
        if self.engine_on and self.engine.mcts is not None and not self.game_over():
            self.analyzer.start(self.board, self.cursor)
        self.ensure_moves_visible()

    def push_move(self, mv):
        if mv not in self.board.legal_moves:
            self.sounds.play("illegal")
            return
        san = self.board.san(mv)
        was_capture = self.board.is_capture(mv)
        was_castle = self.board.is_castling(mv)
        del self.moves[self.cursor:]
        del self.sans[self.cursor:]
        del self.evals[self.cursor + 1:]
        self.board.push(mv)
        self.moves.append(mv)
        self.sans.append(san)
        self.evals.append(None)
        self.cursor += 1
        if self.game_over():
            self.sounds.play("end")
        elif self.board.is_check():
            self.sounds.play("check")
        elif was_castle:
            self.sounds.play("castle")
        elif was_capture:
            self.sounds.play("capture")
        else:
            self.sounds.play("move")
        self.position_changed()

    def jump(self, k):
        k = max(0, min(len(self.moves), k))
        if k == self.cursor:
            return
        self.cursor = k
        self.board = self.start_board.copy()
        for mv in self.moves[:k]:
            self.board.push(mv)
        self.sounds.play("tick")
        self.position_changed()

    def new_game(self):
        self.start_board = chess.Board()
        self.board = chess.Board()
        self.moves, self.sans, self.evals, self.cursor = [], [], [None], 0
        self.disp_eval = 0.0
        if self.engine.mcts is not None:
            self.engine.mcts.clear_tree()
        self.toast("new game", CYAN)
        self.position_changed()

    def undo(self):
        if not self.moves:
            return
        self.moves.pop()
        self.sans.pop()
        self.evals.pop()
        self.cursor = min(self.cursor, len(self.moves))
        self.board = self.start_board.copy()
        for mv in self.moves[:self.cursor]:
            self.board.push(mv)
        self.position_changed()

    def try_move(self, f, t):
        cands = [m for m in self.board.legal_moves
                 if m.from_square == f and m.to_square == t]
        if not cands:
            self.sounds.play("illegal")
            return False
        if any(m.promotion for m in cands):
            self.promo = (f, t)
            return True
        self.push_move(cands[0])
        return True

    # --------------------------------------------------------------- engine --
    def play_best(self):
        if self.game_over():
            self.toast("game is over", TXT2)
            return
        if self.engine.mcts is None:
            p = self.probs if self.probs is not None else self.engine.policy(self.board)
            self.push_move(self.sample_policy(p))
            return
        if self.analyzer.finished and self.analyzer.cursor == self.cursor:
            self.play_root()
            return
        self.pending_best = True
        if self.analyzer.state != "running":
            self.analyzer.start(self.board, self.cursor)
        self.toast("thinking\u2026", CYAN)

    def play_root(self):
        """Play from the finished tree. Guards a zero-visit root (cancelled or
        aborted search), where pick() with temperature>0 would divide by zero."""
        from .search import pick
        root = self.analyzer.root
        if root is None or not root.children or self.analyzer.cursor != self.cursor:
            p = self.probs if self.probs is not None else self.engine.policy(self.board)
            self.push_move(self.sample_policy(p))
            return
        total = sum(c.n for c in root.children.values())
        if total == 0:
            p = self.probs if self.probs is not None else self.engine.policy(self.board)
            self.push_move(self.sample_policy(p))
            return
        self.push_move(pick(root, self.sl_temp.val))

    def sample_policy(self, p):
        t = self.sl_temp.val
        if t <= 0:
            return index_to_move(int(p.argmax()), self.board)
        q = p ** (1.0 / t)
        q /= q.sum()
        return index_to_move(int(np.random.choice(NUM_MOVES, p=q)), self.board)

    def toggle_engine(self):
        if self.engine.mcts is None:
            self.toast("no search available (sims=0 or random engine)", AMBER)
            return
        self.engine_on = not self.engine_on
        self.sw_engine.val = self.engine_on
        if not self.engine_on:
            self.seg_auto.idx = 0
            self.analyzer.cancel()
        elif not self.game_over():
            self.analyzer.start(self.board, self.cursor)
        self.sounds.play("tick")

    def set_autoplay(self, idx):
        self.seg_auto.idx = idx
        if idx != 0 and self.engine.mcts is not None and not self.engine_on:
            self.engine_on = True
            self.sw_engine.val = True
            if not self.game_over():
                self.analyzer.start(self.board, self.cursor)
        self.sounds.play("tick")

    def commit_search_params(self):
        self.engine.rebuild(int(self.sl_sims.val), round(self.sl_cpuct.val, 2))
        self.analyzer.mcts = self.engine.mcts
        self.analyzer.batched = self.engine.search == "batched"
        if self.engine.mcts is None:
            self.engine_on = False
            self.sw_engine.val = False
            self.seg_auto.idx = 0
            self.analyzer.cancel()
        elif self.analyzer.state == "running" or (self.engine_on and not self.game_over()):
            self.analyzer.cancel()
            if self.engine_on and not self.game_over():
                self.analyzer.start(self.board, self.cursor)

    # ------------------------------------------------------------ clipboard --
    def clipboard_put(self, text, label):
        if not self.clip_ok:
            self.toast("clipboard unavailable", AMBER)
            return
        try:
            pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
            self.toast(label, GREEN)
        except pygame.error:
            self.toast("clipboard unavailable", AMBER)

    def copy_fen(self):
        self.clipboard_put(self.board.fen(), "FEN copied")

    def load_fen(self):
        if not self.clip_ok:
            self.toast("clipboard unavailable", AMBER)
            return
        try:
            raw = pygame.scrap.get(pygame.SCRAP_TEXT)
            fen = raw.decode("utf-8").strip().strip("\x00") if raw else ""
            b = chess.Board(fen)
        except (ValueError, UnicodeDecodeError, pygame.error):
            self.toast("clipboard has no valid FEN", RED)
            self.sounds.play("illegal")
            return
        self.start_board = b.copy()
        self.board = b
        self.moves, self.sans, self.evals, self.cursor = [], [], [None], 0
        if self.engine.mcts is not None:
            self.engine.mcts.clear_tree()
        self.toast("position loaded", GREEN)
        self.position_changed()

    def copy_pgn(self):
        game = chess.pgn.Game()
        game.headers["Event"] = "chessbot analysis"
        game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
        game.headers["White"] = "analysis"
        game.headers["Black"] = "analysis"
        if self.start_board.fen() != chess.STARTING_FEN:
            game.headers["SetUp"] = "1"
            game.headers["FEN"] = self.start_board.fen()
        node = game
        for mv in self.moves:
            node = node.add_variation(mv)
        if self.game_over():
            game.headers["Result"] = self.board.result(claim_draw=True)
        buf = io.StringIO()
        print(game, file=buf, end="\n\n")
        self.clipboard_put(buf.getvalue(), "PGN copied")

    # -------------------------------------------------------------- scrolling --
    def ensure_moves_visible(self):
        row = (self.cursor - 1) // 2 if self.cursor > 0 else 0
        vis = (MOVES_R.h - 26) // 22
        if row < self.moves_scroll:
            self.moves_scroll = row
        elif row >= self.moves_scroll + vis:
            self.moves_scroll = row - vis + 1
        self.clamp_scroll()

    def clamp_scroll(self):
        rows = max(1, (len(self.sans) + 1) // 2)
        vis = (MOVES_R.h - 26) // 22
        self.moves_scroll = max(0, min(self.moves_scroll, max(0, rows - vis)))

    def current_eval(self):
        snap = self.analyzer.snap
        if snap and snap.get("cursor") == self.cursor:
            return snap["white_value"]
        return self.evals[self.cursor]

    # ------------------------------------------------------------- events --
    def on_key(self, k):
        if k == pygame.K_F11:
            self.toggle_fullscreen()
            return
        if self.overlay:
            if k in (pygame.K_ESCAPE, pygame.K_QUESTION, pygame.K_h, pygame.K_f):
                self.overlay = None
            elif k == pygame.K_c:
                self.copy_fen()
            return
        if self.promo:
            if k == pygame.K_ESCAPE:
                self.promo = None
            return
        if k == pygame.K_ESCAPE:
            self.running = False
        elif k in (pygame.K_SPACE, pygame.K_b):
            self.play_best()
        elif k == pygame.K_e:
            self.toggle_engine()
        elif k == pygame.K_f:
            self.flipped = not self.flipped
        elif k == pygame.K_a:
            self.sw_arrows.val = self.show_arrows = not self.show_arrows
        elif k == pygame.K_m:
            if self.sounds.toggle():
                self.b_sound.active = not self.sounds.muted
        elif k == pygame.K_n:
            self.new_game()
        elif k == pygame.K_u:
            self.undo()
        elif k == pygame.K_c:
            self.copy_fen()
        elif k == pygame.K_v:
            self.load_fen()
        elif k == pygame.K_p:
            self.copy_pgn()
        elif k == pygame.K_LEFT:
            self.jump(self.cursor - 1)
        elif k == pygame.K_RIGHT:
            self.jump(self.cursor + 1)
        elif k == pygame.K_HOME:
            self.jump(0)
        elif k == pygame.K_END:
            self.jump(len(self.moves))
        elif k in (pygame.K_QUESTION, pygame.K_h):
            self.overlay = "help"
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.set_autoplay(k - pygame.K_1)

    def promo_tiles(self):
        f, t = self.promo
        r = self.sq_rect(t)
        down = r.y + 4 * SQ <= BY + BOARD
        tiles = []
        for i, piece in enumerate((chess.QUEEN, chess.KNIGHT, chess.ROOK, chess.BISHOP)):
            y = r.y + (i * SQ if down else -i * SQ)
            tiles.append((pygame.Rect(r.x, y, SQ, SQ), piece))
        return tiles

    def on_mouse_down(self, pos, button):
        if button == 3:
            self.selected = None
            self.promo = None
            return
        if button != 1:
            return
        if self.overlay:
            self.overlay = None
            return
        if self.promo:
            for r, piece in self.promo_tiles():
                if r.collidepoint(pos):
                    f, t = self.promo
                    self.promo = None
                    self.push_move(chess.Move(f, t, promotion=piece))
                    return
            self.promo = None
            return

        for b, fn in ((self.b_new, self.new_game),
                      (self.b_flip, lambda: setattr(self, "flipped", not self.flipped)),
                      (self.b_copyfen, self.copy_fen),
                      (self.b_loadfen, self.load_fen),
                      (self.b_pgn, self.copy_pgn),
                      (self.b_help, lambda: setattr(self, "overlay", "help"))):
            if b.r.collidepoint(pos):
                fn()
                return
        if self.b_sound.r.collidepoint(pos):
            if self.sounds.toggle():
                self.b_sound.active = not self.sounds.muted
            else:
                self.toast("no audio device", AMBER)
            return

        for b, k in zip(self.nav_btns,
                        (0, self.cursor - 1, self.cursor + 1, len(self.moves))):
            if b.r.collidepoint(pos):
                self.jump(k)
                return
        if self.b_best.r.collidepoint(pos):
            self.play_best()
            return
        if self.sw_engine.pill().collidepoint(pos):
            self.toggle_engine()
            return
        for i, c in enumerate(self.seg_auto.cells):
            if c.collidepoint(pos):
                self.set_autoplay(i)
                return

        for sl in self.sliders:
            if sl.r.collidepoint(pos):
                sl.dragging = True
                self.active_slider = sl
                sl.set_from_x(pos[0])
                return
        st = self.st_lines
        if st.minus.collidepoint(pos):
            st.val = max(st.lo, st.val - 1)
            return
        if st.plus.collidepoint(pos):
            st.val = min(st.hi, st.val + 1)
            return
        if self.sw_arrows.pill().collidepoint(pos):
            self.sw_arrows.val = self.show_arrows = not self.show_arrows
            return
        if self.sw_coords.pill().collidepoint(pos):
            self.sw_coords.val = self.show_coords = not self.show_coords
            return

        if MOVES_R.collidepoint(pos):
            sb = self.moves_scrollbar()
            if sb and sb["thumb"].collidepoint(pos):
                self.thumb_drag = True
                return
            self.click_move_cell(pos)
            return

        if GRAPH_R.collidepoint(pos):
            self.graph_drag = True
            self.graph_jump(pos[0])
            return

        sq = self.sq_at(pos)
        if sq is None or self.game_over():
            return
        pc = self.board.piece_at(sq)
        if self.selected is not None and sq != self.selected:
            if self.try_move(self.selected, sq):
                self.selected = None
                return
        if pc and pc.color == self.board.turn:
            self.selected = sq
            self.drag_from = sq
            self.drag_pos = pos
        else:
            self.selected = None

    def on_mouse_up(self, pos, button):
        if button != 1:
            return
        if self.active_slider:
            sl = self.active_slider
            sl.dragging = False
            self.active_slider = None
            if not sl.live:
                self.commit_search_params()
            return
        self.thumb_drag = False
        self.graph_drag = False
        if self.drag_from is not None:
            sq = self.sq_at(pos)
            if self.dragging and sq is not None and sq != self.drag_from:
                self.try_move(self.drag_from, sq)
                self.selected = None
            self.drag_from = None
            self.dragging = False

    def on_motion(self, pos):
        self.mouse = pos
        if self.active_slider:
            self.active_slider.set_from_x(pos[0])
            return
        if self.drag_from is not None:
            dx, dy = pos[0] - self.drag_pos[0], pos[1] - self.drag_pos[1]
            if dx * dx + dy * dy > 36:
                self.dragging = True
        if self.thumb_drag:
            sb = self.moves_scrollbar()
            if sb:
                rows = max(1, (len(self.sans) + 1) // 2)
                vis = (MOVES_R.h - 26) // 22
                t = (pos[1] - sb["track"].y) / max(1, sb["track"].h)
                self.moves_scroll = int(t * max(0, rows - vis))
                self.clamp_scroll()
        if self.graph_drag:
            self.graph_jump(pos[0])

    def graph_jump(self, x):
        n = len(self.evals)
        if n < 2:
            return
        t = (x - GRAPH_R.x - 6) / (GRAPH_R.w - 12)
        self.jump(int(round(t * (n - 1))))

    def moves_scrollbar(self):
        rows = max(1, (len(self.sans) + 1) // 2)
        vis = (MOVES_R.h - 26) // 22
        if rows <= vis:
            return None
        track = pygame.Rect(MOVES_R.right - 9, MOVES_R.y + 24, 5, MOVES_R.h - 30)
        th = max(20, int(track.h * vis / rows))
        ty = track.y + int((track.h - th) * self.moves_scroll / max(1, rows - vis))
        return {"track": track, "thumb": pygame.Rect(track.x, ty, track.w, th)}

    def click_move_cell(self, pos):
        y0 = MOVES_R.y + 24
        row = (pos[1] - y0) // 22 + self.moves_scroll
        if row < 0:
            return
        num_w = 40
        cell_w = (PW - num_w - 16) // 2
        x = pos[0] - MOVES_R.x - 8 - num_w
        if x < 0:
            ply = row * 2 + 1
        else:
            ply = row * 2 + (1 if x < cell_w else 2)
        if 1 <= ply <= len(self.moves):
            self.jump(ply)

    def on_wheel(self, y):
        if MOVES_R.collidepoint(self.mouse):
            self.moves_scroll -= y
            self.clamp_scroll()

    # -------------------------------------------------------------- update --
    def update(self, dt):
        fen = self.board.fen()
        if fen != self.cached_fen:
            self.cached_fen = fen
            if self.game_over():
                self.probs, self.raw_tops = None, []
            else:
                self.probs = self.engine.policy(self.board)
                self.raw_tops = []
                for i in np.argsort(self.probs)[::-1][:5]:
                    if self.probs[i] <= 0:
                        break
                    mv = index_to_move(int(i), self.board)
                    self.raw_tops.append((mv, float(self.probs[i]), self.board.san(mv)))

        self.legal_targets = ([m for m in self.board.legal_moves
                               if m.from_square == self.selected]
                              if self.selected is not None else [])

        snap = self.analyzer.snap
        if snap and snap.get("cursor") == self.cursor:
            self.evals[self.cursor] = snap["white_value"]

        if self.analyzer.state == "error" and self.analyzer.gen != self.err_gen:
            self.err_gen = self.analyzer.gen
            self.pending_best = False
            self.toast("search failed: " + (self.analyzer.err or "?"), RED)

        if (self.analyzer.finished and self.analyzer.gen != self.handled_gen
                and self.analyzer.cursor == self.cursor):
            self.handled_gen = self.analyzer.gen
            self.evals[self.cursor] = self.analyzer.snap["white_value"]
            side = self.autoplay_side()
            if self.pending_best:
                self.pending_best = False
                self.play_root()
            elif side is not None and self.board.turn == side and not self.game_over():
                self.play_root()

        side = self.autoplay_side()
        if (side is not None and self.engine.mcts is None and not self.game_over()
                and self.board.turn == side and self.probs is not None
                and time.time() >= self.next_random_bot):
            self.next_random_bot = time.time() + 0.25
            self.push_move(self.sample_policy(self.probs))

        target = self.current_eval()
        target = 0.0 if target is None else target
        self.disp_eval += (target - self.disp_eval) * min(1.0, dt * 8)

    # ---------------------------------------------------------------- draw --
    def draw_arrow(self, surf, a, b, color, width):
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1:
            return
        ux, uy = dx / L, dy / L
        head = 16 + width
        ex, ey = bx - ux * head, by - uy * head
        pygame.draw.line(surf, color, (ax, ay), (ex, ey), width)
        px, py = -uy, ux
        p1 = (bx, by)
        p2 = (ex + px * head * 0.5, ey + py * head * 0.5)
        p3 = (ex - px * head * 0.5, ey - py * head * 0.5)
        pygame.draw.polygon(surf, color, (p1, p2, p3))

    def draw_board(self, s):
        frame = pygame.Rect(BX - 4, BY - 4, BOARD + 8, BOARD + 8)
        pygame.draw.rect(s, SURF2, frame, border_radius=6)
        for sq in chess.SQUARES:
            f, r = chess.square_file(sq), chess.square_rank(sq)
            dark = (f + r) % 2 == 0
            pygame.draw.rect(s, DARK_SQ if dark else LIGHT_SQ, self.sq_rect(sq))
        if self.cursor > 0:
            lm = self.moves[self.cursor - 1]
            for sq in (lm.from_square, lm.to_square):
                ov = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
                ov.fill((*AMBER, 90))
                s.blit(ov, self.sq_rect(sq).topleft)
        if self.selected is not None:
            ov = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
            ov.fill((*CYAN, 100))
            s.blit(ov, self.sq_rect(self.selected).topleft)
            for mv in self.legal_targets:
                r = self.sq_rect(mv.to_square)
                if self.board.piece_at(mv.to_square) or self.board.is_en_passant(mv):
                    pygame.draw.circle(s, (20, 24, 30), r.center, SQ // 2 - 5, 5)
                else:
                    pygame.draw.circle(s, (20, 24, 30), r.center, 9)
        if self.board.is_check():
            ksq = self.board.king(self.board.turn)
            if ksq is not None:
                r = self.sq_rect(ksq)
                ov = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
                for rad, a in ((SQ // 2, 70), (SQ // 3, 110), (SQ // 5, 160)):
                    pygame.draw.circle(ov, (*RED, a), (SQ // 2, SQ // 2), rad)
                s.blit(ov, r.topleft)

        for sq, pc in self.board.piece_map().items():
            if self.dragging and sq == self.drag_from:
                continue
            key = ("w" if pc.color == chess.WHITE else "b") + pc.symbol().upper()
            img = self.pieces[key]
            r = self.sq_rect(sq)
            s.blit(img, img.get_rect(center=r.center))
        if self.dragging and self.drag_from is not None:
            pc = self.board.piece_at(self.drag_from)
            if pc:
                key = ("w" if pc.color == chess.WHITE else "b") + pc.symbol().upper()
                img = self.pieces[key]
                s.blit(img, img.get_rect(center=self.mouse))

        if self.show_coords:
            bottom_rank = 7 if self.flipped else 0
            for i in range(8):
                file_ch = "abcdefgh"[7 - i if self.flipped else i]
                rank_ch = str(i + 1 if self.flipped else 8 - i)
                bottom_sq = chess.square(7 - i if self.flipped else i, bottom_rank)
                r = pygame.Rect(BX + i * SQ, BY + BOARD - SQ, SQ, SQ)
                f, rk = chess.square_file(bottom_sq), chess.square_rank(bottom_sq)
                col = LIGHT_SQ if (f + rk) % 2 == 0 else DARK_SQ
                t = self.fonts["xs"].render(file_ch, True, col)
                s.blit(t, (r.right - 12, r.bottom - 16))
                left_sq = chess.square(7 if self.flipped else 0,
                                       i if self.flipped else 7 - i)
                r2 = pygame.Rect(BX, BY + i * SQ, SQ, SQ)
                f2, rk2 = chess.square_file(left_sq), chess.square_rank(left_sq)
                col2 = LIGHT_SQ if (f2 + rk2) % 2 == 0 else DARK_SQ
                t2 = self.fonts["xs"].render(rank_ch, True, col2)
                s.blit(t2, (r2.x + 4, r2.y + 3))

        if self.show_arrows:
            snap = self.analyzer.snap
            rows = (snap["rows"][:self.st_lines.val]
                    if snap and snap.get("cursor") == self.cursor and snap["rows"]
                    and snap.get("done", 0) > 0 else None)
            ov = pygame.Surface((BOARD, BOARD), pygame.SRCALPHA)

            def local(sq):
                r = self.sq_rect(sq)
                return (r.centerx - BX, r.centery - BY)

            if rows:
                for i, r in enumerate(rows):
                    col = (*GREEN, 215) if i == 0 else (*BLUE, 130)
                    w = max(4, int(r["share"] * 16)) if i == 0 else 5
                    self.draw_arrow(ov, local(r["move"].from_square),
                                    local(r["move"].to_square), col, w)
            elif self.raw_tops:
                for i, (mv, p, _) in enumerate(self.raw_tops[:self.st_lines.val]):
                    col = (*GREEN, 200) if i == 0 else (*BLUE, 120)
                    w = max(4, int(p * 16)) if i == 0 else 5
                    self.draw_arrow(ov, local(mv.from_square), local(mv.to_square), col, w)
            s.blit(ov, (BX, BY))

        if self.promo:
            scrim = pygame.Surface((BOARD, BOARD), pygame.SRCALPHA)
            scrim.fill((10, 12, 18, 120))
            s.blit(scrim, (BX, BY))
            mover = self.board.turn
            for r, piece in self.promo_tiles():
                pygame.draw.rect(s, (245, 243, 235), r.inflate(-4, -4), border_radius=8)
                pygame.draw.rect(s, CYAN if r.collidepoint(self.mouse) else BORDER,
                                 r.inflate(-4, -4), 2, border_radius=8)
                key = ("w" if mover == chess.WHITE else "b") + chess.piece_symbol(piece).upper()
                img = self.pieces[key]
                s.blit(img, img.get_rect(center=r.center))

        if self.game_over():
            res = self.board.result(claim_draw=True)
            if self.board.is_checkmate():
                big = "White wins" if res == "1-0" else "Black wins"
                sub = "by checkmate"
            elif res == "1/2-1/2":
                big = "Draw"
                sub = ("stalemate" if self.board.is_stalemate() else
                       "insufficient material" if self.board.is_insufficient_material() else
                       "repetition / 50-move rule")
            else:
                big, sub = res, ""
            card = pygame.Rect(BX + BOARD // 2 - 150, BY + BOARD // 2 - 56, 300, 112)
            sh = pygame.Surface((card.w + 12, card.h + 12), pygame.SRCALPHA)
            pygame.draw.rect(sh, (0, 0, 0, 110), sh.get_rect(), border_radius=14)
            s.blit(sh, (card.x - 6, card.y - 2))
            pygame.draw.rect(s, SURF, card, border_radius=12)
            pygame.draw.rect(s, AMBER, card, 1, border_radius=12)
            t = self.fonts["big"].render(big, True, TXT)
            s.blit(t, t.get_rect(center=(card.centerx, card.y + 36)))
            t2 = self.fonts["s"].render(sub, True, TXT2)
            s.blit(t2, t2.get_rect(center=(card.centerx, card.y + 64)))
            t3 = self.fonts["xs"].render("N new game \u00b7 \u2190 \u2192 review", True, TXT3)
            s.blit(t3, t3.get_rect(center=(card.centerx, card.y + 88)))

    def draw_eval_bar(self, s):
        r = pygame.Rect(BARX, BY, BARW, BOARD)
        pygame.draw.rect(s, BLACK_BAR, r, border_radius=5)
        v = max(-1.0, min(1.0, self.disp_eval))
        h = int(BOARD * (v + 1) / 2)
        wr = (pygame.Rect(r.x, r.bottom - h, r.w, h) if not self.flipped
              else pygame.Rect(r.x, r.y, r.w, h))
        if wr.h > 0:
            pygame.draw.rect(s, WHITE_BAR, wr, border_radius=5)
        pygame.draw.line(s, CYAN, (r.x, r.centery), (r.right, r.centery), 2)
        pygame.draw.rect(s, BORDER, r, 1, border_radius=5)

    def draw_panel(self, s):
        snap = self.analyzer.snap
        live = snap and snap.get("cursor") == self.cursor
        rows = (snap["rows"][:self.st_lines.val]
                if live and snap["rows"] and snap.get("visits", 0) > 0 else None)

        pygame.draw.rect(s, SURF, EVAL_R, border_radius=10)
        pygame.draw.rect(s, BORDER, EVAL_R, 1, border_radius=10)
        ev = self.current_eval()
        if ev is None:
            et = self.fonts["big"].render(" \u2014", True, TXT3)
            s.blit(et, (EVAL_R.x + 14, EVAL_R.y + 12))
        else:
            col = mix(TXT, GREEN if ev > 0 else RED, min(1.0, abs(ev) * 1.4))
            et = self.fonts["big"].render(f"{ev:+.2f}", True, col)
            s.blit(et, (EVAL_R.x + 14, EVAL_R.y + 12))
            wt = self.fonts["s"].render(f"white {(ev + 1) / 2:.0%}", True, TXT2)
            s.blit(wt, (EVAL_R.x + 150, EVAL_R.y + 24))
        if self.engine.mcts is None:
            state = "raw policy \u00b7 no search"
        elif self.analyzer.state == "error":
            state = "search error"
        elif not self.engine_on and not live:
            state = "engine off \u00b7 E to analyze"
        elif live and not snap.get("finished"):
            state = f"analyzing {snap['done']}/{snap['total']} \u00b7 {snap.get('visits', 0)} visits"
        elif live:
            state = f"done \u00b7 {snap.get('visits', 0)} visits"
        else:
            state = "idle"
        side = self.autoplay_side()
        if side is not None:
            state += "  \u00b7  bot: " + self.seg_auto.options[self.seg_auto.idx][0]
        st_col = (RED if self.analyzer.state == "error"
                  else CYAN if "analyzing" in state else TXT2)
        st = self.fonts["s"].render(state, True, st_col)
        s.blit(st, st.get_rect(midright=(EVAL_R.right - 14, EVAL_R.y + 24)))
        mode = "batched" if self.engine.search == "batched" else "simple"
        if getattr(self.engine, "precision", "fp32") != "fp32":
            mode += f" \u00b7 {self.engine.precision}"
        if self.engine.mcts is not None and getattr(self.engine, "reuse", False):
            mode += " \u00b7 reuse"
        nt = self.fonts["xs"].render(f"{self.engine.name} \u00b7 {mode}", True, TXT3)
        s.blit(nt, (EVAL_R.x + 14, EVAL_R.y + 44))

        y = LINES_Y
        head = ("search  \u00b7  visits \u00b7 Q" if rows
                else "policy  \u00b7  engine " + ("thinking" if live else "off"))
        s.blit(self.fonts["h"].render(head, True, TXT), (PX + 4, y))
        y += 26
        if rows:
            for i, r in enumerate(rows):
                col = GREEN if i == 0 else TXT
                q = f"{r['q']:+.2f}" if r.get("q") is not None else "  ?"
                line = f"{i + 1}. {r['san']:<7}{r['share']:5.0%}  {q}"
                s.blit(self.fonts["mono"].render(line, True, col), (PX + 8, y))
                bar = mix(SURF2, GREEN if i == 0 else BLUE, 0.7)
                pygame.draw.rect(s, bar, (PX + 250, y + 8,
                                          int(r["share"] * (PW - 270)), 6),
                                 border_radius=3)
                y += 28
            y += 2
            s.blit(self.fonts["xs"].render("best line", True, TXT3), (PX + 8, y))
            y += 16
            pv = " ".join(rows[0].get("pv", []))
            for ln in self.wrap(pv, 62)[:2]:
                s.blit(self.fonts["mono_s"].render(ln, True, GREEN), (PX + 8, y))
                y += 17
        else:
            for i, (mv, p, san) in enumerate(self.raw_tops[:self.st_lines.val]):
                col = GREEN if i == 0 else TXT2
                s.blit(self.fonts["mono"].render(f"{i + 1}. {san:<7}{p:6.1%}", True, col),
                       (PX + 8, y))
                pygame.draw.rect(s, mix(SURF2, BLUE, 0.6),
                                 (PX + 250, y + 8, int(p * (PW - 270)), 6),
                                 border_radius=3)
                y += 28
        if rows and self.raw_tops:
            rp = "  ".join(f"{san} {p:.0%}" for _, p, san in self.raw_tops[:3])
            s.blit(self.fonts["xs"].render("raw policy: " + rp, True, BLUE),
                   (PX + 8, CTRL_R.y - 20))

        pygame.draw.rect(s, SURF, CTRL_R, border_radius=10)
        pygame.draw.rect(s, BORDER, CTRL_R, 1, border_radius=10)
        for w in (*self.sliders, self.st_lines, self.sw_arrows, self.sw_coords):
            w.draw(s, self.fonts, self.mouse)

        self.draw_moves(s)
        self.draw_graph(s)

    def wrap(self, text, width):
        lines, cur = [], ""
        for w in text.split():
            if len(cur) + len(w) + 1 > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        return lines + ([cur] if cur else [])

    def draw_moves(self, s):
        pygame.draw.rect(s, SURF, MOVES_R, border_radius=10)
        pygame.draw.rect(s, BORDER, MOVES_R, 1, border_radius=10)
        s.blit(self.fonts["h"].render("moves", True, TXT), (MOVES_R.x + 10, MOVES_R.y + 4))
        cnt = self.fonts["xs"].render(f"{len(self.sans)} plies", True, TXT3)
        s.blit(cnt, cnt.get_rect(midright=(MOVES_R.right - 16, MOVES_R.y + 13)))
        y0 = MOVES_R.y + 24
        vis = (MOVES_R.h - 26) // 22
        num_w = 40
        cell_w = (PW - num_w - 16) // 2
        clip = s.get_clip()
        s.set_clip(pygame.Rect(MOVES_R.x + 2, y0, MOVES_R.w - 12, vis * 22))
        for row in range(self.moves_scroll, self.moves_scroll + vis):
            i0 = row * 2
            if i0 >= len(self.sans):
                break
            y = y0 + (row - self.moves_scroll) * 22
            nt = self.fonts["mono_s"].render(f"{row + 1}.", True, TXT3)
            s.blit(nt, (MOVES_R.x + 10, y + 3))
            for j in range(2):
                ply = i0 + j + 1
                if ply > len(self.sans):
                    continue
                r = pygame.Rect(MOVES_R.x + 8 + num_w + j * cell_w, y, cell_w - 4, 21)
                cur = ply == self.cursor
                hov = r.collidepoint(self.mouse)
                if cur:
                    pygame.draw.rect(s, mix(SURF2, CYAN, 0.4), r, border_radius=5)
                elif hov:
                    pygame.draw.rect(s, SURF2, r, border_radius=5)
                t = self.fonts["mono_s"].render(self.sans[ply - 1], True,
                                                CYAN if cur else TXT)
                s.blit(t, (r.x + 6, y + 3))
        s.set_clip(clip)
        sb = self.moves_scrollbar()
        if sb:
            pygame.draw.rect(s, BG0, sb["track"], border_radius=3)
            hov = sb["thumb"].collidepoint(self.mouse) or self.thumb_drag
            pygame.draw.rect(s, BLUE if hov else mix(BORDER, TXT3, 0.4),
                             sb["thumb"], border_radius=3)
        if not self.sans:
            t = self.fonts["s"].render("play a move \u2014 either side \u2014 to begin",
                                       True, TXT3)
            s.blit(t, t.get_rect(center=(MOVES_R.centerx, MOVES_R.centery + 8)))

    def draw_graph(self, s):
        pygame.draw.rect(s, SURF, GRAPH_R, border_radius=10)
        pygame.draw.rect(s, BORDER, GRAPH_R, 1, border_radius=10)
        inner = GRAPH_R.inflate(-12, -12)
        mid = inner.centery
        pygame.draw.line(s, BORDER, (inner.x, mid), (inner.right, mid), 1)
        n = len(self.evals)
        pts = []
        for i, e in enumerate(self.evals):
            if e is not None:
                x = inner.x + (inner.w * i / max(1, n - 1))
                y = mid - e * (inner.h / 2 - 2)
                pts.append((i, x, y, e))
        for (i0, x0, y0, e0), (i1, x1, y1, e1) in zip(pts, pts[1:]):
            avg = (e0 + e1) / 2
            col = mix(SURF, WHITE_BAR, 0.55) if avg > 0 else mix(SURF, RED, 0.35)
            pygame.draw.polygon(s, col, [(x0, mid), (x0, y0), (x1, y1), (x1, mid)])
        if len(pts) >= 2:
            pygame.draw.lines(s, TXT2, False, [(p[1], p[2]) for p in pts], 1)
        cx = inner.x + inner.w * self.cursor / max(1, n - 1)
        pygame.draw.line(s, AMBER, (cx, inner.y), (cx, inner.bottom), 2)
        if self.evals[self.cursor] is not None:
            cy = mid - self.evals[self.cursor] * (inner.h / 2 - 2)
            pygame.draw.circle(s, AMBER, (int(cx), int(cy)), 4)
        s.blit(self.fonts["xs"].render("eval graph \u00b7 click to jump", True, TXT3),
               (GRAPH_R.x + 8, GRAPH_R.y - 16))

    def draw_header(self, s):
        for i in range(52):
            pygame.draw.line(s, mix(SURF, BG0, i / 52), (0, i), (W, i))
        pygame.draw.line(s, mix(BORDER, CYAN, 0.35), (0, 52), (W, 52), 1)
        s.blit(self.fonts["title"].render("lapis engine ", True, TXT), (16, 6))
        s.blit(self.fonts["xs"].render(
            "analysis board \u00b7 you play both sides \u00b7 ? keys", True, TXT3), (16, 30))
        pygame.draw.circle(s, GREEN if self.engine_on else TXT3, (150, 16), 4)
        for b in (self.b_new, self.b_flip, self.b_copyfen, self.b_loadfen,
                  self.b_pgn, self.b_sound, self.b_help):
            b.draw(s, self.fonts, self.mouse)

    def draw_nav(self, s):
        for b in self.nav_btns:
            b.draw(s, self.fonts, self.mouse)
        self.b_best.draw(s, self.fonts, self.mouse)
        self.sw_engine.draw(s, self.fonts, self.mouse)
        self.seg_auto.draw(s, self.fonts, self.mouse)
        lab = self.fonts["xs"].render("autoplay", True, TXT3)
        s.blit(lab, (self.seg_auto.r.x, self.seg_auto.r.bottom + 3))

    def draw_toasts(self, s):
        now = time.time()
        self.toasts = [t for t in self.toasts if now - t[1] < 1.8]
        for i, (text, t0, col) in enumerate(self.toasts):
            a = max(0.0, 1.0 - (now - t0) / 1.8)
            t = self.fonts["s"].render(text, True, col)
            pad = t.get_rect().inflate(24, 12)
            pad.center = (BX + BOARD // 2, BY + BOARD - 26 - i * 34)
            ov = pygame.Surface((pad.w, pad.h), pygame.SRCALPHA)
            pygame.draw.rect(ov, (*BG0, int(210 * a)), ov.get_rect(), border_radius=9)
            pygame.draw.rect(ov, (*col, int(160 * a)), ov.get_rect(), 1, border_radius=9)
            ts = self.fonts["s"].render(text, True, col)
            ts.set_alpha(int(255 * a))
            ov.blit(ts, ts.get_rect(center=(pad.w // 2, pad.h // 2)))
            s.blit(ov, pad.topleft)

    def draw_overlay(self, s):
        if not self.overlay:
            return
        scrim = pygame.Surface((W, H), pygame.SRCALPHA)
        scrim.fill(SCRIM)
        s.blit(scrim, (0, 0))
        if self.overlay == "help":
            card = pygame.Rect(W // 2 - 300, H // 2 - 240, 600, 480)
            pygame.draw.rect(s, SURF, card, border_radius=14)
            pygame.draw.rect(s, CYAN, card, 1, border_radius=14)
            s.blit(self.fonts["h"].render("keyboard & mouse", True, TXT),
                   (card.x + 24, card.y + 18))
            rows = [
                ("click / drag", "move either side \u00b7 pawn to last rank picks a piece"),
                ("Space / B", "bot plays best move for the side to move"),
                ("E", "toggle continuous engine analysis"),
                ("1 / 2 / 3 / 4", "autoplay off / white / black / both"),
                ("\u2190 \u2192 Home End", "navigate move history"),
                ("click moves / graph", "jump to that position"),
                ("F  \u00b7  A", "flip board  \u00b7  toggle arrows"),
                ("N  \u00b7  U", "new game  \u00b7  undo last move"),
                ("C  \u00b7  V  \u00b7  P", "copy FEN  \u00b7  load FEN  \u00b7  copy PGN"),
                ("M  \u00b7  F11", "mute sound  \u00b7  toggle fullscreen"),
                ("right-click", "cancel selection"),
                ("Esc", "close overlay \u00b7 quit"),
            ]
            y = card.y + 52
            for k, v in rows:
                s.blit(self.fonts["mono_s"].render(k, True, CYAN), (card.x + 24, y))
                s.blit(self.fonts["s"].render(v, True, TXT2), (card.x + 220, y))
                y += 30
            s.blit(self.fonts["xs"].render(
                "playing from a past position replaces the future line", True, TXT3),
                (card.x + 24, card.bottom - 30))
        elif self.overlay == "fen":
            card = pygame.Rect(W // 2 - 340, H // 2 - 70, 680, 140)
            pygame.draw.rect(s, SURF, card, border_radius=14)
            pygame.draw.rect(s, CYAN, card, 1, border_radius=14)
            s.blit(self.fonts["h"].render("current FEN", True, TXT), (card.x + 20, card.y + 14))
            y = card.y + 46
            for ln in self.wrap(self.board.fen(), 74):
                s.blit(self.fonts["mono_s"].render(ln, True, TXT2), (card.x + 20, y))
                y += 18
            s.blit(self.fonts["xs"].render("C copy \u00b7 Esc close", True, TXT3),
                   (card.x + 20, card.bottom - 24))

    def draw(self):
        s = self.canvas
        for i in range(0, H, 4):
            pygame.draw.rect(s, mix(BG0, BG1, i / H), (0, i, W, 4))
        self.draw_header(s)
        self.draw_eval_bar(s)
        self.draw_board(s)
        self.draw_nav(s)
        self.draw_panel(s)
        self.draw_toasts(s)
        self.draw_overlay(s)
        if self.screen.get_size() == (W, H):
            self.screen.blit(self.canvas, (0, 0))
        else:
            self.screen.fill((0, 0, 0))
            tw, th = int(W * self.view_scale), int(H * self.view_scale)
            self.screen.blit(pygame.transform.scale(self.canvas, (tw, th)), self.view_off)
        pygame.display.flip()

    # ----------------------------------------------------------------- run --
    def run(self):
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.running = False
                elif e.type == pygame.KEYDOWN:
                    self.on_key(e.key)
                elif e.type == pygame.MOUSEBUTTONDOWN:
                    self.on_mouse_down(self.to_canvas(e.pos), e.button)
                elif e.type == pygame.MOUSEBUTTONUP:
                    self.on_mouse_up(self.to_canvas(e.pos), e.button)
                elif e.type == pygame.MOUSEMOTION:
                    self.on_motion(self.to_canvas(e.pos))
                elif e.type == pygame.MOUSEWHEEL:
                    self.on_wheel(e.y)
            self.update(dt)
            self.draw()
        self.analyzer.cancel()
        if self.sounds.ok:
            pygame.mixer.quit()
        pygame.quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["model", "random"], default="model")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--lines", "--topk", type=int, default=3)
    ap.add_argument("--search", choices=["simple", "batched"], default="simple",
                    help="search mode: simple (one leaf per network call) or batched")
    ap.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the analysis tree when the position advances "
                         "(--no-reuse starts every position from scratch)")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
                    help="half-precision inference (default: on for CUDA, off elsewhere)")
    args = ap.parse_args()
    args.lines = max(1, min(5, args.lines))
    App(args).run()


if __name__ == "__main__":
    main()
