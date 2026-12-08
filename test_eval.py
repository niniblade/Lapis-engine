"""Regression tests for the evaluation harness.   Run:  uv run python test_eval.py
Covers the bugs found in review: SPRT draw handling, CI width, UCI time units / limits,
book pairing, cutechess argv shape. Needs no GPU, checkpoint or Stockfish."""
import contextlib, io, random, subprocess, sys, tempfile, time
from pathlib import Path

try:
    import torch  # noqa: F401
except Exception:  # lets the tests run on a machine without torch
    import types
    t = types.ModuleType("torch"); t.inference_mode = lambda: (lambda f: f)
    t.cuda = types.SimpleNamespace(is_available=lambda: False); sys.modules["torch"] = t

import chess
from chessbot import eval as E, match_stats as M, search as S, uci_server as U

N = 0
def ok(cond, msg):
    global N
    assert cond, "FAILED: " + msg
    N += 1; print("  ok -", msg)

print("match_stats")
ok(M.sprt_run(["D"], 0, 5).decision == "continue", "one draw does not decide the SPRT")
r = M.evaluate(40, 30, 30)
ok(50 < r.elo_err < 65, f"CI is a real 95% interval (half-width {r.elo_err:.0f} Elo for 100 games)")
ok(M.evaluate(0, 0, 0).games == 0, "evaluate() survives zero games")
def sim(true_elo, elo0, elo1, runs=150, draw=0.3, seed=7):
    rng = random.Random(seed); s = M.win_prob(true_elo); pw = s - draw / 2; h1 = 0
    for _ in range(runs):
        w = d = l = 0
        while True:
            x = rng.random(); w += x < pw; d += pw <= x < pw + draw; l += x >= pw + draw
            if (w + d + l) % 10 == 0:
                st = M.sprt_status(w, d, l, elo0, elo1)
                if st.decision != "continue": break
        h1 += st.decision == "H1"
    return h1 / runs
ok(sim(20, 0, 20) > 0.90, "SPRT accepts H1 when the engine really is +20 Elo")
ok(sim(0, 0, 20) < 0.12, "SPRT rarely accepts H1 when the engine is equal")

print("uci_server limits")
def fake_search(log):
    def f(board, sims=None, stop=None, progress=None, min_sims=0, **k):
        n = 0
        for _ in range(min(sims, 100000)):
            if stop and n >= min_sims and stop(): break
            time.sleep(0.001); n += 1
        log.append(n)
        root = S.Node(1.0); root.children = {m: S.Node(0.1) for m in board.legal_moves}
        next(iter(root.children.values())).n = n; root.n = n + 1
        return root
    return f
def go(srv, line, pos="position startpos"):
    srv.handle(pos); t = time.time()
    with contextlib.redirect_stdout(io.StringIO()): srv.handle(line)
    return (time.time() - t) * 1000
log = []; srv = U.UciServer(None, "cpu", 200, 1.5); srv.mcts.search = fake_search(log)
ms = go(srv, "go movetime 100"); ok(80 < ms < 250, f"go movetime 100 means 100 ms, not 100 s (took {ms:.0f} ms)")
go(srv, "go nodes 80");          ok(log[-1] == 80, "go nodes 80 runs exactly 80 simulations")
go(srv, "go");                   ok(log[-1] == 200, "bare go uses --sims")
go(srv, "go movetime 1");        ok(log[-1] >= U.MIN_SIMS, "tiny time budgets still get a minimum number of sims")
srv2 = U.UciServer(None, "cpu", 200, 1.5, movetime=0.05); srv2.mcts.search = fake_search(log)
go(srv2, "go nodes 40");         ok(log[-1] == 40, "an explicit go limit beats the command-line --movetime")
rng = random.Random(1); b = chess.Board()
while True:                                       # find a position with exactly one legal move
    if b.legal_moves.count() == 1: break
    if b.is_game_over(): b = chess.Board()
    b.push(rng.choice(list(b.legal_moves)))
before = len(log); go(srv, "go", pos=f"position fen {b.fen()}")
ok(len(log) == before, "single legal move is played without searching")
ok("--sims" in E.bot_uci_cmd("c.pt", 50, 1.5) and "--movetime" not in E.bot_uci_cmd("c.pt", 50, 1.5),
   "eval passes --sims through to the server")
ok("--fp16" in E.bot_uci_cmd("c.pt", 50, 1.5, fp16=True)
   and "--no-fp16" in E.bot_uci_cmd("c.pt", 50, 1.5, fp16=False)
   and "--fp16" not in E.bot_uci_cmd("c.pt", 50, 1.5, fp16=None),
   "bot_uci_cmd forwards --fp16/--no-fp16 and leaves auto alone")

print("book")
tmp = Path(tempfile.mkdtemp()) / "b.pgn"; games = []
for g in range(30):
    bd = chess.Board(); game = chess.pgn.Game(); nd = game
    for _ in range(12): m = rng.choice(list(bd.legal_moves)); bd.push(m); nd = nd.add_variation(m)
    games.append(str(game))
tmp.write_text("\n\n".join(games))
book = E.load_openings_pgn(str(tmp), 6)
ok(len(book) == len(set(chess.Board(f).epd() for f in book)) and all(chess.Board(f).is_valid() for f in book),
   "book positions are valid and unique")
ok(E.book_for_game(book, 0) == E.book_for_game(book, 1) != E.book_for_game(book, 2),
   "both colours play every opening, consecutive pairs differ")

print("cutechess argv")
import argparse
a = argparse.Namespace(bot_cmd=None, bot_ckpt="checkpoints/best.pt", sims=200, cpuct=1.5, device=None, opp_ckpt=None,
    sims2=200, opponent="/opt/sf", mode="time", movetime=0.05, nodes=1000, book="assets/book.pgn", book_depth=10,
    sprt=None, games=100, concurrency=1, seed=0, search="simple", search2=None, batch_size=16)
cmd = E.build_cutechess_cmd(a, elo=1500)
ok(all(" " not in c for c in cmd), "no argv element contains a space (each key=value is its own argument)")
ok("option.UCI_Elo=1500" in cmd and "option.UCI_LimitStrength=true" in cmd, "Stockfish options use option.Name=value")
ok(E.CUTE_SCORE_RE.findall("Score of bot vs sf: 12 - 8 - 5  [0.580] 25") == [("12", "8", "5")], "parses cutechess 'Score of' line")
ok(E.parse_tc("60+0.6") == (60.0, 0.6) and E.parse_tc("60") == (60.0, 0.0),
   "clock time controls parse as BASE+INC seconds")
a.mode, a.tc, a.movestogo = "clock", "60+0.6", None
cmd = E.build_cutechess_cmd(a, elo=1500)
ok("tc=60+0.6" in cmd, "cutechess clock mode passes a real time control")

print("python backend smoke test (random engines, 4 games)")
out = subprocess.run([sys.executable, "-m", "chessbot.eval", "--bot-cmd", "python -m chessbot.random_engine",
    "--opponent", "python -m chessbot.random_engine", "--games", "4", "--mode", "time", "--movetime", "0.01",
    "--max-plies", "30"], capture_output=True, text=True, timeout=120).stdout
ok("W/D/L" in out and "game 4:" in out, "harness plays 4 games and reports W/D/L")
print(f"\nall {N} checks passed")
