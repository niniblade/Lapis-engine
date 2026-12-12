"""Evaluation harness for the chessbot: W/D/L, score and Elo +/- 95% CI over >=100 games from a
fixed, de-duplicated opening book, both colours of every opening, optional SPRT early stop.

Backends
  python    (default, tested) match loop over UCI engines in this process.
  cutechess (UNVERIFIED: written from the cutechess-cli docs, not run) shells out to cutechess-cli.
            Try it on 2 games first. Use --concurrency 1 when the bot uses the GPU.

Modes: how each side is limited
  sims   bot searches a fixed number of simulations (--sims), Stockfish gets --movetime seconds.
         (what your earlier hand-run matches did; the default)
  time   both sides get --movetime seconds per move (the bot's sims/s then decides its strength)
  nodes  both sides get --nodes (for the bot, 1 node == 1 simulation)
  clock  both sides play a real clock: --tc BASE+INC (seconds), optionally --movestogo N.
         This exercises the bot's dynamic time management (`go wtime/btime/winc/binc`).

Examples
  uv run python -m chessbot.make_book --pgn data/raw/2014-01.pgn.zst --out assets/book.pgn
  # ladder vs Stockfish, 100 games per level
  uv run python -m chessbot.eval --ckpt checkpoints/best.pt --sims 200 --elo 1500 --elo 1800 \
      --games 100 --book assets/book.pgn
  # two checkpoints head to head, stop as soon as the SPRT decides (H1: new is >= 10 Elo better)
  uv run python -m chessbot.eval --ckpt checkpoints/new.pt --opp-ckpt checkpoints/best.pt \
      --sims 200 --sims2 200 --games 400 --book assets/book.pgn --sprt 0 10
  # test the harness itself without Stockfish or a GPU
  uv run python -m chessbot.eval --bot-cmd "python -m chessbot.random_engine" \
      --opponent "python -m chessbot.random_engine" --games 6 --book assets/book.pgn --mode time
"""
import argparse
import contextlib
import math
import random
import re
import shlex
import subprocess
import sys
import time

import chess
import chess.engine
import chess.pgn

from .match_stats import evaluate, sprt_status
from .syzygy import default_syzygy_path
from .time_manager import parse_tc


# -------------------------------------------------------------------- book ----
def load_openings_pgn(path: str, depth: int, seed: int = 0) -> list[str]:
    """Unique opening positions (FEN after `depth` plies) from the games in `path`,
    in a seeded random order. Games shorter than `depth` plies are skipped."""
    fens, seen = [], set()
    with open(path, "r") as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            board = game.board()
            ok = True
            for i, node in enumerate(game.mainline()):
                if i >= depth:
                    break
                board.push(node.move)
            else:
                ok = board.ply() >= depth
            if not ok or board.is_game_over():
                continue
            key = board.epd()
            if key not in seen:
                seen.add(key)
                fens.append(board.fen())
    random.Random(seed).shuffle(fens)
    return fens


def book_for_game(book: list[str], g: int) -> str:
    """Games 2k and 2k+1 share an opening (colours swapped), so the book is used pairwise."""
    return book[(g // 2) % len(book)]


# ----------------------------------------------------------------- commands ----
def bot_uci_cmd(ckpt, sims, cpuct, device=None, search="simple", batch_size=16, reuse=True,
                fp16=None, syzygy_path=None) -> list[str]:
    """The bot as a UCI engine. Limits come from the `go` command, `--sims` is the fallback.
    fp16: True/False forces half/full precision; None leaves the server default (on for CUDA).
    syzygy_path: forwarded as --syzygy-path when set."""
    cmd = [sys.executable, "-m", "chessbot.uci_server", "--ckpt", ckpt,
           "--sims", str(sims), "--cpuct", str(cpuct), "--search", search,
           "--batch-size", str(batch_size), "--reuse" if reuse else "--no-reuse"]
    if fp16 is not None:
        cmd.append("--fp16" if fp16 else "--no-fp16")
    if syzygy_path is not None:
        cmd += ["--syzygy-path", str(syzygy_path)]
    if device:
        cmd += ["--device", device]
    return cmd


def reuse_flags(args):
    """(bot, opponent) tree-reuse settings.  --reuse2 defaults to --reuse."""
    bot = getattr(args, "reuse", True)
    opp = getattr(args, "reuse2", None)
    return bot, bot if opp is None else opp


def fp16_flags(args):
    """(bot, opponent) precision settings.  --fp16-2 defaults to --fp16."""
    bot = getattr(args, "fp16", None)
    opp = getattr(args, "fp16_2", None)
    return bot, bot if opp is None else opp


def _split_cmd(cmd: str) -> list[str]:
    """Split a command string; a bare 'python' token becomes this interpreter."""
    return [sys.executable if t == "python" else t for t in shlex.split(cmd)]


# ------------------------------------------------------------------ cutechess ----
CUTE_SCORE_RE = re.compile(r"Score of .+? vs .+?:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)")


def _cute_engine(name, cmd_tokens, extra=()):
    spec = ["-engine", f"name={name}", f"cmd={cmd_tokens[0]}"]
    spec += [f"arg={t}" for t in cmd_tokens[1:]]
    spec += ["proto=uci", *extra]
    return spec


def build_cutechess_cmd(args, elo=None) -> list[str]:
    import os
    cmd = ["cutechess-cli", "-concurrency", str(args.concurrency), "-repeat", "-recover",
           "-games", "2", "-rounds", str(math.ceil(args.games / 2)), "-srand", str(args.seed)]
    reuse_bot, reuse_opp = reuse_flags(args)
    fp16_bot, fp16_opp = fp16_flags(args)
    tb = getattr(args, "syzygy_path", None)
    bot = _split_cmd(args.bot_cmd) if args.bot_cmd else bot_uci_cmd(
        args.bot_ckpt, args.sims, args.cpuct, args.device, args.search, args.batch_size,
        reuse_bot, fp16_bot, tb)
    cmd += _cute_engine("bot", bot, [f"dir={os.getcwd()}"])
    if args.opp_ckpt:
        cmd += _cute_engine("opp", bot_uci_cmd(args.opp_ckpt, args.sims2, args.cpuct, args.device,
                                               args.search2 or args.search, args.batch_size,
                                               reuse_opp, fp16_opp, tb),
                            [f"dir={os.getcwd()}"])
    else:
        opts = ["option.Threads=1", "option.Hash=16"]
        if elo is not None:
            opts += ["option.UCI_LimitStrength=true", f"option.UCI_Elo={elo}"]
        cmd += _cute_engine("sf", _split_cmd(args.opponent), opts)
    if args.mode == "time":
        cmd += ["-each", f"st={args.movetime}"]
    elif args.mode == "clock":
        base, inc = parse_tc(args.tc)
        cmd += ["-each", f"tc={base:g}+{inc:g}"]
    elif args.mode == "nodes":
        cmd += ["-each", "tc=inf", f"nodes={args.nodes}"]
    else:
        raise SystemExit("--mode sims is only supported by the python backend")
    if args.book:
        cmd += ["-openings", f"file={args.book}", "format=pgn", "order=random",
                f"plies={args.book_depth}"]
    if args.sprt:
        cmd += ["-sprt", f"elo0={args.sprt[0]}", f"elo1={args.sprt[1]}", "alpha=0.05", "beta=0.05"]
    return cmd


def run_cutechess(args, elo=None):
    cmd = build_cutechess_cmd(args, elo)
    print(shlex.join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    found = CUTE_SCORE_RE.findall(out)
    if not found:
        print("could not parse cutechess output; last lines:\n" + "\n".join(out.splitlines()[-12:]))
        return None
    w, l, d = map(int, found[-1])          # "Score of bot vs X: W - L - D", bot = engine 1
    return evaluate(w, d, l, opp_elo=elo)


# --------------------------------------------------------------------- python ----
def _popen(cmd, timeout):
    return chess.engine.SimpleEngine.popen_uci(cmd, timeout=timeout)


def _quit_engine(engine) -> None:
    """Best-effort shutdown of a UCI engine.

    If the engine crashed, or the user hit Ctrl+C mid-search, ``quit()`` can raise
    ``EngineTerminatedError``.  Never let that secondary failure hide the original error:
    suppress it and fall back to killing/closing the underlying transport.
    """
    if engine is None:
        return
    with contextlib.suppress(Exception):
        engine.quit()
    transport = getattr(engine, "transport", None)
    if transport is not None:
        with contextlib.suppress(Exception):
            transport.kill()
        with contextlib.suppress(Exception):
            transport.close()
    with contextlib.suppress(Exception):
        engine.close()


def _sf_engine(args, elo):
    eng = _popen(_split_cmd(args.opponent), args.startup_timeout)
    try:
        cfg = {}
        if "Threads" in eng.options: cfg["Threads"] = 1
        if "Hash" in eng.options: cfg["Hash"] = 16
        if elo is not None and "UCI_Elo" in eng.options:
            cfg.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
        elif elo is None and "Skill Level" in eng.options:
            cfg["Skill Level"] = args.skill
        if cfg:
            eng.configure(cfg)
    except Exception:
        _quit_engine(eng)
        raise
    return eng


def _limit(args, who):
    """who: 'bot' | 'opp_bot' | 'sf'."""
    if args.mode == "nodes":
        return chess.engine.Limit(nodes=args.nodes)
    if args.mode == "sims" and who != "sf":
        return chess.engine.Limit(nodes=args.sims2 if who == "opp_bot" else args.sims)
    return chess.engine.Limit(time=args.movetime)


def _clock_limit(args, clocks, incs):
    """A real clock limit: python-chess turns this into `go wtime/btime/winc/binc`."""
    return chess.engine.Limit(white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                              white_inc=incs[chess.WHITE], black_inc=incs[chess.BLACK],
                              remaining_moves=args.movestogo)


def run_python(args, elo=None):
    reuse_bot, reuse_opp = reuse_flags(args)
    fp16_bot, fp16_opp = fp16_flags(args)
    tb = getattr(args, "syzygy_path", None)
    bot = _popen(_split_cmd(args.bot_cmd) if args.bot_cmd else bot_uci_cmd(
        args.bot_ckpt, args.sims, args.cpuct, args.device, args.search, args.batch_size,
        reuse_bot, fp16_bot, tb),
        args.startup_timeout)
    opp = None
    try:
        if args.opp_ckpt:
            opp = _popen(bot_uci_cmd(args.opp_ckpt, args.sims2, args.cpuct, args.device,
                                     args.search2 or args.search, args.batch_size, reuse_opp,
                                     fp16_opp, tb),
                         args.startup_timeout)
            opp_who = "opp_bot"
        else:
            opp, opp_who = _sf_engine(args, elo), "sf"
        book = (load_openings_pgn(args.book, args.book_depth, args.seed)
                if args.book else [chess.Board().fen()])
        if args.book:
            print(f"book: {len(book)} unique openings x 2 colours "
                  f"(needs >= {math.ceil(args.games / 2)} for no repeats)")

        w = d = l = capped = 0
        bot_nps, bot_ms = [], []
        clock_mode = args.mode == "clock"
        if clock_mode:
            base, inc = parse_tc(args.tc)
            clocks = {chess.WHITE: base, chess.BLACK: base}
            incs = {chess.WHITE: inc, chess.BLACK: inc}
        for g in range(args.games):
            board = chess.Board(book_for_game(book, g))
            bot_side = chess.WHITE if g % 2 == 0 else chess.BLACK
            flagged = None
            while not board.is_game_over(claim_draw=True) and board.ply() < args.max_plies:
                is_bot = board.turn == bot_side
                eng, who = (bot, "bot") if is_bot else (opp, opp_who)
                mover = board.turn
                t0 = time.time()
                limit = _clock_limit(args, clocks, incs) if clock_mode else _limit(args, who)
                res = eng.play(board, limit, info=chess.engine.INFO_ALL)
                elapsed = time.time() - t0
                if clock_mode:
                    clocks[mover] = clocks[mover] - elapsed + incs[mover]
                if is_bot:
                    bot_ms.append(elapsed * 1000)
                    if res.info.get("nps"):
                        bot_nps.append(res.info["nps"])
                board.push(res.move)
                if clock_mode and clocks[mover] < 0:
                    flagged = mover
                    break
            if flagged is not None:                       # ran out of time -> loss on time
                r = "0-1" if flagged == chess.WHITE else "1-0"
                print(f"note: {'white' if flagged == chess.WHITE else 'black'} flagged")
            else:
                r = board.result(claim_draw=True)
                if r == "*":
                    r, capped = "1/2-1/2", capped + 1      # ply cap -> draw
            bot_win = "1-0" if bot_side == chess.WHITE else "0-1"
            w += r == bot_win
            l += r == ("0-1" if bot_side == chess.WHITE else "1-0")
            d += r == "1/2-1/2"
            print(f"game {g+1}: {r}  bot={'white' if bot_side == chess.WHITE else 'black'}  "
                  f"(W{w}/D{d}/L{l})", flush=True)
            if args.sprt:                                   # true early stop
                st = sprt_status(w, d, l, args.sprt[0], args.sprt[1])
                if st.decision != "continue":
                    print(f"SPRT [{args.sprt[0]}, {args.sprt[1]}] decided {st.decision} "
                          f"after {st.games} games (LLR {st.llr:.2f}, bounds "
                          f"{st.bounds[0]:.2f}/{st.bounds[1]:.2f})  "
                          f"{'-> new is better' if st.decision == 'H1' else '-> not better'}")
                    break
    finally:
        # Ctrl+C or a crashed engine must not turn cleanup into a second exception.
        _quit_engine(bot)
        _quit_engine(opp)
    if capped:
        print(f"note: {capped} game(s) hit --max-plies and were counted as draws")
    if bot_ms:
        print(f"bot: {sum(bot_ms)/len(bot_ms):.0f} ms/move" +
              (f", {sum(bot_nps)/len(bot_nps):.0f} sims/s (from the engine's `info nps`)" if bot_nps else ""))
    return evaluate(w, d, l, opp_elo=elo)


# ------------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Evaluation harness for chessbot",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--backend", choices=["python", "cutechess"], default="python")
    ap.add_argument("--ckpt", "--bot-ckpt", dest="bot_ckpt", default="checkpoints/best.pt")
    ap.add_argument("--bot-cmd", default=None, help="run this UCI command as the bot instead of --ckpt")
    ap.add_argument("--opp-ckpt", default=None, help="head-to-head: opponent checkpoint")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--sims2", type=int, default=200, help="sims for --opp-ckpt")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--search", choices=["simple", "batched"], default="simple",
                    help="search mode of the bot: simple (one leaf per network call) or batched")
    ap.add_argument("--search2", choices=["simple", "batched"], default=None,
                    help="search mode of --opp-ckpt (default: same as --search); lets you play the "
                         "same checkpoint against itself with simple vs batched search")
    ap.add_argument("--batch-size", type=int, default=16, help="leaves per network call (batched)")
    ap.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the search tree between moves (pass --no-reuse to search from "
                         "scratch, e.g. to A/B the feature against --reuse2)")
    ap.add_argument("--reuse2", action=argparse.BooleanOptionalAction, default=None,
                    help="tree reuse for --opp-ckpt (default: same as --reuse)")
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None,
                    help="half-precision inference (default: on for CUDA, off elsewhere); "
                         "combine --no-fp16 with --fp16-2 to A/B precision at equal time")
    ap.add_argument("--fp16-2", dest="fp16_2", action=argparse.BooleanOptionalAction, default=None,
                    help="precision for --opp-ckpt (default: same as --fp16)")
    ap.add_argument("--opponent", default="/home/nini/Downloads/stockfish/stockfish-linux-x86-64-universal",
                    help="opponent UCI command (Stockfish)")
    ap.add_argument("--elo", type=int, action="append", default=None, help="UCI_Elo level; repeatable")
    ap.add_argument("--skill", type=int, default=20, help="Stockfish Skill Level if --elo omitted")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--book", default=None, help="PGN of opening games (see make_book)")
    ap.add_argument("--book-depth", type=int, default=10)
    ap.add_argument("--mode", choices=["sims", "time", "nodes", "clock"], default="sims")
    ap.add_argument("--movetime", type=float, default=0.05, help="seconds per move (Stockfish / time mode)")
    ap.add_argument("--tc", default="60+0.6", help="clock mode time control BASE+INC in seconds")
    ap.add_argument("--movestogo", type=int, default=None, help="clock mode: moves to the next control")
    ap.add_argument("--nodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1, help="cutechess only; keep 1 with a GPU bot")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--sprt", type=float, nargs=2, metavar=("ELO0", "ELO1"), default=None)
    ap.add_argument("--startup-timeout", type=float, default=15.0)
    ap.add_argument("--syzygy-path", default=None,
                    help="Syzygy tablebase directory for the bot(s); default: SYZYGY_PATH, then "
                         "assets/syzygy when it contains .rtbw files")
    args = ap.parse_args()
    if args.syzygy_path is None:
        args.syzygy_path = default_syzygy_path()
    random.seed(args.seed)
    run = run_python if args.backend == "python" else run_cutechess

    if args.book is None:
        print("warning: no --book, every game starts from the initial position "
              "(Stockfish at fixed Elo will repeat itself); use make_book.")
    if args.opp_ckpt:
        print("== head-to-head ==")
        res = run(args)
        if res:
            print(f"head-to-head: W/D/L {res.wdl}  score {res.score:.1%}  "
                  f"Elo {res.elo:+.1f} +/- {res.elo_err:.1f} (95% CI [{res.elo_lo:+.0f}, {res.elo_hi:+.0f}])")
        return

    summary = []
    for elo in (args.elo if args.elo else [None]):
        label = f"UCI_Elo {elo}" if elo else f"Skill {args.skill}"
        print(f"== vs {label} ==")
        res = run(args, elo)
        if res is None:
            continue
        perf = f"  perf. Elo {res.elo:.0f} +/- {res.elo_err:.0f}" if elo else \
               f"  Elo diff {res.elo:+.0f} +/- {res.elo_err:.0f}"
        line = f"{label}: W/D/L {res.wdl}  score {res.score:.1%}{perf}  (95% CI [{res.elo_lo:.0f}, {res.elo_hi:.0f}])"
        print(line); summary.append(line)
        if res.games < 30:
            print(f"  (only {res.games} games: the confidence interval is not meaningful yet)")
    if len(summary) > 1:
        print("\nsummary:\n  " + "\n  ".join(summary))
    print("note: UCI_Elo is calibrated for long time controls; at short movetimes Stockfish plays "
          "weaker than its label, so treat 'perf. Elo' as relative, not absolute.")


if __name__ == "__main__":
    main()
