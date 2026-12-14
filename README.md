# Lapis engine: a chess engine with a CNN and Monte-Carlo Tree Search

<p align="center">
  <img src="docs/Icon.png" alt="icon" width="128" />
</p>

A chess engine built from scratch in PyTorch. A residual convolutional network, trained on
millions of Lichess positions, predicts **which move to play** (policy) and **who is winning**
(value). An AlphaZero-style PUCT Monte-Carlo Tree Search uses both outputs to look ahead.
Includes a UCI engine, an evaluation framework with proper statistics, a pipeline for learning
from Stockfish, optional 3-4-5 piece endgame tablebases, an interactive analysis board,
**Lapis Studio** (a local FastAPI/WebSocket web GUI), and a native **Android app** powered by
C++20 MCTS and ExecuTorch XNNPACK.

![analysis board](docs/gui.png)

## Results

All numbers come from the included evaluation harness (`chessbot.eval`): a fixed, de-duplicated
opening book, both colours on every opening, 95% confidence intervals. "Elo" below is relative to
Stockfish's own `UCI_Elo` setting (see the note under the table).

| Bot | Opponent | Games | W / D / L | Score |
|---|---|---|---|---|
| Simple MCTS, 200 sims | Stockfish Elo 1500, 50 ms/move | 100 | 81 / 8 / 11 | **85.0%** |
| Batched MCTS, 400 sims (~75 ms/move) | Stockfish Elo 1900, 50 ms/move | 200 | 90 / 52 / 58 | **58.0%** (+56 ± 42 Elo vs the 1900 setting) |
| Batched MCTS, 0.3 s/move | Stockfish Elo 1900, 0.3 s/move (equal time) | 100 | 71 / 12 / 17 | **77.0%** |
| DAgger round 03, 0.3 s/move | Stockfish Elo 2200, 0.3 s/move (equal time) | 100 | 53 / 25 / 22 | **65.5%** (`2311 ± 62` relative perf. Elo) |
| DAgger round 03 + 5-piece Syzygy, 0.3 s/move | Stockfish Elo 2400, 0.3 s/move (equal time) | 100 | 40 / 38 / 22 | **59.0%** (`2463 ± 54` relative perf. Elo) |

**Batched vs simple search** (same weights, 0.5 s per move each): 65 W / 9 D / 2 L in 76 games; the
sequential test (SPRT, H0: +0 Elo, H1: +15 Elo) stopped early and accepted H1. The batched search
ran about 8,000 simulations per second, so it searches far deeper in the same time.

Score grows with search: moving from 400 to roughly 2,000 simulations per move lifted the score
against Stockfish 1900 from 58% to 77%.

### DAgger progression (170,660 Stockfish-labelled positions)

Three Dataset-Aggregation rounds were harvested from the bot's own games, labelled with Stockfish
and fine-tuned on the union of the baseline Lichess shard plus every completed round. Each round
was measured head-to-head against the previous checkpoint at 200 simulations per move:

| Round | New positions | Head-to-head vs the previous round |
|---|---|---|
| 01 | 18,650 | **+29.6 Elo** |
| 02 | 48,545 | **+74.1 Elo** |
| 03 | 103,465 | **+49.0 Elo** |
| **Cumulative** | **170,660** | **+152.7 Elo** vs `baseline_v2.pt` |

The cumulative round-03 checkpoint (`checkpoints/dagger_round_03_from_base.pt`) also scored 65.5%
(53 W / 25 D / 22 L) against Stockfish `UCI_Elo 2200` at `0.3 s/move`, running at about
`5,940 sims/s`. As with the other rows, `UCI_Elo` is calibrated for long time controls, so the
`2311 ± 62` figure is a relative performance rating for this short-movetime setup, not an absolute
rating.

With the full 5-piece Syzygy set enabled, the same checkpoint scored **59.0%** against Stockfish
`UCI_Elo 2400` over 100 games (**40 W / 38 D / 22 L**, `2463 ± 54` relative performance Elo) at
`0.3 s/move` with batched MCTS (`--batch-size 16`). That run also served as the descriptor stress
test: `SyzygyTablebase` opened the tables with `max_fds=512`, all 290 `.rtbw`/`.rtbz` files stayed
resident, and 100 games completed with **0 crashes and 0 segfaults**.

> **How to read these numbers.** Stockfish's `UCI_Elo` is calibrated for long time controls, so at
> these short move times the figures are *relative* results, not an absolute rating, and they are
> only comparable within the same setup. Early-stopped tests (the SPRT) overstate the size of a gap
> but reliably show its direction.

## How it works

```mermaid
flowchart LR
    A[Lichess PGN .zst] -->|preprocess| B[(memmap tensors)]
    B -->|train| C[PolicyValueNet]
    C --> D[MCTS / PUCT]
    D --> E[UCI server]
    D --> F[Analysis GUI]
    D --> H[Lapis Studio Web GUI]
    C -->|ExecuTorch XNNPACK| I[Android C++20 MCTS App]
    D -->|bot plays games| G[Stockfish labels positions]
    G -->|sf_label| B
```

**Board encoding** (`encoding.py`). Each position becomes an `18 x 8 x 8` tensor: 12 piece planes,
4 castling-rights planes, an en-passant plane and the halfmove clock. The board is always encoded
from the **side to move's point of view** (flipped when Black is to move, "own pieces" first), and
moves are flipped the same way. The network therefore learns one side of chess instead of two,
which effectively doubles the training data. Moves are encoded as `from * 64 + to` plus 66
under-promotions: 4,162 classes in total. `sanity_check.py` verifies the move round-trip, index
uniqueness and mirror symmetry on ~25,000 positions. Changing the encoding invalidates existing
data and checkpoints, so re-run `sanity_check.py` after any change.

**Network** (`model.py`). A residual CNN (128 channels, 8 blocks, ~11M parameters) with two heads:
a policy head producing logits over the 4,162 moves, and a value head producing a score in
`[-1, 1]` from the side to move's view.

**Training** (`train.py`). Loss is cross-entropy on the move played plus MSE on the value.
AdamW, one-cycle learning-rate schedule with warm-up, bf16 mixed precision, gradient clipping.
Inputs are memory-mapped from disk, so a few million positions train without loading them into
RAM. The last 5% of each dataset is held out for validation.

**Search** (`search.py`). PUCT Monte-Carlo Tree Search: the policy head provides move priors
(softmax over legal moves only), the value head evaluates leaves, and values are backed up with a
sign flip at every ply. Checkmate, stalemate, insufficient material, the 50-move rule and
repetitions are scored exactly rather than by the network. The move played is the most-visited
root move. Two modes share one class:
- `simple`: one position per network call (the reference implementation).
- `batched`: collects up to 16 leaves per call, using *virtual loss* so the leaves differ, plus an
  LRU *transposition cache* so a position reached twice is only evaluated once. With a batch size
  of 1 it reproduces the simple search exactly (tested), and on a GPU it reaches roughly 7,000-8,000
  simulations per second.

**Tree reuse** (`search.py`). After a move is played, the subtree under it becomes the next root,
so the previous search is not thrown away; this is on by default in the UCI engine, in `play.py`
and in the analysis board (`--no-reuse` disables it). Reuse is accepted only along the exact same
move history (same starting position and same moves), because repetition and 50-move scoring
depend on the history, not just on the position: a transposition, a new game or a different line
starts a fresh tree. The requested simulations then mean *new* simulations on top of the retained
visits; the UCI `info nodes`/`nps` report only the work done for the current move, and the analysis
board shows the total visits.

**Half-precision inference** (`--fp16`, on by default on CUDA). Leaf evaluation runs the network
under `torch.autocast`: conv/linear use fp16 (or bf16 with `--dtype bf16`) while BatchNorm, the
policy softmax and the `tanh` value stay float32, so no weight conversion or checkpoint change is
needed. On CPU the default is float32 (fp16 autocast is usually slower there); `--no-fp16` forces
float32 everywhere. `bench_search.py --dtype fp32,fp16` compares both. On a laptop GPU fp16 cuts a
single forward pass by up to ~3x, but the Python tree search dominates the batched loop, so
end-to-end sims/s gains are modest today and grow with batch size and network size.

**Syzygy endgame tablebases** (`syzygy.py`, optional). Positions with at most five pieces and no
castling rights are probed through `chess.syzygy`. At the **root** the tablebase returns an exact
move and value immediately: no simulations are burned and the network is never called, which the
UCI server reports as `depth 1 ... nodes 0 tbhits 1`. Winning moves minimise DTZ (fastest
conversion), losing moves maximise resistance, draws prefer a true draw over a cursed win, and
captures/pawn moves break ties. At **leaves** the O(1) WDL probe returns an exact `+1 / 0 / -1`
that is backed up instead of the network value, in both the simple and batched searches; the
transposition cache cannot shadow it. The 50-move rule is applied everywhere: cursed wins and
blessed losses (`wdl = ±1`), and any line whose zeroing move cannot happen before the counter
reaches 100 (`halfmove_clock + |dtz| > 100`), score as a draw. `syzygy=None` leaves the search
bit-identical to the pre-tablebase version. `tb_hits` / `tb_root_hits` are exposed in `MCTS.stats`
and as `tbhits <n>` in UCI `info` lines.

**Learning from Stockfish** (`sf_label.py`). Human games only contain positions humans reach. This
script lets the bot play (sampling its own moves, with a few random opening plies), and has
Stockfish label **every position it visits** with its best move and evaluation. Training on that
data teaches the network what to do in the situations it actually gets into (a DAgger-style
loop). The output has the same format as the human dataset, so `train.py --data` accepts both.

**UCI engine** (`uci_server.py`). Exposes the bot over the standard UCI protocol: `go movetime`
(milliseconds), `go nodes` (one simulation = one node), clock-based budgets, and `info nodes/nps/
score` lines, plus tree reuse between moves (`ucinewgame` clears it, `--no-reuse` turns it off).
`option name SyzygyPath type string` reloads tablebases at runtime, and `info ... tbhits <n>` reports
how many positions were finished by the tablebase. This is what the evaluation harness drives, and
it can be used from any UCI GUI.

**Time management** (`time_manager.py`). With `go wtime/btime/winc/binc` (and optional
`movestogo`) the engine splits the budget into a *soft* limit and a *hard* limit. The per-move
share is `usable / moves_left + 0.8 * increment`, where `usable = clock - overhead`; the overhead
(0.05-0.2 s) covers Python tree work, UCI I/O and one evaluation batch, so the engine never flags on
latency. `moves_left` is `movestogo` when the GUI sends it, otherwise a phase estimate from the
move number and piece count (about 40 at the start, 10 in a late endgame). The soft limit stops the
search early once one root move has at least 32 visits, twice the runner-up's visits plus 8, and
half of all root visits (it uses the current tree, so it also works after reuse); the hard limit
is three times the soft limit (or soft + 0.25 s if that is larger), capped at 80% of the usable
clock, and is the ceiling. When the clock is down to about eight
increments the engine panics: a much smaller budget, a minimum of one simulation and batch size 1,
so it always returns a move in time. An explicit `go movetime` or `go nodes` is honoured exactly as
before, with no early stop.

**Analysis board** (`gui2.py`). A pygame board where you play both sides and use the engine as a
tool: live search evaluation, an evaluation bar and graph, top-move arrows, a move list with
navigation through the game history, a one-shot "best move" button, optional autoplay for either
side, board flip, and copy/load of FEN and PGN. Its analysis keeps the search tree when the game
advances, so playing a move continues the previous search (`--no-reuse` starts over; new game /
load FEN always do). A simpler play-against-the-bot viewer is in `gui.py`.

## Quick start

### Requirements
- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU is strongly recommended for training (CPU works but is slow)
- [Stockfish](https://stockfishchess.org/download/) for evaluation and position labelling
- Games from the [Lichess open database](https://database.lichess.org/) (`.pgn.zst` files)

```bash
git clone <your-repo-url>
cd chessbot
uv sync
```

Run everything **from the repository root**, e.g. `uv run python -m chessbot.play ...`.
Data, checkpoints and logs are not stored in the repository (see `.gitignore`).

### 1. Prepare data
```bash
# place a Lichess .pgn.zst file in data/raw/, then:
uv run python -m chessbot.preprocess --pgn data/raw/<month>.pgn.zst \
    --max-games 150000 --min-elo 1800 --use-eval
```
About 6 million positions take roughly 7 GB on disk.

### 2. Train
```bash
uv run python -m chessbot.train --data data/processed --epochs 15 --batch 512 --compile
tensorboard --logdir runs        # optional: watch the curves
```
Writes `checkpoints/latest.pt` and `checkpoints/best.pt` (best validation loss).

### 3. Play
```bash
uv run python -m chessbot.gui2 --ckpt checkpoints/best.pt --sims 400     # analysis board
uv run python -m chessbot.gui  --ckpt checkpoints/best.pt --sims 400     # simple viewer
uv run python -m chessbot.play --ckpt checkpoints/best.pt --sims 800 --search batched --vs human
uv run python -m chessbot.play --ckpt checkpoints/best.pt --sims 800 --search batched --vs stockfish --engine "$SF"
```
`--sims 0` plays the raw policy with no search (fast, much weaker). `--search batched` is much
faster than the default `simple`; the analysis board and `play.py` also keep their search tree
between moves unless you pass `--no-reuse`. `--fp16`/`--no-fp16` select the inference precision
(default: on for CUDA, off elsewhere); `bench_search.py --dtype fp32,fp16` measures the difference.

### 4. Web GUI (Lapis Studio)
A local browser interface that looks and feels like Lichess, with no Node build step:
```bash
uv run python -m chessbot.gui_server                       # http://127.0.0.1:8000
uv run python -m chessbot.gui_server --port 8000 --open-browser
uv run python -m chessbot.gui_server --ckpt checkpoints/best.pt --device cuda \
    --search batched --batch-size 16 --syzygy-path assets/syzygy
```
The server keeps **one** `chessbot.uci_server` subprocess alive, so the network and the 5-piece
tables load once and stay warm across games. The browser talks JSON over `/ws`; the backend
validates moves with `python-chess`, tracks repetition / 50-move state, and forwards only
`position`/`go`/`setoption`/`stop` over UCI.

What is in the UI:
- **Branding:** the lapis-block engine icon (`docs/Icon.png`, served as `static/icon.png`) sits in the
  top bar and is used as the browser favicon / Apple touch icon.
- **Layout:** a 40 px utility bar (hot-swappable checkpoint, connection dot, FEN/PGN import, flip,
  sound, `?` shortcuts), a board stage with a flush 22 px evaluation bar and 28 px player rows
  (captured-material diff and digital clock), and a 400 px tabbed dock: **Play**, **Engine &
  Search**, **Board / FEN**.
- **Board:** Chessground drag/click moves, legal destination dots, last-move and check highlights,
  promotion chooser, board flip, Web Audio move/capture/check/castle/end sounds, coordinates and
  PV-arrow toggles.
- **Live engine strip:** always visible above the tabs — evaluation (`+1.4`, `M3`, `TB Win` /
  `TB Draw`), depth, nodes, sims/s, TB hits, a clickable multi-move PV, and the **Infinite
  analysis** switch (`Space`). With MultiPV > 1 the strip stacks that many ranked lines, each with
  its own evaluation; every move is still clickable for a position preview.
- **Play:** Human vs Lapis, Lapis vs Lapis self-play, and a free Analysis board; a two-column move
  table with opening names, active-ply highlight, and the `|< < > >|` transport bar (flip,
  analyze, resign, copy PGN).
- **Engine & Search:** unrestricted budgets — `go nodes` (1–50 000), `go movetime` (0.05–30 s),
  clock base + increment, and `go infinite` with **Move now**; runtime `setoption` for checkpoint,
  search mode, batch size, cpuct, tree reuse and **MultiPV 1–10 lines**; Syzygy and overlay
  toggles.
- **Board / FEN:** arbitrary FEN plus presets (start, KQ vs K, Lucena, Philidor, tactical
  middlegame), PGN import for stepping through a game, and the game-mode selector.
- **Backend:** `/health` returns `{"status":"ok"}`, `/favicon.ico` serves the lapis-block icon
  (`static/icon.png`, falling back to 204 if it is missing) and `/favicon.svg` keeps the inline
  vector mark. Checkpoints hot-swap without restarting the server, and
  `--async-search` lets `go infinite` / `stop` work while the engine thinks.

Chessground and chess.js load as ES modules from jsDelivr; `static/style.css` carries the local
flat Lichess-style theme and a Unicode piece fallback if the piece sheet cannot be fetched. The GUI
needs `fastapi` and `uvicorn[standard]`, which are already in `pyproject.toml`.

### 5. Android App (ExecuTorch XNNPACK + C++20 MCTS)
A self-contained, offline Android port (`mobile/android`, package `com.lapis.chess`) featuring a
native C++20 search engine (`mobile/lapis-core`) paired with an ExecuTorch XNNPACK `.pte` neural
network evaluator (`batch_size` 1–15) and a Jetpack Compose UI:

<p align="center"><img src="docs/android.png" alt="Lapis Chess Android" width="320" /></p>
- **Prebuilt APK:** Download the latest `.apk` from the repository's **Releases** page and install
  it directly on any `arm64-v8a` Android 8.0+ (API 26+) device.
- **Features:**
  - Play as White, Play as Black, or toggle **Analyze** mode ON/OFF for live continuous search.
  - Configurable **Multi-PV (`1–5` lines)** with per-line centipawn scores and color-coded board arrows.
  - Simulations, Move Time, and Clock budgets, MCTS subtree reuse, `c_puct` & batch-size tuning,
    and FEN copy/import.
  - Bundled 3–4 piece Syzygy tablebases (`assets/syzygy`) plus one-tap in-app download of the
    complete 5-piece Syzygy set from Lichess.
  - Custom piece sprites from `assets/pieces/` and the `docs/Icon.png` launcher icon.

**Build from source:**
```bash
# 1. Export checkpoint to ExecuTorch XNNPACK (dynamic batch 1..15)
uv run python scripts/export_mobile.py --ckpt checkpoints/dagger_round_03_from_base.pt \
    --out mobile/fixtures/lapis_xnnpack.pte

# 2. Stage the .pte model, piece PNGs, and 3-4 piece Syzygy tables into Android assets
uv run python scripts/prepare_android_assets.py

# 3. Compile the debug APK (requires Android SDK/NDK + JDK 17)
cd mobile/android
gradle assembleDebug --no-daemon --console=plain
# Output: mobile/android/app/build/outputs/apk/debug/app-debug.apk
```

### 6. Endgame tablebases (optional)
```bash
# 3-4-5 piece Syzygy WDL + DTZ tables, ~984 MB (assets/syzygy/ is git-ignored)
uv run python scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5

# UCI engine: explicit path (or SYZYGY_PATH, or the default assets/syzygy)
uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --search batched \
    --sims 800 --syzygy-path assets/syzygy

# eval / DAgger pick up --syzygy-path too (and auto-use assets/syzygy when present)
uv run python -m chessbot.eval --ckpt checkpoints/best.pt --sims 400 --search batched \
    --elo 1900 --games 100 --book assets/book.pgn --syzygy-path assets/syzygy
```
A UCI GUI can set the same path at runtime with
`setoption name SyzygyPath value /path/to/assets/syzygy`; an empty value disables tablebases.
`go nodes N` normally means exactly N simulations, but an exact tablebase root is returned
immediately with `tbhits 1` and `nodes 0` (there is nothing left to search).

`SyzygyTablebase` opens the set with `max_fds=512`. The complete 3-4-5 piece set is 145 material
classes (290 `.rtbw` + `.rtbz` files); keeping all descriptors resident avoids the mmap/munmap
churn (and the descriptor-limit errors) caused by reopening the same tables on every probe. No
caller needs to pass the argument — it is the default for the UCI server, eval, DAgger and the GUI.

### 7. Improve with Stockfish-labelled data
```bash
uv run python -m chessbot.sf_label --engine "$SF" --ckpt checkpoints/best.pt \
    --out data/sf1 --games 1000
uv run python -m chessbot.train --data data/processed data/sf1 \
    --init checkpoints/best.pt --epochs 3 --lr 5e-4 --ckpt checkpoints/dagger1.pt
```
Compare the result with the previous checkpoint using the head-to-head evaluation below rather
than validation loss, because the validation mix changes when you add data.

### 8. DAgger rounds (collect -> label -> train)
`chessbot.dagger` runs one Dataset-Aggregation round at a time. Every round is immutable: the
harvest (`data/dagger/harvest/round_NN.jsonl`) and the Stockfish-labelled shard
(`data/dagger/round_NN/`, same format as `data/processed`) are written once and never
overwritten. Fine-tuning mixes the baseline Lichess shard with **all** completed rounds
(`D_0 ∪ D_1 ∪ ...`), upweighting the new data, and uses a gentle cosine schedule:

```bash
uv run python -m chessbot.dagger --round auto --engine "$SF" --games 200 --nodes 20000 \
    --jobs 8 --baseline-weight 1.0 --dagger-weight 3.0 --epochs 3
uv run python -m chessbot.dagger --stage label --round 03 --engine "$SF"
uv run python -m chessbot.dagger --stage train --round 03 --no-holdout
uv run python -m chessbot.dagger --dry-run --round 03 --engine "$SF"   # print the commands
```

`dagger_collect.py` plays rollouts with the current checkpoint (opening book, temperature and
opt-in Dirichlet root noise) and deduplicates positions with a persistent BLAKE2b index of the
canonical board, so a position and its colour mirror collapse into one sample and later rounds
never re-label old positions. `dagger_label.py` runs `--jobs` single-threaded Stockfish
processes, replays each position's move history (repetition and the 50-move rule are
history-dependent) and writes hard best-move targets with `tanh(cp/400)` values, mates clamped
to ±1.

### Use it as a UCI engine
```bash
uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --search batched --sims 800
```
`--progress` streams throttled `info` lines while a search runs (Lapis Studio uses it for live
telemetry); it is off by default, so evaluation harnesses still receive one final report. At
startup the engine also runs one dummy inference so the first search does not spend its whole
budget on lazy CUDA/cuDNN initialisation. `--async-search` runs `go` on a worker thread so
`stop`, `isready` and `quit` are processed while the engine thinks (required for `go infinite`;
Lapis Studio enables it).

## Evaluation harness

`chessbot.eval` plays matches against Stockfish at one or more Elo levels, or head-to-head between
two checkpoints:
- an opening book of unique positions built from real games (`make_book`); each opening is played
  twice with colours swapped
- W/D/L, score, and Elo difference with a **95% confidence interval**
- a sequential probability ratio test (SPRT, normal approximation of the trinomial W/D/L model,
  `alpha = beta = 0.05`) that stops a head-to-head match as soon as one checkpoint is
  statistically better, and prints the decision and the evidence
- limit modes: fixed simulations for the bot with timed Stockfish (`--mode sims`, default), equal
  time (`--mode time`), equal nodes (`--mode nodes`), or a real clock (`--mode clock --tc 60+0.6`),
  which exercises the engine's dynamic time management end to end

```bash
export SF=/path/to/stockfish            # fish shell: set -x SF /path/to/stockfish

# build an opening book (one game per unique opening)
uv run python -m chessbot.make_book --pgn data/raw/<month>.pgn.zst \
    --out assets/book.pgn --depth 10 --games 150 --min-elo 1800

# ladder against Stockfish, 100 games per level
uv run python -m chessbot.eval --ckpt checkpoints/best.pt --sims 400 --search batched \
    --elo 1500 --elo 1800 --elo 1900 --games 100 --book assets/book.pgn --opponent "$SF"

# two checkpoints head to head, stop when the SPRT decides
uv run python -m chessbot.eval --ckpt checkpoints/new.pt --opp-ckpt checkpoints/best.pt \
    --mode time --movetime 0.5 --search batched --games 400 --book assets/book.pgn --sprt 0 10

# A/B tree reuse itself: same weights, same search, one side keeps its tree
uv run python -m chessbot.eval --ckpt checkpoints/best.pt --opp-ckpt checkpoints/best.pt \
    --mode time --movetime 0.5 --search batched --reuse --no-reuse2 --games 400 \
    --book assets/book.pgn --sprt 0 10

# compare the two search modes with identical weights, equal time per move
uv run python -m chessbot.eval --ckpt checkpoints/best.pt --opp-ckpt checkpoints/best.pt \
    --search batched --search2 simple --mode time --movetime 0.5 --games 200 \
    --book assets/book.pgn --sprt 0 15

# test the harness itself, no GPU or Stockfish needed
uv run python -m chessbot.eval --bot-cmd "python -m chessbot.random_engine" \
    --opponent "python -m chessbot.random_engine" --games 6 --mode time
```

## Data format

The memory-mapped files read by `dataset.py`:

| File | Dtype | Shape | Description |
|------|-------|-------|-------------|
| `x.u8` | `uint8` | `(N, 18, 8, 8)` | Board encoding: 12 piece planes, 4 castling rights, en-passant, halfmove clock (divided by 100 when loaded) |
| `y.i32` | `int32` | `(N,)` | Move class index (0..4161) |
| `v.f4` | `float32` | `(N,)` | Value target in [-1, 1], from the side to move's view: the game result (optionally blended 50/50 with Lichess `[%eval]` annotations via `--use-eval`), or `tanh(centipawns / 400)` for Stockfish-labelled data |

## Project layout

```
chessbot/
├── chessbot/
│   ├── encoding.py       board <-> tensor, move <-> index (single source of truth)
│   ├── model.py          PolicyValueNet (policy + value heads)
│   ├── dataset.py        memory-mapped dataset
│   ├── preprocess.py     Lichess PGN -> training tensors
│   ├── train.py          training loop
│   ├── search.py         PUCT Monte-Carlo Tree Search
│   ├── syzygy.py         optional 3-4-5 piece Syzygy WDL/DTZ probing
│   ├── time_manager.py   soft/hard clock budgets, panic mode, `go` parsing
│   ├── sf_label.py       Stockfish-labelled data from the bot's own games
│   ├── dagger.py         one DAgger round: collect -> label -> weighted fine-tune
│   ├── dagger_collect.py self-play rollouts with dedup (DAgger step A)
│   ├── dagger_label.py   parallel Stockfish labelling -> immutable shards (step B)
│   ├── mock_engine.py    deterministic fake UCI engine for the DAgger tests
│   ├── uci_server.py     UCI engine wrapper
│   ├── eval.py           match harness (Stockfish ladder, head-to-head, SPRT)
│   ├── match_stats.py    Elo / confidence interval / SPRT math
│   ├── make_book.py      opening book builder
│   ├── random_engine.py  trivial UCI engine for testing the harness
│   ├── play.py           terminal play / quick match vs Stockfish
│   ├── gui.py            simple play viewer
│   ├── gui2.py           analysis board
│   ├── gui_server.py     Lapis Studio: FastAPI + WebSocket backend
│   └── static/           Lapis Studio frontend (index.html, style.css, app.js)
├── mobile/
│   ├── lapis-core/       portable C++20 MCTS, board encoder, Fathom Syzygy & unit tests
│   ├── android/          Android NDK JNI bridge, ExecuTorch XNNPACK evaluator & Compose UI
│   └── fixtures/         exported .pte model & golden parity test fixtures
├── assets/               piece images, opening book, optional syzygy tables
├── scripts/
│   ├── download_syzygy.py        3-4-5 piece Syzygy downloader (Lichess mirror)
│   ├── export_mobile.py          PyTorch -> ExecuTorch XNNPACK (.pte) exporter
│   └── prepare_android_assets.py stages .pte model, piece PNGs & 3-4pc Syzygy into APK
├── tests/
│   ├── test_syzygy.py    selection rules, MCTS/UCI wiring, real tables
│   ├── test_gui_server.py telemetry parsing, game/clock state, go commands
│   ├── test_uci_telemetry.py PV walker, warmup, `go infinite`, `setoption`
│   └── test_eval_cleanup.py best-effort engine shutdown
├── sanity_check.py       encoding tests (run after ANY encoding change)
├── test_eval.py          regression tests for the evaluation harness
├── test_search.py        regression tests for the search
├── test_dagger.py        regression tests for the DAgger pipeline
├── bench_search.py       simple vs batched speed benchmark
├── explore_data.py       data exploration helper
└── pyproject.toml
```

## Tests

```bash
uv run python sanity_check.py    # encoding round-trip + mirror symmetry
uv run python test_eval.py       # SPRT / confidence interval / UCI limits / book pairing
uv run python test_search.py     # search, virtual loss, cache, reuse, time management, threads
uv run python test_dagger.py     # DAgger collect/label/train contracts
uv run pytest                    # Syzygy + GUI + UCI telemetry + eval-cleanup (53 checks)
uv run python bench_search.py --ckpt checkpoints/best.pt   # sims/s on your GPU (needs a checkpoint)
```
`test_eval.py` needs no GPU, checkpoint or Stockfish. It exists because an earlier version of the
harness had statistical bugs (for example, an SPRT that treated a single draw as proof of
improvement); the tests keep them from coming back. `tests/test_syzygy.py` uses synthetic probes
for every selection rule and auto-skips the real-table cases unless `SYZYGY_PATH` or
`assets/syzygy` contains tables. `tests/test_gui_server.py` needs no server or checkpoint: it
tests UCI `info` parsing, the authoritative game/clock state, outcome reasons, tablebase
availability and `go` command construction. `tests/test_uci_telemetry.py` checks the PV walker and
the startup warmup without loading a checkpoint. `tests/test_eval_cleanup.py` proves a crashed
engine cannot mask the original error during shutdown.

## Limitations

- The Python search is fast enough for thousands of simulations per second on a GPU, and the native
  C++20 mobile search runs on-device via ExecuTorch XNNPACK, though both remain slower than
  classical alpha-beta engines like Stockfish.
- Endgame tablebases are optional and cover 3-4-5 pieces only; there is no opening book in play.
  The analysis board and Android app keep their search tree between moves, while the simple `gui.py`
  viewer starts every position from scratch.
- Strength is measured only against Stockfish's `UCI_Elo` handicap at short move times, so absolute
  strength (a real Elo) is not established.
- The DAgger gains are measured against the previous checkpoint at short move times; a longer
  time-control or tournament result is still missing.

## Roadmap

- Several more rounds of Stockfish-labelled fine-tuning, each judged with a head-to-head SPRT
- 6+ piece Syzygy tables and tablebase-aware tree reuse
- Move-history input planes and a larger network
- Running the engine as a Lichess bot for a public rating

## Acknowledgements

[Lichess open database](https://database.lichess.org/) for the games, [Stockfish](https://stockfishchess.org/)
for labelling and evaluation, [python-chess](https://python-chess.readthedocs.io/) for the rules
and UCI handling, and [PyTorch](https://pytorch.org/) / [ExecuTorch](https://pytorch.org/executorch/).
The approach is inspired by AlphaZero and Leela Chess Zero.

## License
Released under the [MIT License](LICENSE) — Copyright (c) 2026 niniblade. Chess piece sprites in `assets/pieces/` are credited to their respective authors.
