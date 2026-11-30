# chessbot

A chess engine built from scratch with deep learning and tree search. A residual convolutional
network, trained on millions of Lichess positions, predicts **which move to play** (policy) and
**who is winning** (value). An AlphaZero-style Monte-Carlo Tree Search uses both outputs to look
ahead. Includes a UCI engine, an evaluation framework with proper statistics, and an interactive
analysis board.

<!-- Add a screenshot or GIF of the GUI here, e.g.:  ![analysis board](docs/gui.png) -->

## Results

Measured with the included evaluation harness (`chessbot.eval`): 100 games, a fixed de-duplicated
opening book, both colours on every opening, bot searching 200 simulations per move, Stockfish at
50 ms per move.

| Opponent (Stockfish `UCI_Elo`) | Games | W / D / L | Score |
|---|---|---|---|
| 1500 | 100 | 81 / 8 / 11 | **85.0%** |

Early, informal matches (20 games each, no opening book, before the harness existed) showed what
search adds:

| Setup | Opponent | Score |
|---|---|---|
| Raw policy (no search) | Elo 1500 | 42.5% |
| MCTS, 200 sims | Elo 1500 | 92.5% |
| MCTS, 400 sims | Elo 1900 | 62.5% |

> **How to read these numbers.** Stockfish's `UCI_Elo` is calibrated for long time controls, and at
> 50 ms per move it plays weaker than its label, so these are *relative* results, not an absolute
> rating. A score this lopsided (85%) also gives a wide error bar; the harness reports 95%
> confidence intervals so you can see how much a result really tells you. Treat the 20-game
> numbers as a rough sketch only.

## How it works

```mermaid
flowchart LR
    A[Lichess PGN .zst] -->|preprocess| B[(memmap tensors)]
    B -->|train| C[PolicyValueNet]
    C --> D[MCTS / PUCT]
    D --> E[UCI server]
    D --> F[Analysis GUI]
    D -->|bot plays games| G[Stockfish labels positions]
    G -->|sf_label| B
```

**Board encoding** (`encoding.py`). Each position becomes an `18 x 8 x 8` tensor: 12 piece planes,
4 castling-rights planes, an en-passant plane and the halfmove clock. The board is always encoded
from the **side to move's point of view** (flipped when Black is to move, "own pieces" first), and
moves are flipped the same way. The network therefore learns one side of chess instead of two,
which effectively doubles the training data. Moves are encoded as `from * 64 + to` plus 66
under-promotions: 4,162 classes in total. `sanity_check.py` verifies the move round-trip, index
uniqueness and mirror symmetry on ~25,000 positions.

**Network** (`model.py`). A residual CNN (128 channels, 8 blocks, ~11M parameters) with two heads:
a policy head producing logits over the 4,162 moves, and a value head producing a score in
`[-1, 1]` from the side to move's view.

**Training** (`train.py`). Loss is cross-entropy on the move played plus MSE on the value.
AdamW, one-cycle learning-rate schedule with warm-up, bf16 mixed precision, gradient clipping.
Inputs are memory-mapped from disk (`18 x 8 x 8` bytes per position, about 1.1 KB), so a few
million positions train without loading them into RAM. The last 5% of each dataset is held out for
validation. Value targets are the game result, optionally blended 50/50 with Lichess's `[%eval]`
annotations when a game has them (`--use-eval`).

**Search** (`search.py`). PUCT Monte-Carlo Tree Search: the policy head provides move priors
(softmax over legal moves only), the value head evaluates leaves, and values are backed up with a
sign flip at every ply. Checkmate, stalemate, insufficient material, the 50-move rule and
repetitions are scored exactly rather than by the network. The move played is the most-visited
root move.

**Learning from Stockfish** (`sf_label.py`). Human games only contain positions humans reach. This
script lets the bot play (sampling its own moves, with a few random opening plies), and has
Stockfish label **every position it visits** with its best move and evaluation. Training on that
data teaches the network what to do in the situations it actually gets into (a DAgger-style
loop). The output has the same format as the human dataset, so `train.py --data` accepts both.

**UCI engine** (`uci_server.py`). Exposes the bot over the standard UCI protocol: `go movetime`
(milliseconds), `go nodes` (one simulation = one node), clock-based budgets, and `info nodes/nps/
score` lines. This is what the evaluation harness drives.

**Evaluation framework** (`eval.py`, `match_stats.py`, `make_book.py`). Plays matches against
Stockfish at one or more Elo levels, or head-to-head between two checkpoints:
- opening book of unique positions built from real games; each opening is played twice with
  colours swapped
- W/D/L, score, and Elo difference with a **95% confidence interval**
- a sequential probability ratio test (SPRT) that stops a head-to-head match as soon as one
  checkpoint is statistically better; the harness prints the decision and the evidence
- three limit modes: fixed simulations for the bot (default), equal time, or equal nodes

**Analysis board** (`gui2.py`). A pygame board where you play both sides and use the engine as a
tool: live search evaluation, an evaluation bar and graph, top-move arrows, a move list with
navigation through the game history, a one-shot "best move" button, optional autoplay for either
side, board flip, and copy/load of FEN and PGN. A simpler play-against-the-bot viewer is in `gui.py`.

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
uv run python -m chessbot.train --epochs 15 --compile
tensorboard --logdir runs        # optional: watch the curves
```
Writes `checkpoints/latest.pt` and `checkpoints/best.pt` (best validation loss).

### 3. Play
```bash
uv run python -m chessbot.gui2 --sims 400          # analysis board
uv run python -m chessbot.gui  --sims 400          # simple viewer
uv run python -m chessbot.play --vs human --sims 200   # terminal
```
`--sims 0` plays the raw policy with no search (fast, much weaker).

### 4. Measure strength
```bash
export SF=/path/to/stockfish            # fish shell: set -x SF /path/to/stockfish

uv run python -m chessbot.make_book --pgn data/raw/<month>.pgn.zst \
    --out assets/book.pgn --depth 10 --games 150

# ladder against Stockfish, 100 games per level
uv run python -m chessbot.eval --ckpt checkpoints/best.pt --sims 200 \
    --elo 1500 --elo 1800 --games 100 --book assets/book.pgn --opponent "$SF"

# two checkpoints head to head, stop when the SPRT decides
uv run python -m chessbot.eval --ckpt checkpoints/new.pt --opp-ckpt checkpoints/best.pt \
    --sims 200 --sims2 200 --games 400 --book assets/book.pgn --sprt 0 10
```

### 5. Improve with Stockfish-labelled data
```bash
uv run python -m chessbot.sf_label --engine "$SF" --ckpt checkpoints/best.pt \
    --out data/sf1 --games 1000
uv run python -m chessbot.train --data data/processed data/sf1 \
    --init checkpoints/best.pt --epochs 3 --lr 5e-4 --ckpt checkpoints/dagger1.pt
```
Compare the result with the previous checkpoint using the head-to-head command above rather than
validation loss, because the validation mix changes when you add data.

### Use it as a UCI engine
```bash
uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --sims 200
```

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
│   ├── sf_label.py       Stockfish-labelled data from the bot's own games
│   ├── uci_server.py     UCI engine wrapper
│   ├── eval.py           match harness (Stockfish ladder, head-to-head, SPRT)
│   ├── match_stats.py    Elo / confidence interval / SPRT math
│   ├── make_book.py      opening book builder
│   ├── random_engine.py  trivial UCI engine for testing the harness
│   ├── play.py           terminal play / quick match vs Stockfish
│   ├── gui.py            simple play viewer
│   └── gui2.py           analysis board
├── assets/               piece images, opening book
├── sanity_check.py       encoding tests (run after ANY encoding change)
├── test_eval.py          regression tests for the evaluation harness
├── explore_data.py       data exploration helper
└── pyproject.toml
```

## Tests

```bash
uv run python sanity_check.py    # encoding round-trip + mirror symmetry
uv run python test_eval.py       # SPRT / confidence interval / UCI limits / book pairing
```
`test_eval.py` needs no GPU, checkpoint or Stockfish. It exists because an earlier version of the
harness had statistical bugs (for example, an SPRT that treated a single draw as proof of
improvement); the tests keep them from coming back.

## Limitations

- The search is single-threaded Python and evaluates one position per network call, so it is
  slow compared to engines like Stockfish or Leela. Its strength depends strongly on how many
  simulations you give it.
- No endgame tablebases, no opening book in play, no tree reuse between moves, and only a simple
  clock heuristic in the UCI server.
- Only Stockfish `UCI_Elo` matches have been run, so absolute strength is not established
  (see the note under Results).
- The Stockfish-labelling pipeline is implemented, but the effect of training on its output has
  not been evaluated yet.

## Roadmap

- Several rounds of Stockfish-labelled fine-tuning, measured with head-to-head SPRT tests
- Batched leaf evaluation with a transposition cache to raise simulations per second
- Soft policy targets from Stockfish multi-PV, a larger network, move-history input planes
- Syzygy tablebase probing for endgames
- Running the engine as a Lichess bot

## Acknowledgements

[Lichess open database](https://database.lichess.org/) for the games, [Stockfish](https://stockfishchess.org/)
for labelling and evaluation, [python-chess](https://python-chess.readthedocs.io/) for the rules
and UCI handling, and [PyTorch](https://pytorch.org/). The approach is inspired by AlphaZero and
Leela Chess Zero.

<!-- Add a LICENSE file and state the license here. Credit the source/license of assets/pieces. -->
