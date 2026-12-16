# Lapis Engine: a chess engine with a CNN and Monte-Carlo Tree Search

<p align="center">
  <img src="docs/Icon.png" alt="Lapis icon" width="100" />
</p>

A chess engine built from scratch in PyTorch. A residual CNN trained on millions of Lichess
positions predicts **which move to play** (policy) and **who is winning** (value); an
AlphaZero-style PUCT MCTS uses both to look ahead. Includes a UCI engine, an evaluation harness,
Stockfish DAgger training, 3-4-5 piece Syzygy tablebases, analysis GUIs, **Lapis Studio**
(local web GUI), and a native **Android app** (C++20 MCTS + ExecuTorch XNNPACK).

<p align="center">
  <img src="docs/gui.png" alt="Analysis board" height="360" />
  <img src="docs/android.png?v=2" alt="Lapis Android app" height="360" />
</p>
<p align="center">
  <img src="docs/gui2.png" alt="Lapis Studio web GUI" width="720" />
</p>

## Pipeline

```mermaid
flowchart LR
    A[Lichess PGN] --> B[Preprocess tensors]
    B --> C[Train ResNet]
    C --> D[MCTS / PUCT]
    D --> E[UCI server]
    D --> F[GUIs]
    D --> G[Lapis Studio]
    C --> H[Android app<br/>C++20 + ExecuTorch]
    D -->|self-play| I[Stockfish labels]
    I --> B
```

## How It Works

- **Encoding:** `18×8×8` input from the side-to-move's view; 4,162 move classes.
- **Network:** 8 ResNet blocks, 128 channels, ~11M params. Policy + value (`tanh`, `[-1, 1]`).
- **Search:** batched PUCT MCTS (fp16 on CUDA, ~8,000 sims/s). Tree reuse follows exact move history only.
- **Tablebases:** optional 3-4-5 piece Syzygy WDL/DTZ, 50-move aware. Root hits cost 0 simulations.
- **DAgger:** 3 rounds, 170,660 Stockfish-labelled positions; +152.7 Elo over baseline.

## Results

Relative to Stockfish `UCI_Elo`, equal or set time per move:

| Setup | Score |
|---|---|
| Batched MCTS 400 sims vs 1900 | **58%** |
| DAgger round 03 vs 2200 | **65.5%** (`2311 ± 62`) |
| + 5-piece Syzygy vs 2400 | **59%** (`2463 ± 54`) |

> `UCI_Elo` is calibrated for long time controls; these are relative numbers.

## Quick Start

```bash
git clone https://github.com/niniblade/Lapis-engine.git
cd Lapis-engine
uv sync

# 1. Data + train (required first: checkpoints/ is git-ignored)
uv run python -m chessbot.preprocess --pgn data/raw/x.pgn.zst --use-eval
uv run python -m chessbot.train --data data/processed --epochs 15 --compile

# 2. Play / analysis / web GUI
uv run python -m chessbot.play --ckpt checkpoints/dagger_round_03_from_base.pt --search batched --sims 800
uv run python -m chessbot.gui2 --ckpt checkpoints/dagger_round_03_from_base.pt
uv run python -m chessbot.gui_server --ckpt checkpoints/dagger_round_03_from_base.pt \
    --search batched --batch-size 16 --syzygy-path assets/syzygy

# 3. UCI engine (use in CuteChess, Arena, or any UCI GUI)
uv run python -m chessbot.uci_server --ckpt checkpoints/dagger_round_03_from_base.pt \
    --search batched --sims 800
```

- **Checkpoints:** no pretrained weights are shipped in the repo and [Releases](https://github.com/niniblade/Lapis-engine/releases) hosts the Android APKs only. Run the data + train step to create `checkpoints/best.pt`, or use any usable local checkpoint. The play/GUI/UCI commands use `checkpoints/dagger_round_03_from_base.pt` (the strongest, DAgger round 03); after training from scratch, substitute `checkpoints/best.pt`.
- **Optional tables:** `scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5` (~984 MB).
- **Android:** build from `mobile/android`; prebuilt APK on [Releases](https://github.com/niniblade/Lapis-engine/releases).

## Layout

- `chessbot/` — encoder, model, training, MCTS, UCI, eval, GUIs, DAgger.
- `mobile/` — C++20 MCTS core + Android app.
- `scripts/` — Syzygy download, mobile export.
- `tests/`, `sanity_check.py`, `test_eval.py`, `test_search.py`, `test_dagger.py` — test suites.

## Tests

```bash
uv run python sanity_check.py
uv run python test_eval.py
uv run python test_search.py
uv run python test_dagger.py
uv run pytest
```

## Limitations & Roadmap

- 3-4-5 piece tables only; no 6+ piece support or opening book.
- Next: more DAgger rounds, larger network, move-history planes, 6+ piece tables.

## License

[MIT](LICENSE) — © 2026 niniblade. Piece sprites in [assets/pieces/](assets/pieces/) are credited to their respective authors.
