# Lapis Engine

A PyTorch chess engine: a residual CNN (policy + value) guided by AlphaZero-style PUCT MCTS.

<p align="center">
  <img src="docs/Icon.png" alt="icon" width="100" />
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
uv sync

# Data + train
uv run python -m chessbot.preprocess --pgn data/raw/x.pgn.zst --use-eval
uv run python -m chessbot.train --data data/processed --epochs 15 --compile

# Play / analysis / web GUI
uv run python -m chessbot.play --ckpt checkpoints/best.pt --search batched --sims 800
uv run python -m chessbot.gui2 --ckpt checkpoints/best.pt
uv run python -m chessbot.gui_server --ckpt checkpoints/best.pt \
    --search batched --batch-size 16 --syzygy-path assets/syzygy
```

- **Optional tables:** `scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5` (~984 MB).
- **Android:** build from `mobile/android`; prebuilt APK on Releases.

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

[MIT](LICENSE) — © 2026 niniblade. Piece sprites credited to their authors.
