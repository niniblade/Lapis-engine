# Project Context: PyTorch Neural Chess Engine

## Overview & Stack
- **Language/Framework:** Python, PyTorch
- **Core Loop:** AlphaZero-style Policy/Value ResNet + Monte-Carlo Tree Search (MCTS)
- **Existing Components:**
  - Board encoder (`18 × 8 × 8` planes, oriented from side-to-move's perspective: 6 own pieces, 6 opponent pieces, 4 castling rights, 1 en-passant square, 1 halfmove clock)
  - Model (~11M params): `3×3` conv stem (128 ch) -> 8 ResNet blocks -> Policy head (`1×1` conv 32 ch -> 2048 -> 4162 logits) + Value head (`1×1` conv 8 ch -> 512 -> 128 -> 1 `tanh` in `[-1, 1]`)
  - Simple & Batched MCTS (verified with 92 checks; `batch_size=1` matches simple MCTS identically; runs ~8,100 sims/sec)
  - Half-precision inference (fp16/bf16 `torch.autocast` around the batched leaf evaluation, on by
    default on CUDA, float32 elsewhere; `--fp16/--no-fp16`, `--dtype` in the benchmark)
  - Tree reuse: the subtree under the played move becomes the next root, on by default in the UCI
    server, `play.py` and the analysis board `gui2.py` (strictly history-checked: same root
    position and same move prefix only)
  - Dynamic time management (`time_manager.py`): `go wtime/btime/winc/binc/movestogo` -> soft limit
    (early stop when the best move is decided, also after reuse) + hard limit + panic mode;
    explicit `go movetime`/`go nodes` keep their exact old meaning
  - UCI server, SPRT/Elo evaluation harness (21 tests, incl. `--mode clock --tc BASE+INC`), Stockfish data-labeling pipeline, Analysis GUI

## Invariants & Hard Rules (DO NOT BREAK)
1. **Perspective Flipping:** The board is ALWAYS encoded from the active player's point of view. Any changes to input planes or move indexing must preserve canonical side-to-move symmetry.
2. **Search Equivalence:** Any MCTS optimization (tree reuse, fp16, etc.) must preserve deterministic equivalence when `batch_size=1` and pass all existing MCTS tests.
3. **Verification:** Before finishing any task, run the existing test suite (`test_search.py`, `test_eval.py`, `sanity_check.py`) and write new unit tests covering the added feature.
4. **Tree Reuse Correctness:** Reuse is path-based, never position-based. Never reuse statistics under a different move history (transpositions, new games, different move orders): repetition and 50-move scoring depend on the history.
5. **Time Limits:** Explicit `go movetime` and `go nodes` must stay exact (no early stop, same simulation count). Clock budgets must never exceed the hard limit and must always leave the latency/overhead reserve; low time must degrade to panic mode, not to a flag.

## Remaining Backlog
1. **Syzygy Endgame Tablebases:** Probe Syzygy WDL/DTZ tables ($\le 5$ pieces) via `chess.syzygy` at MCTS root and leaf nodes.
2. **Move History Planes:** Expand input from 18 planes to include $N$ past positions for repetition awareness *(breaks checkpoint compatibility)*.
3. **DAgger / Self-Play Pipeline:** Generate self-play failure positions, label with Stockfish policy + centipawn value, and fine-tune.

## Verified Features & Pipeline Contracts
- **Search & UCI:** Batched MCTS (`auto` fp16/bf16/fp32), MCTS Tree Reuse, and Dynamic Time Management are complete and verified (`test_search.py`, `test_eval.py`, `sanity_check.py`).
- **Existing Data & Training:** `train.py` trains the ~11M ResNet (`18 × 8 × 8` side-to-move input -> 4,162 policy logits + `tanh` value in `[-1, 1]`). An existing Stockfish-labeling script converts positions into training shards.
- **DAgger Design Rules:**
  1. **Dataset Aggregation (Never Overwrite):** Each DAgger round $i$ writes its own shard file (e.g., `data/dagger_round_01.npz` or existing dataset format) and trains on the **union** of baseline Lichess data + all prior DAgger rounds (`D_0 ∪ D_1 ∪ ... ∪ D_i`) to prevent catastrophic forgetting.
  2. **Dense Stockfish Value Targets:** Map Stockfish centipawn (`cp`) and mate scores cleanly into `[-1, 1]` from the **side-to-move's perspective** (e.g., `tanh(cp / 400.0)` or WDL win-rate conversion, with forced mates mapped to `±1.0`), matching the value head's `tanh` output range.
  3. **Canonical Symmetry:** Every harvested position must pass through the exact same side-to-move board encoder and move-index mapping verified by `sanity_check.py`.
