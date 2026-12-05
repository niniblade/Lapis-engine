# Project Context: PyTorch Neural Chess Engine

## Overview & Stack
- **Language/Framework:** Python, PyTorch
- **Core Loop:** AlphaZero-style Policy/Value ResNet + Monte-Carlo Tree Search (MCTS)
- **Existing Components:**
  - Board encoder (`18 × 8 × 8` planes, oriented from side-to-move's perspective: 6 own pieces, 6 opponent pieces, 4 castling rights, 1 en-passant square, 1 halfmove clock)
  - Model (~11M params): `3×3` conv stem (128 ch) -> 8 ResNet blocks -> Policy head (`1×1` conv 32 ch -> 2048 -> 4162 logits) + Value head (`1×1` conv 8 ch -> 512 -> 128 -> 1 `tanh` in `[-1, 1]`)
  - Simple & Batched MCTS (verified with 67 checks; `batch_size=1` matches simple MCTS identically; runs ~8,100 sims/sec)
  - Half-precision inference (fp16/bf16 `torch.autocast` around the batched leaf evaluation, on by
    default on CUDA, float32 elsewhere; `--fp16/--no-fp16`, `--dtype` in the benchmark)
  - Tree reuse: the subtree under the played move becomes the next root, on by default in the UCI
    server, `play.py` and the analysis board `gui2.py` (strictly history-checked: same root
    position and same move prefix only)
  - UCI server, SPRT/Elo evaluation harness (19 tests), Stockfish data-labeling pipeline, Analysis GUI

## Invariants & Hard Rules (DO NOT BREAK)
1. **Perspective Flipping:** The board is ALWAYS encoded from the active player's point of view. Any changes to input planes or move indexing must preserve canonical side-to-move symmetry.
2. **Search Equivalence:** Any MCTS optimization (tree reuse, fp16, etc.) must preserve deterministic equivalence when `batch_size=1` and pass all existing MCTS tests.
3. **Verification:** Before finishing any task, run the existing test suite (`test_search.py`, `test_eval.py`, `sanity_check.py`) and write new unit tests covering the added feature.
4. **Tree Reuse Correctness:** Reuse is path-based, never position-based. Never reuse statistics under a different move history (transpositions, new games, different move orders): repetition and 50-move scoring depend on the history.

## Verified Components & Test Suites
- `sanity_check.py`: Verifies `18 × 8 × 8` side-to-move board encoding.
- `test_search.py` (67 checks): Covers simple/batched MCTS equivalence (`batch_size=1`), UCI loop (`position`/`go`/`ucinewgame`), **MCTS Tree Reuse** (same-object promotion, exact `n`/`w` retention, same-FEN-different-history rejection, zero-visit reply re-rooting, `--no-reuse` flag, GUI analyzer reuse), and **mixed-precision inference** (auto device selection, fp16 vs fp32 agreement, no NaN/Inf, `batch_size=1` equivalence under fp16).
- `test_eval.py` (19 checks): Covers SPRT, Elo confidence intervals, opening book evaluation harness, and `--fp16` flag plumbing.
- **Note on Reuse Semantics:** Tree reuse is active in UCI play, `play.py` and the analysis board `gui2.py` (the panel shows new sims plus total visits); `--sims` / `go nodes N` adds *new* simulations on top of retained root visits.

## Remaining Backlog
1. **Dynamic Time Management:** Allocate search time/nodes dynamically from UCI `wtime`/`btime`/`winc`/`binc` and game phase instead of fixed time/nodes.
2. **Endgame Tablebases:** Syzygy tablebase probing ($\le 5$ pieces) at MCTS root/leaf nodes.
3. **Move History Planes:** Expand input from 18 planes to include $N$ past positions for repetition awareness *(breaks checkpoint compatibility)*.
4. **DAgger / Self-Play Pipeline:** Generate self-play positions, label with Stockfish policy + centipawn value, and fine-tune.
