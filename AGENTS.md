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
  - Syzygy endgame tablebases (`syzygy.py`): optional 3-4-5 piece WDL/DTZ probing at the MCTS
    root (exact move, no simulations) and at leaves (exact value, no network call), 50-move aware;
    UCI `SyzygyPath` option + `tbhits`, `--syzygy-path` in eval/DAgger, downloader in
    `scripts/download_syzygy.py`
  - DAgger pipeline (`dagger.py`, `dagger_collect.py`, `dagger_label.py`): immutable self-play
    harvests, parallel Stockfish labels, weighted fine-tuning on the union of all rounds
  - UCI server, SPRT/Elo evaluation harness (21 tests, incl. `--mode clock --tc BASE+INC`), Stockfish data-labeling pipeline, Analysis GUI

## Invariants & Hard Rules (DO NOT BREAK)
1. **Perspective Flipping:** The board is ALWAYS encoded from the active player's point of view. Any changes to input planes or move indexing must preserve canonical side-to-move symmetry.
2. **Search Equivalence:** Any MCTS optimization (tree reuse, fp16, etc.) must preserve deterministic equivalence when `batch_size=1` and pass all existing MCTS tests.
3. **Verification:** Before finishing any task, run the existing test suite (`test_search.py`, `test_eval.py`, `test_dagger.py`, `sanity_check.py`, `uv run pytest`) and write new unit tests covering the added feature.
4. **Tree Reuse Correctness:** Reuse is path-based, never position-based. Never reuse statistics under a different move history (transpositions, new games, different move orders): repetition and 50-move scoring depend on the history.
5. **Time Limits:** Explicit `go movetime` and `go nodes` must stay exact (no early stop, same simulation count). Clock budgets must never exceed the hard limit and must always leave the latency/overhead reserve; low time must degrade to panic mode, not to a flag.
6. **Tablebase Correctness:** Syzygy probes must be exact and 50-move aware. `wdl = ±1` (cursed win / blessed loss) and any line that cannot zero the counter before move 100 (`halfmove_clock + |dtz| > 100`) score as a draw (`0.0`). A root hit returns the tablebase move/value with **zero simulations and zero network calls**; `syzygy=None` (or a disabled tablebase) must stay bit-identical to the pre-Syzygy search.

## Remaining Backlog
1. **Move History Planes:** Expand input from 18 planes to include $N$ past positions for repetition awareness *(breaks checkpoint compatibility)*.
2. **Larger Network:** More filters/blocks and a bigger training set; re-run the encoding and calibration checks.
3. **6+ Piece Tablebases:** The current downloader and wrapper cover 3-4-5 pieces only.

## Verified Features & Pipeline Contracts
- **Search & UCI:** Batched MCTS (`auto` fp16/bf16/fp32), MCTS Tree Reuse, Dynamic Time Management and Syzygy tablebases are complete and verified (`test_search.py`, `test_eval.py`, `test_dagger.py`, `sanity_check.py`, `tests/test_syzygy.py`).
- **Syzygy Contract:**
  - `SyzygyTablebase(paths=None)` accepts a directory, a `os.pathsep` list or a list; defaults to `SYZYGY_PATH`, then `assets/syzygy`; a bad/missing path disables it (`enabled=False`, probes return `None`).
  - `probe_root` only fires without castling rights, with `popcount(occupied) <= max_pieces` and `halfmove_clock < 100`. Winning roots minimise DTZ, losing roots maximise resistance, draws prefer true draws over cursed wins, and captures/pawn moves break ties.
  - `probe_wdl_value` is O(1); leaves use it before the network/transposition cache. `tb_hits`/`tb_root_hits` are in `MCTS.stats`; UCI appends `tbhits <n>` and reports a root hit as `depth 1 ... nodes 0 tbhits 1`.
  - Download: `uv run python scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5` (145 material classes, ~984 MB; `assets/syzygy/` is git-ignored).
- **Existing Data & Training:** `train.py` trains the ~11M ResNet (`18 × 8 × 8` side-to-move input -> 4,162 policy logits + `tanh` value in `[-1, 1]`). An existing Stockfish-labeling script converts positions into training shards.
- **DAgger (complete):** `dagger.py` runs collect -> label -> weighted fine-tune; `dagger_collect.py` deduplicates by canonical board bytes and `dagger_label.py` labels with `tanh(cp/400)` (mates ±1). Round shards are immutable and each round trains on the union of baseline + all prior rounds. Current data: 18,650 + 48,545 + 103,465 = **170,660** Stockfish-labelled positions; `checkpoints/dagger_round_03_from_base.pt` is the cumulative round-03 checkpoint.
- **DAgger Design Rules:**
  1. **Dataset Aggregation (Never Overwrite):** Each DAgger round $i$ writes its own shard file (e.g., `data/dagger_round_01.npz` or existing dataset format) and trains on the **union** of baseline Lichess data + all prior DAgger rounds (`D_0 ∪ D_1 ∪ ... ∪ D_i`) to prevent catastrophic forgetting.
  2. **Dense Stockfish Value Targets:** Map Stockfish centipawn (`cp`) and mate scores cleanly into `[-1, 1]` from the **side-to-move's perspective** (e.g., `tanh(cp / 400.0)` or WDL win-rate conversion, with forced mates mapped to `±1.0`), matching the value head's `tanh` output range.
  3. **Canonical Symmetry:** Every harvested position must pass through the exact same side-to-move board encoder and move-index mapping verified by `sanity_check.py`.
