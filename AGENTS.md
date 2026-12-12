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
    `scripts/download_syzygy.py`. Tables are opened with `max_fds=512` (the `SyzygyTablebase`
    default), so the full 145 material classes / 290 `.rtbw` + `.rtbz` files stay resident with
    no mmap/munmap descriptor churn.
  - DAgger pipeline (`dagger.py`, `dagger_collect.py`, `dagger_label.py`): immutable self-play
    harvests, parallel Stockfish labels, weighted fine-tuning on the union of all rounds
  - UCI server, SPRT/Elo evaluation harness (21 tests, incl. `--mode clock --tc BASE+INC`), Stockfish data-labeling pipeline, Analysis GUI
  - Lapis Studio (`gui_server.py` + `static/`): local FastAPI/WebSocket web GUI, one persistent
    `uci_server.py` subprocess (network + tables loaded once), live `info` telemetry, Chessground
    board, eval bar, PV arrow, move list/PGN and Syzygy toggle; no Node build step

## Invariants & Hard Rules (DO NOT BREAK)
1. **Perspective Flipping:** The board is ALWAYS encoded from the active player's point of view. Any changes to input planes or move indexing must preserve canonical side-to-move symmetry.
2. **Search Equivalence:** Any MCTS optimization (tree reuse, fp16, etc.) must preserve deterministic equivalence when `batch_size=1` and pass all existing MCTS tests.
3. **Verification:** Before finishing any task, run the existing test suite (`test_search.py`, `test_eval.py`, `test_dagger.py`, `sanity_check.py`, `uv run pytest`) and write new unit tests covering the added feature.
4. **Tree Reuse Correctness:** Reuse is path-based, never position-based. Never reuse statistics under a different move history (transpositions, new games, different move orders): repetition and 50-move scoring depend on the history.
5. **Time Limits:** Explicit `go movetime` and `go nodes` must stay exact (no early stop, same simulation count). Clock budgets must never exceed the hard limit and must always leave the latency/overhead reserve; low time must degrade to panic mode, not to a flag.
6. **Tablebase Correctness:** Syzygy probes must be exact and 50-move aware. `wdl = ±1` (cursed win / blessed loss) and any line that cannot zero the counter before move 100 (`halfmove_clock + |dtz| > 100`) score as a draw (`0.0`). A root hit returns the tablebase move/value with **zero simulations and zero network calls**; `syzygy=None` (or a disabled tablebase) must stay bit-identical to the pre-Syzygy search.
7. **GUI/UCI Separation:** `gui_server.py` must drive the engine only through `uci_server.py` over UCI; it must never import `MCTS` or touch the model. The GUI owns exactly one persistent engine subprocess, serialises searches, and treats `python-chess` as the authoritative game state. `--progress` may only add throttled `info` output; it must never change the searched moves or the exact `go movetime` / `go nodes` semantics.
8. **Cleanup Never Masks Errors:** Engine shutdown in `eval.py` is best effort. `bot.quit()`/`opp.quit()` are wrapped in `contextlib.suppress(Exception)` and fall back to `transport.kill()` / `transport.close()` / `engine.close()`, so a crash or `Ctrl+C` never replaces the original exception with `EngineTerminatedError`.

## Remaining Backlog
1. **Move History Planes:** Expand input from 18 planes to include $N$ past positions for repetition awareness *(breaks checkpoint compatibility)*.
2. **Larger Network:** More filters/blocks and a bigger training set; re-run the encoding and calibration checks.
3. **6+ Piece Tablebases:** The current downloader and wrapper cover 3-4-5 pieces only.

## Verified Features & Pipeline Contracts
- **Search & UCI:** Batched MCTS (`auto` fp16/bf16/fp32), MCTS Tree Reuse, Dynamic Time Management and Syzygy tablebases are complete and verified (`test_search.py`, `test_eval.py`, `test_dagger.py`, `sanity_check.py`, `tests/test_syzygy.py`). `uci_server.py` runs one warmup forward pass at startup (so the first timed search is not crippled by lazy CUDA init) and `--progress` adds throttled `info` telemetry for the GUI without changing move choice or `go movetime`/`go nodes` semantics.
- **Syzygy Contract:**
  - `SyzygyTablebase(paths=None, *, max_fds=512)` accepts a directory, a `os.pathsep` list or a list; defaults to `SYZYGY_PATH`, then `assets/syzygy`; a bad/missing path disables it (`enabled=False`, probes return `None`).
  - `max_fds=512` is the default (not a tuning knob that callers must pass): all 290 `.rtbw`/`.rtbz` files of the 145 material classes remain open together, avoiding descriptor churn from repeated mmap/munmap of the same tables.
  - `probe_root` only fires without castling rights, with `popcount(occupied) <= max_pieces` and `halfmove_clock < 100`. Winning roots minimise DTZ, losing roots maximise resistance, draws prefer true draws over cursed wins, and captures/pawn moves break ties.
  - `probe_wdl_value` is O(1); leaves use it before the network/transposition cache. `tb_hits`/`tb_root_hits` are in `MCTS.stats`; UCI appends `tbhits <n>` and reports a root hit as `depth 1 ... nodes 0 tbhits 1`.
  - Download: `uv run python scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5` (145 material classes, ~984 MB; `assets/syzygy/` is git-ignored).
- **Lapis Studio (Web GUI) Contract:** `gui_server.py` launches one `python -m chessbot.uci_server` subprocess and talks UCI over its pipes. CLI defaults: `--ckpt checkpoints/dagger_round_03_from_base.pt`, `--search batched`, `--batch-size 16`, `--device auto`, `--host 127.0.0.1`, `--port 8000`, `--syzygy-path` resolved through `SYZYGY_PATH`/`assets/syzygy`. `/ws` accepts `new_game` (with `game_mode` = `hve`/`eve`/`analysis`, a `budget` object and an optional `fen`), `human_move`, `stop` (optionally `infinite: false`), `analyze` (finite or `infinite`), `resign`, `load_pgn`, `set_option`, `list_checkpoints` and `ping`; it streams parsed `info` chunks (depth/nodes/nps/cp/mate/tbhits/PV) and a final `bestmove {uci, san, fen, game_over, result, reason}`. `set_option` forwards `Checkpoint`, `SyzygyPath`, `SearchMode`, `BatchSize`, `Cpuct` and `TreeReuse` to the engine, so checkpoints hot-swap without a restart. `/health` returns `{"status":"ok"}`, `/favicon.ico` serves the lapis-block icon (`static/icon.png`, from `docs/Icon.png`), and `/favicon.svg` is an inline mark. Tablebase availability is gated on a real `.rtbw` directory, clocks reset per game, and a resignation during a search discards the engine's pending move. Infinite analysis and **Move now** rely on `--async-search`; explicit `go movetime` / `go nodes` keep their exact old meaning. The browser is Chessground + chess.js from a CDN (named ESM exports), served with local fallback CSS, so there is no Node build. `tests/test_gui_server.py` covers telemetry parsing, availability gating, game/clock state, budget normalisation, PGN replay, checkpoint discovery, outcome reasons, routes and `go` construction; `tests/test_uci_telemetry.py` covers the PV walker, startup warmup, `go infinite` budgets and runtime `setoption`; `tests/test_eval_cleanup.py` covers the hardened shutdown.
- **Benchmark milestone (5-piece Syzygy + `max_fds=512`):** the cumulative DAgger round-03 checkpoint (`checkpoints/dagger_round_03_from_base.pt`) scored **59.0%** against Stockfish `UCI_Elo 2400` over 100 games: **40 W / 38 D / 22 L**, relative performance Elo **2463 ± 54**. Setup: `--mode time --movetime 0.3`, batched MCTS (`--search batched --batch-size 16`), 5-piece Syzygy enabled (`--syzygy-path assets/syzygy`), `assets/book.pgn`. This run validated the descriptor fix: all 290 `.rtbw`/`.rtbz` files stayed resident with no descriptor-limit crashes and 0 segfaults.
- **Existing Data & Training:** `train.py` trains the ~11M ResNet (`18 × 8 × 8` side-to-move input -> 4,162 policy logits + `tanh` value in `[-1, 1]`). An existing Stockfish-labeling script converts positions into training shards.
- **DAgger (complete):** `dagger.py` runs collect -> label -> weighted fine-tune; `dagger_collect.py` deduplicates by canonical board bytes and `dagger_label.py` labels with `tanh(cp/400)` (mates ±1). Round shards are immutable and each round trains on the union of baseline + all prior rounds. Current data: 18,650 + 48,545 + 103,465 = **170,660** Stockfish-labelled positions; `checkpoints/dagger_round_03_from_base.pt` is the cumulative round-03 checkpoint.
- **DAgger Design Rules:**
  1. **Dataset Aggregation (Never Overwrite):** Each DAgger round $i$ writes its own shard file (e.g., `data/dagger_round_01.npz` or existing dataset format) and trains on the **union** of baseline Lichess data + all prior DAgger rounds (`D_0 ∪ D_1 ∪ ... ∪ D_i`) to prevent catastrophic forgetting.
  2. **Dense Stockfish Value Targets:** Map Stockfish centipawn (`cp`) and mate scores cleanly into `[-1, 1]` from the **side-to-move's perspective** (e.g., `tanh(cp / 400.0)` or WDL win-rate conversion, with forced mates mapped to `±1.0`), matching the value head's `tanh` output range.
  3. **Canonical Symmetry:** Every harvested position must pass through the exact same side-to-move board encoder and move-index mapping verified by `sanity_check.py`.
