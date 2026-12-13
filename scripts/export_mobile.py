#!/usr/bin/env python3
"""Phase 1 of the Lapis Mobile plan: export the chess policy/value net to a
ExecuTorch XNNPACK ``.pte`` and build the 100-position golden parity fixture.

This is the single entry point for milestone M1 + M2.  It:

  1. loads ``checkpoints/dagger_round_03_from_base.pt`` via ``build_model()``
     (the checkpoint is a dict with one key, ``"model"``),
  2. ``torch.export``s it with a dynamic batch (1..16) and lowers it through
     ``XnnpackPartitioner`` into a FP32 ``.pte`` (no fp16 path in ET 1.5.1),
  3. verifies the ``.pte`` against PyTorch fp32 with the ExecuTorch Python
     runtime at batches 1/2/3/8/16,
  4. deterministically builds the 100-position parity fixture (18-plane bytes,
     exact float inputs, raw logits, value, legal-move indices + metadata),
     including mirror-twin and Syzygy rows,
  5. writes ``mobile/fixtures/manifest.json`` with all hashes/versions and the
     delegation/op histogram.

All assertions are fatal (non-zero exit) so this doubles as the Phase 1 gate.

Usage (from the repo root, with the project venv active)::

    python scripts/export_mobile.py
    python scripts/export_mobile.py --backend portable --skip-verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessbot.encoding import (  # noqa: E402
    NUM_MOVES,
    PLANES,
    encode_board,
    encode_input,
    index_to_move,
    legal_mask,
    move_to_index,
)
from chessbot.model import build_model  # noqa: E402

MAGIC = b"LAPISPA1"
HEADER = struct.Struct("<8sI")   # magic, n
SECTION = struct.Struct("<II")   # absolute offset, byte length (x5)
N_SECTIONS = 5
HEADER_BYTES = HEADER.size + SECTION.size * N_SECTIONS  # 52

DEFAULT_CKPT = "checkpoints/dagger_round_03_from_base.pt"
DEFAULT_PTE = "mobile/fixtures/lapis_fp32.pte"
DEFAULT_FIXTURE = "mobile/fixtures/parity_100.bin"
DEFAULT_MANIFEST = "mobile/fixtures/manifest.json"
DEFAULT_BOOK = "assets/book.pgn"
DEFAULT_SYZYGY = "assets/syzygy"

# The gate thresholds from PLAN.md section 3.1 / 3.3.
GATE_LOGITS = 1e-4      # batch-1 ET vs torch fp32
GATE_VALUE = 1e-4
GATE_BATCH_DELTA = 2e-4  # batch B vs batch 1 (PyTorch itself differs by 4.58e-5)

# Measured toolchain constraint: ET 1.5.1's XNNPACK delegate caps a dynamic
# batch dimension at 15.  Declaring Dim(max=16/17/20) all serialize to a
# bounded input tensor of [15, 18, 8, 8], and batch 16 fails set_inputs with
# 0x10 ("Attempted to resize a bounded tensor ... to 18432 elements").
# The portable backend honours Dim(max=16) exactly.  Cap XNNPACK explicitly
# and record it in the manifest rather than shipping a .pte that crashes on
# the default batch size of 16.
XNNPACK_DYNAMIC_BATCH_CAP = 15

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def rel(path: Path) -> str:
    """Repo-relative display path, or the absolute path when outside the repo."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(ckpt: Path):
    model = build_model().eval()
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if set(state) != {"model"}:
        raise RuntimeError(f"unexpected checkpoint keys: {sorted(state)}")
    model.load_state_dict(state["model"])
    return model


# ---------------------------------------------------------------------------
# 1. Export
# ---------------------------------------------------------------------------
def export_pte(model, out: Path, batch_min: int, batch_max: int, backend: str):
    """Export with a dynamic batch and lower through XNNPACK (or portable).

    Returns ``(graph_summary, effective_batch_max)``.
    """
    from torch.export import Dim
    from executorch.exir import to_edge_transform_and_lower

    effective_max = batch_max
    if backend == "xnnpack" and effective_max > XNNPACK_DYNAMIC_BATCH_CAP:
        print(f"warning: ET 1.5.1 XNNPACK caps dynamic batch at "
              f"{XNNPACK_DYNAMIC_BATCH_CAP}; reducing requested max "
              f"{batch_max} -> {XNNPACK_DYNAMIC_BATCH_CAP}", file=sys.stderr)
        effective_max = XNNPACK_DYNAMIC_BATCH_CAP
    if effective_max < batch_min:
        raise ValueError(f"batch_max {effective_max} < batch_min {batch_min}")

    example = torch.zeros(8, PLANES, 8, 8)          # batch 8 sizes the memory plan
    batch = Dim("batch", min=batch_min, max=effective_max)
    ep = torch.export.export(model, (example,), dynamic_shapes=({0: batch},))

    op_hist = Counter(
        str(node.target)
        for node in ep.graph_module.graph.nodes
        if node.op == "call_function"
    )

    if backend == "xnnpack":
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )
        partitioners = [XnnpackPartitioner()]
    else:
        partitioners = []

    edge = to_edge_transform_and_lower(ep, partitioner=partitioners)
    delegated = Counter()
    for node in edge.exported_program().graph_module.graph.nodes:
        target = str(node.target)
        if "delegate" in target or "executorch_call_delegate" in target:
            delegated[target.split(".")[0]] += 1
    lowered_ops = Counter(
        str(node.target)
        for node in edge.exported_program().graph_module.graph.nodes
        if node.op == "call_function"
    )

    program = edge.to_executorch()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        program.write_to_file(fh)

    graph = {
        "fp32_op_histogram": dict(sorted(op_hist.items())),
        "lowered_op_histogram": dict(sorted(lowered_ops.items())),
        "delegation": dict(sorted(delegated.items())),
        "fp32_call_nodes": sum(op_hist.values()),
        "delegated_nodes": sum(delegated.values()),
        "requested_batch_max": batch_max,
        "effective_batch_max": effective_max,
        "dynamic_batch_cap": XNNPACK_DYNAMIC_BATCH_CAP if backend == "xnnpack" else None,
    }
    return graph, effective_max


# ---------------------------------------------------------------------------
# 2. Runtime verification
# ---------------------------------------------------------------------------
def make_runtime_caller(pte_path: Path, backend: str):
    """Return ``(callable(x)->[logits, value], version_string)``."""
    import executorch
    from executorch.runtime import Runtime
    from importlib.metadata import version as _pkg_version

    if backend == "xnnpack":
        # The wheel registers the XNNPACK delegate on Runtime.get(); importing
        # the backend package is harmless and helps older builds find it.
        try:
            import executorch.backends.xnnpack  # noqa: F401
        except Exception:
            pass

    runtime = Runtime.get()
    if hasattr(runtime, "load_program"):
        program = runtime.load_program(str(pte_path))
        method = program.load_method("forward")
        call = lambda xs: method.execute(xs)  # noqa: E731
    else:                                     # older Python API
        module = runtime.load(str(pte_path))
        call = lambda xs: module.execute("forward", xs)  # noqa: E731

    try:
        version = _pkg_version("executorch")
    except Exception:                             # noqa: BLE001
        version = getattr(executorch, "__version__", "unknown")
    return call, version


def verify_pte(pte_path: Path, inputs: np.ndarray, expected_logits: np.ndarray,
               expected_values: np.ndarray, backend: str,
               effective_max: int = 16) -> dict:
    """Compare ET runtime against torch fp32 on real encoded positions."""
    call, et_version = make_runtime_caller(pte_path, backend)
    report: dict[str, Any] = {
        "executorch_version": et_version,
        "batches": [],
        "argmax_agreement": 0,
        "positions": 0,
    }
    batch_results: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Batch 1 is the numerics gate; the rest also exercise dynamic shapes,
    # capped at the backend's real upper bound.
    batches = [b for b in (1, 2, 3, 8, 15, 16) if b <= effective_max]
    for b in batches:
        if b > len(inputs):
            continue
        x = torch.from_numpy(np.ascontiguousarray(inputs[:b]))
        with torch.inference_mode():
            outs = call([x])
        if not isinstance(outs, (list, tuple)) or len(outs) < 2:
            raise RuntimeError(f"unexpected .pte outputs at batch {b}: {type(outs)}")
        # The runtime reuses its output buffers across execute() calls: copy
        # before the next batch overwrites them.
        et_logits = np.array(outs[0].numpy() if hasattr(outs[0], "numpy") else outs[0],
                             copy=True)
        et_value = np.array(outs[1].numpy() if hasattr(outs[1], "numpy") else outs[1],
                            copy=True)
        et_logits = et_logits.reshape(b, NUM_MOVES).astype(np.float64)
        et_value = et_value.reshape(b).astype(np.float64)

        torch_logits = expected_logits[:b].astype(np.float64)
        torch_value = expected_values[:b].astype(np.float64)

        d_logits = float(np.max(np.abs(et_logits - torch_logits)))
        d_value = float(np.max(np.abs(et_value - torch_value)))
        batch_results[b] = (et_logits, et_value)
        entry = {
            "batch": b,
            "max_abs_logits_diff": d_logits,
            "max_abs_value_diff": d_value,
        }
        report["batches"].append(entry)

        if b == 1:
            assert d_logits < GATE_LOGITS, (
                f"batch-1 logits diff {d_logits:.3e} >= {GATE_LOGITS}")
            assert d_value < GATE_VALUE, (
                f"batch-1 value diff {d_value:.3e} >= {GATE_VALUE}")

    # Cross-batch deltas: how much does the same row move when the batch changes?
    cross = []
    ref_logits = batch_results[1][0]
    ref_value = batch_results[1][1]
    for b, (lg, vl) in sorted(batch_results.items()):
        if b == 1:
            continue
        # Compare only the row present in *both* runs (batch 1 is the reference).
        k = min(b, len(ref_logits))
        dl = float(np.max(np.abs(lg[:k] - ref_logits[:k])))
        dv = float(np.max(np.abs(vl[:k] - ref_value[:k])))
        cross.append({"batch": b, "max_abs_logits_delta": dl, "max_abs_value_delta": dv})
        assert dl < GATE_BATCH_DELTA, (
            f"batch {b} vs 1 logits delta {dl:.3e} >= {GATE_BATCH_DELTA}")
    report["batch_vs_batch"] = cross

    # Legal-move argmax agreement over ALL 100 golden rows.  The runtime caps
    # the batch at `effective_max`, so feed the positions in chunks.
    count = min(100, len(inputs))
    et_all = np.empty((count, NUM_MOVES), dtype=np.float64)
    et_all_values = np.empty(count, dtype=np.float64)
    chunk = max(1, effective_max)
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        x = torch.from_numpy(np.ascontiguousarray(inputs[start:stop]))
        with torch.inference_mode():
            outs = call([x])
        lg = np.array(outs[0].numpy() if hasattr(outs[0], "numpy") else outs[0],
                      copy=True).reshape(stop - start, NUM_MOVES).astype(np.float64)
        vl = np.array(outs[1].numpy() if hasattr(outs[1], "numpy") else outs[1],
                      copy=True).reshape(stop - start).astype(np.float64)
        et_all[start:stop] = lg
        et_all_values[start:stop] = vl

    agree = 0
    for i in range(count):
        legal = legal_mask(_BOARDS[i])
        if not legal.any():
            agree += 1                          # no legal move: trivially agreed
            continue
        t = np.where(legal, expected_logits[i], -np.inf).argmax()
        e = np.where(legal, et_all[i], -np.inf).argmax()
        agree += int(t == e)
    report["argmax_agreement"] = agree
    report["positions"] = count
    report["all_positions_max_abs_logits_diff"] = float(
        np.max(np.abs(et_all - expected_logits[:count])))
    report["all_positions_max_abs_value_diff"] = float(
        np.max(np.abs(et_all_values - expected_values[:count])))
    assert agree == count, f"legal argmax agreement {agree}/{count} < 100%"
    assert report["all_positions_max_abs_logits_diff"] < GATE_BATCH_DELTA, (
        f"logits diff across all rows "
        f"{report['all_positions_max_abs_logits_diff']:.3e} >= {GATE_BATCH_DELTA}")
    assert report["all_positions_max_abs_value_diff"] < GATE_BATCH_DELTA, (
        f"value diff across all rows "
        f"{report['all_positions_max_abs_value_diff']:.3e} >= {GATE_BATCH_DELTA}")
    return report


# ---------------------------------------------------------------------------
# 3. Position set + golden fixture
# ---------------------------------------------------------------------------
_BOARDS: list[chess.Board] = []


def _board(fen: str, *, clock: int | None = None, ep: int | None = None,
           history: list[str] | None = None) -> chess.Board:
    b = chess.Board(fen)
    if clock is not None:
        b.set_halfmove_clock(clock)
    if ep is not None:
        b.ep_square = ep
    for uci in (history or []):
        b.push_uci(uci)
    return b


def _middlegames(seed: int, count: int) -> list[tuple[str, chess.Board]]:
    """Deterministically replay ``book.pgn`` and sample middlegame positions."""
    rng = random.Random(seed)
    games: list[chess.pgn.Game] = []
    with open(ROOT / DEFAULT_BOOK, encoding="utf-8", errors="ignore") as fh:
        while len(games) < 400:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            games.append(game)
    out: list[tuple[str, chess.Board]] = []
    for i in range(count):
        game = games[rng.randrange(len(games))]
        plies = [m for m in game.mainline_moves()]
        if len(plies) < 16:
            continue
        target = min(len(plies), 14 + (i % 22))
        b = chess.Board()
        for move in plies[:target]:
            b.push(move)
            if b.is_game_over():
                break
        if b.is_game_over() or len(b.piece_map()) < 8:
            continue
        out.append((b.fen(), b))
    # Top up from startpos replays if the book sampling came up short.
    while len(out) < count:
        b = chess.Board()
        for _ in range(10 + len(out) % 20):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        out.append((b.fen(), b))
    return out


def _canonical() -> list[tuple[str, chess.Board]]:
    fens = [
        chess.STARTING_FEN,
        KIWIPETE,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
    ]
    return [(f, _board(f)) for f in fens]


def _castling() -> list[tuple[str, chess.Board]]:
    """All 16 KQkq subsets (minus bare KvK), plus rights-but-illegal cases."""
    out: list[tuple[str, chess.Board]] = []
    flags = ["K", "Q", "k", "q"]
    for mask in range(1, 16):
        chosen = "".join(flags[i] for i in range(4) if mask & (1 << i))
        b = chess.Board(None)
        b.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
        for flag, sq, color in (("K", chess.H1, chess.WHITE), ("Q", chess.A1, chess.WHITE),
                                ("k", chess.H8, chess.BLACK), ("q", chess.A8, chess.BLACK)):
            if flag in chosen:
                b.set_piece_at(sq, chess.Piece(chess.ROOK, color))
        b.turn = chess.WHITE
        b.set_castling_fen(chosen)
        out.append((b.fen(), b))
    if len(out) > 15:  # keep exactly 15 (drop the bare-kings-all-rights edge)
        out = out[:15]
    # Rights present but castling is illegal because the king is in check.
    f = "r3k2r/8/8/8/b7/8/8/R3K2R w KQkq - 0 1"
    out[-1] = (f, _board(f))
    return out


def _en_passant() -> list[tuple[str, chess.Board]]:
    specs = [
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", None, None),
        ("4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 1", None, None),
        ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", None, None),
        ("4k3/8/8/8/4Pp2/8/8/4K3 b - f3 0 1", None, None),
        ("4k3/8/8/8/r2pP2K/8/8/8 w - d6 0 1", None, None),  # pinned horizontally
        ("4k3/8/8/8/K2pP3/8/8/8 w - d6 0 1", None, None),   # king on rank 5
        ("4k3/8/8/3pP3/8/8/8/4K3 w - - 99 1", None, chess.D6),  # double push, no capturer
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", None, chess.A6),     # a-file ep, no capturer
        ("4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1", None, chess.E3),   # black double push
        ("4k3/8/8/4pP2/8/8/8/4K3 w - f6 0 1", None, None),
        ("4k3/8/8/8/2pP4/8/8/4K3 w - c6 0 1", None, None),
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 50 1", None, None),
    ]
    return [(f, _board(f, ep=ep, clock=clock)) for f, clock, ep in specs]


def _promotions() -> list[tuple[str, chess.Board]]:
    fens = [
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "2r1k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/7P/8/8/8/8/8/4K3 w - - 0 1",
        "4k2r/7P/8/8/8/8/8/4K3 w - - 0 1",
        "3r1k2/3P4/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
        "4k3/8/8/8/8/8/1r5p/4K3 b - - 0 1",
        "4k3/8/8/8/8/8/2r4p/4K3 b - - 0 1",
        "4k3/8/8/8/8/8/7p/4K3 b - - 0 1",
        "4k3/8/8/8/8/8/3p4/4K3 b - - 0 1",
        "3R1K2/8/8/8/8/8/p7/4k3 b - - 0 1",
        "4k3/PP6/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/pp6/4K3 b - - 0 1",
        "r3k2r/P6P/8/8/8/8/8/R3K2R w KQkq - 0 1",
    ]
    return [(f, _board(f)) for f in fens]


def _terminal() -> list[tuple[str, chess.Board]]:
    return [
        ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", None),  # mate
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", None),                                 # stalemate
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", None),                                   # KvK
        ("4k3/8/8/8/8/8/8/KB6 w - - 0 1", None),                                   # KBvK
        ("4k3/8/8/8/8/8/8/KN6 w - - 0 1", None),                                   # KNvK
        ("4k3/8/8/8/8/8/2B5/KB6 w - - 0 1", None),                                 # KBvKB same colour
        ("4k3/8/8/8/8/8/8/K6R w - - 100 1", None),                                 # 50-move
        ("4k3/8/8/8/8/8/8/K6R w - - 0 1", None),                                   # twofold via history
    ]


def _syzygy_candidates(tb=None) -> list[tuple[str, chess.Board]]:
    fens = [
        "4k3/8/8/8/8/8/8/K2Q4 w - - 0 1",
        "4k3/8/8/8/8/8/8/K2Q4 b - - 0 1",
        "4k3/8/8/8/8/8/8/K2Q4 w - - 90 1",
        "4k3/8/8/8/8/8/8/K2Q4 w - - 99 1",
        "4k3/8/8/8/8/8/8/K2R4 w - - 0 1",
        "4k3/8/8/8/8/8/8/KBB5 w - - 0 1",
        "4k3/8/8/8/8/8/8/KNN5 w - - 0 1",
        "4k3/8/8/8/8/8/4P3/K7 w - - 0 1",
        "4k3/8/8/8/8/8/8/KQ2Q3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KR2R3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KQ2B3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KR2B3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KP2P3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KN2P3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KR2P3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KB2N3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KB2B3 w - - 0 1",
        "4k3/8/8/8/8/8/8/KQ2N3 w - - 0 1",
    ]
    out: list[tuple[str, chess.Board]] = []
    for f in fens:
        b = _board(f)
        if len(b.piece_map()) > 5 or b.castling_rights != 0:
            continue
        if tb is not None and tb.enabled:
            try:
                tb._tb.probe_wdl(b)            # only keep positions actually covered
            except Exception:                  # noqa: BLE001 - missing material class
                continue
        out.append((f, b))
    assert len(out) >= 15, f"only {len(out)} covered Syzygy positions"
    return out[:15]


def build_positions(seed: int, tb=None) -> list[tuple[str, str, chess.Board, str | None]]:
    """Return ``(id, bucket, board, mirror_of_id)`` rows, exactly 100."""
    g: list[tuple[str, str, chess.Board, str | None]] = []

    def add(ident: str, bucket: str, board: chess.Board, mirror_of=None):
        g.append((ident, bucket, board, mirror_of))

    mg = _middlegames(seed, 15)
    for i, (fen, b) in enumerate(mg):
        add(f"middlegame/{i:02d}", "middlegame", b)
    # 10 mirror twins of middlegame rows (same tensor, same move indices).
    for i, (fen, b) in enumerate(mg[:10]):
        mb = b.mirror()
        add(f"mirror/middlegame/{i:02d}", "mirror", mb, f"middlegame/{i:02d}")

    for i, (fen, b) in enumerate(_canonical()):
        add(f"canonical/{i:02d}", "canonical", b)
    for i, (fen, b) in enumerate(_castling()):
        add(f"castling/{i:02d}", "castling", b)
    for i, (fen, b) in enumerate(_en_passant()):
        add(f"en_passant/{i:02d}", "en_passant", b)
    for i, (fen, b) in enumerate(_promotions()):
        add(f"promotion/{i:02d}", "promotion", b)

    # Twofold repetition: replay e4 e5 Nf3 Nc6 Nf3 (position after 5 plies seen twice).
    term = _terminal()
    for i, (fen, clock) in enumerate(term[:7]):
        add(f"terminal/{i:02d}", "terminal", _board(fen, clock=clock))
    rep = _board(chess.STARTING_FEN, history=["e2e4", "e7e5", "g1f3", "b8c6", "f3g1"])
    add("terminal/07", "terminal", rep)

    for i, (fen, b) in enumerate(_syzygy_candidates(tb)):
        add(f"syzygy/{i:02d}", "syzygy", b)

    assert len(g) == 100, f"expected 100 positions, got {len(g)}"
    return g


def make_fixture(model, seed: int, syzygy_path: str):
    """Build the 100 golden rows in memory (torch fp32, batch 1)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tb = None
    if syzygy_path:
        from chessbot.syzygy import SyzygyTablebase
        tb = SyzygyTablebase(syzygy_path)
        if not tb.enabled:
            print(f"warning: syzygy disabled ({tb.reason}); tb metadata omitted", file=sys.stderr)

    positions = build_positions(seed, tb)
    by_id = {ident: i for i, (ident, _, _, _) in enumerate(positions)}

    rows: list[dict[str, Any]] = []
    global _BOARDS
    _BOARDS = []
    with torch.inference_mode():
        for i, (ident, bucket, board, mirror_of) in enumerate(positions):
            x_u8 = encode_board(board)                     # (18,8,8) uint8
            x_f32 = encode_input(board)                     # exact float32 input
            inp = torch.from_numpy(np.ascontiguousarray(x_f32)).unsqueeze(0)
            logits, value = model(inp)
            lg = logits[0].numpy().astype(np.float32).copy()
            vl = float(value[0].item())

            legal = list(board.legal_moves)
            indices = sorted(move_to_index(m, board.turn) for m in legal)
            ucis = [m.uci() for m in legal]
            idx_to_uci = {move_to_index(m, board.turn): m.uci() for m in legal}
            legal_arr = legal_mask(board)
            assert int(legal_arr.sum()) == len(indices), ident
            assert len(set(indices)) == len(indices), f"duplicate index in {ident}"
            for m in legal:
                idx = move_to_index(m, board.turn)
                assert index_to_move(idx, board) == m, (ident, m)

            # Perspective flip: the tensor MUST be identical for the mirror.
            assert np.array_equal(x_u8, encode_board(board.mirror())), (
                f"mirror plane mismatch: {ident}")

            meta: dict[str, Any] = {
                "id": ident,
                "bucket": bucket,
                "fen": board.fen(),
                "turn": bool(board.turn),
                "halfmove": int(board.halfmove_clock),
                "ep": None if board.ep_square is None else int(board.ep_square),
                "legal": ucis,
                "indices": indices,
                "top1": (idx_to_uci[int(np.where(legal_arr, lg, -np.inf).argmax())]
                         if ucis else "0000"),
                "top1_index": (int(np.where(legal_arr, lg, -np.inf).argmax())
                               if ucis else -1),
            }
            if mirror_of is not None:
                meta["mirror_of"] = mirror_of
            if bucket == "syzygy" and tb is not None and tb.enabled:
                raw_wdl = tb._tb.probe_wdl(board)
                try:
                    raw_dtz = tb._tb.probe_dtz(board)
                except KeyError:
                    raw_dtz = None
                root = tb.probe_root(board)
                meta["tb"] = {
                    "wdl": int(raw_wdl),
                    "dtz": None if raw_dtz is None else int(raw_dtz),
                    "root_move": None if root is None else root[0].uci(),
                    "root_value": None if root is None else float(root[1]),
                }

            row = {"x_u8": x_u8, "x_f32": x_f32, "logits": lg, "value": vl, "meta": meta}
            rows.append(row)
            _BOARDS.append(board)

    # Verify mirror twins bit-for-bit.
    mirrors = 0
    for row in rows:
        src = row["meta"].get("mirror_of")
        if src is None:
            continue
        other = rows[by_id[src]]
        assert np.array_equal(row["x_u8"], other["x_u8"]), row["meta"]["id"]
        assert np.array_equal(
            row["x_f32"].view(np.uint32), other["x_f32"].view(np.uint32)
        ), row["meta"]["id"]
        assert row["meta"]["indices"] == other["meta"]["indices"], row["meta"]["id"]
        assert abs(row["value"] - other["value"]) < 1e-6
        assert np.max(np.abs(row["logits"] - other["logits"])) < 1e-6
        mirrors += 1

    if tb is not None:
        tb.close()
    print(f"built {len(rows)} rows ({mirrors} verified mirror twins)")
    return rows


def write_fixture(path: Path, rows: list[dict[str, Any]]) -> dict:
    """Write the LAPISPA1 binary described in PLAN.md section 3.3."""
    n = len(rows)
    x_u8 = np.concatenate([r["x_u8"].reshape(-1) for r in rows])
    x_f32 = np.concatenate([r["x_f32"].reshape(-1) for r in rows])
    logits = np.concatenate([r["logits"] for r in rows])
    values = np.array([r["value"] for r in rows], dtype=np.float32)
    meta = json.dumps([r["meta"] for r in rows], separators=(",", ":"),
                      ensure_ascii=True).encode("utf-8")

    blobs = [x_u8.tobytes(), x_f32.tobytes(), logits.tobytes(),
             values.tobytes(), meta]
    assert len(x_u8) == n * PLANES * 8 * 8
    assert len(x_f32) == n * PLANES * 8 * 8
    assert len(logits) == n * NUM_MOVES
    assert len(values) == n

    sections: list[tuple[int, int]] = []
    off = HEADER_BYTES
    for blob in blobs:
        sections.append((off, len(blob)))
        off += len(blob)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(HEADER.pack(MAGIC, n))
        for sec_off, sec_len in sections:
            fh.write(SECTION.pack(sec_off, sec_len))
        for blob in blobs:
            fh.write(blob)

    assert path.stat().st_size == off
    # Read back and sanity-check the magic/counts/offsets.
    raw = path.read_bytes()
    magic, rn = HEADER.unpack_from(raw, 0)
    assert magic == MAGIC and rn == n
    for idx, (sec_off, sec_len) in enumerate(sections):
        ro, rl = SECTION.unpack_from(raw, HEADER.size + idx * SECTION.size)
        assert (ro, rl) == (sec_off, sec_len)
    decoded = json.loads(raw[sections[4][0]:sections[4][0] + sections[4][1]])
    assert len(decoded) == n

    return {
        "path": rel(path),
        "n": n,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "magic": MAGIC.decode("ascii"),
        "layout": ["x_u8", "x_f32", "logits", "values", "metadata_json"],
        "bucket_counts": dict(sorted(Counter(r["meta"]["bucket"] for r in rows).items())),
        "mirror_twins": sum(1 for r in rows if "mirror_of" in r["meta"]),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out", default=DEFAULT_PTE, help="output .pte path")
    p.add_argument("--fixture-out", default=DEFAULT_FIXTURE)
    p.add_argument("--report", default=DEFAULT_MANIFEST)
    p.add_argument("--book", default=DEFAULT_BOOK)
    p.add_argument("--syzygy-path", default=DEFAULT_SYZYGY)
    p.add_argument("--batch-min", type=int, default=1)
    p.add_argument("--batch-max", type=int, default=16)
    p.add_argument("--backend", choices=("xnnpack", "portable"), default="xnnpack")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--skip-fixture", action="store_true")
    return p.parse_args()


def main() -> int:
    global DEFAULT_BOOK
    args = parse_args()
    DEFAULT_BOOK = args.book
    ckpt = ROOT / args.ckpt
    pte_path = ROOT / args.out
    fixture_path = ROOT / args.fixture_out
    report_path = ROOT / args.report

    if not ckpt.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt}")
    t0 = time.time()
    print(f"loading {ckpt} ...")
    model = load_model(ckpt)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} params")

    # Build the golden rows first: they are also the verification inputs.
    print("building 100-position golden fixture ...")
    rows = make_fixture(model, args.seed, args.syzygy_path)
    inputs = np.stack([r["x_f32"] for r in rows])
    exp_logits = np.stack([r["logits"] for r in rows])
    exp_values = np.array([r["value"] for r in rows])

    fixture_info = None
    if not args.skip_fixture:
        fixture_info = write_fixture(fixture_path, rows)
        print(f"fixture: {fixture_path} ({fixture_info['bytes']:,} bytes)")

    graph = None
    effective_max = args.batch_max
    if not args.skip_export:
        print(f"exporting to {pte_path} (backend={args.backend}, "
              f"batch {args.batch_min}..{args.batch_max}) ...")
        graph, effective_max = export_pte(
            model, pte_path, args.batch_min, args.batch_max, args.backend)
        print(f"  delegated nodes: {graph['delegated_nodes']}/{graph['fp32_call_nodes']}")
        print(f"  effective batch max: {effective_max}")
        print(f"  .pte: {pte_path.stat().st_size:,} bytes")

    verification = None
    if not args.skip_verify:
        if not pte_path.is_file():
            raise SystemExit("--skip-verify requires an existing .pte")
        if args.skip_export:
            from executorch.runtime import Runtime
            effective_max = Runtime.get().load_program(str(pte_path)).metadata(
                "forward").input_tensor_meta(0).sizes()[0]
        print(f"verifying {pte_path} with the ExecuTorch runtime "
              f"(batches up to {effective_max}) ...")
        verification = verify_pte(pte_path, inputs, exp_logits, exp_values,
                                  args.backend, effective_max)
        for entry in verification["batches"]:
            print(f"  batch {entry['batch']:2d}: logits Δ={entry['max_abs_logits_diff']:.3e} "
                  f"value Δ={entry['max_abs_value_diff']:.3e}")
        print(f"  legal argmax: {verification['argmax_agreement']}/"
              f"{verification['positions']}")

    pte_info = None
    if pte_path.is_file():
        pte_info = {
            "path": rel(pte_path),
            "sha256": sha256_file(pte_path),
            "bytes": pte_path.stat().st_size,
            "backend": args.backend,
            "batch_min": args.batch_min,
            "batch_max": effective_max,
            "requested_batch_max": args.batch_max,
        }
    manifest: dict[str, Any] = {
        "schema": "lapis-mobile-fixtures-v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": rel(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "model_params": n_params,
        "torch_version": torch.__version__,
        "executorch_version": (verification or {}).get("executorch_version"),
        "pte": pte_info,
        "graph": graph,
        "fixture": fixture_info,
        "verification": verification,
        "thresholds": {
            "logits_batch1": GATE_LOGITS,
            "value_batch1": GATE_VALUE,
            "batch_vs_batch": GATE_BATCH_DELTA,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"manifest: {report_path}")
    print(f"OK - Phase 1 gates passed in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
