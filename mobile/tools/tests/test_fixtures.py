"""Integrity checks for the Phase 1 golden parity fixture (plan M2).

Run from the repo root::

    .venv/bin/python -m pytest mobile/tools/tests/test_fixtures.py -q
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chessbot.encoding import (  # noqa: E402
    NUM_MOVES,
    PLANES,
    encode_board,
    encode_input,
    legal_mask,
)

FIXTURE = ROOT / "mobile/fixtures/parity_100.bin"
MANIFEST = ROOT / "mobile/fixtures/manifest.json"
MAGIC = b"LAPISPA1"
HEADER = struct.Struct("<8sI")
SECTION = struct.Struct("<II")
N = 100
NAMES = ["x_u8", "x_f32", "logits", "values", "metadata_json"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def fixture():
    assert FIXTURE.is_file(), "run scripts/export_mobile.py first"
    raw = FIXTURE.read_bytes()
    magic, n = HEADER.unpack_from(raw, 0)
    assert magic == MAGIC
    assert n == N
    secs = {}
    for i, name in enumerate(NAMES):
        off, size = SECTION.unpack_from(raw, HEADER.size + i * SECTION.size)
        assert 0 < off < len(raw)
        assert 0 < size <= len(raw) - off
        secs[name] = raw[off:off + size]
    meta = json.loads(secs["metadata_json"])
    assert len(meta) == N
    arrays = {
        "x_u8": np.frombuffer(secs["x_u8"], dtype=np.uint8).reshape(N, PLANES, 8, 8),
        "x_f32": np.frombuffer(secs["x_f32"], dtype=np.float32).reshape(N, PLANES, 8, 8),
        "logits": np.frombuffer(secs["logits"], dtype=np.float32).reshape(N, NUM_MOVES),
        "values": np.frombuffer(secs["values"], dtype=np.float32).reshape(N),
    }
    return arrays, meta, raw, secs


def test_manifest_hashes(fixture):
    assert MANIFEST.is_file(), "run scripts/export_mobile.py first"
    m = json.loads(MANIFEST.read_text())
    assert m["fixture"]["sha256"] == sha256(FIXTURE)
    assert m["fixture"]["bytes"] == FIXTURE.stat().st_size
    assert m["checkpoint_sha256"] == sha256(ROOT / m["checkpoint"])
    pte = m.get("pte")
    if pte and (ROOT / pte["path"]).is_file():
        assert pte["sha256"] == sha256(ROOT / pte["path"])
        assert pte["bytes"] == (ROOT / pte["path"]).stat().st_size


def test_layout_sizes(fixture):
    arrays, _, raw, secs = fixture
    assert arrays["x_u8"].shape == (N, PLANES, 8, 8)
    assert arrays["x_f32"].shape == (N, PLANES, 8, 8)
    assert arrays["logits"].shape == (N, NUM_MOVES)
    assert arrays["values"].shape == (N,)
    assert len(secs["x_u8"]) == N * PLANES * 8 * 8
    assert len(secs["x_f32"]) == N * PLANES * 8 * 8 * 4
    assert len(secs["logits"]) == N * NUM_MOVES * 4
    assert len(secs["values"]) == N * 4


def test_fen_roundtrip_and_enums(fixture):
    arrays, meta, _, _ = fixture
    for i, row in enumerate(meta):
        b = chess.Board(row["fen"])
        assert np.array_equal(arrays["x_u8"][i], encode_board(b)), row["id"]
        x = encode_input(b)
        assert np.array_equal(arrays["x_f32"][i].view(np.uint32),
                              x.view(np.uint32)), row["id"]
        indices = row["indices"]
        assert indices == sorted(indices) and len(indices) == len(set(indices))
        assert all(0 <= j < NUM_MOVES for j in indices)
        assert len(indices) == int(legal_mask(b).sum())
        if indices:
            assert row["top1_index"] in indices
            assert row["top1"] in row["legal"]
        else:                                   # checkmate / stalemate
            assert row["top1_index"] == -1 and row["top1"] == "0000"
        assert np.isfinite(arrays["logits"][i]).all()
        assert -1.0 <= arrays["values"][i] <= 1.0


def test_legal_argmax(fixture):
    arrays, meta, _, _ = fixture
    for i, row in enumerate(meta):
        legal = legal_mask(chess.Board(row["fen"]))
        if not legal.any():
            continue
        masked = np.where(legal, arrays["logits"][i].astype(np.float64), -np.inf)
        assert int(masked.argmax()) == row["top1_index"], row["id"]


def test_mirror_twins(fixture):
    arrays, meta, _, _ = fixture
    by_id = {row["id"]: i for i, row in enumerate(meta)}
    pairs = [r for r in meta if "mirror_of" in r]
    assert len(pairs) >= 8
    for row in pairs:
        j = by_id[row["mirror_of"]]
        i = by_id[row["id"]]
        assert np.array_equal(arrays["x_u8"][i], arrays["x_u8"][j])
        assert np.array_equal(arrays["x_f32"][i].view(np.uint32),
                              arrays["x_f32"][j].view(np.uint32))
        assert row["indices"] == meta[j]["indices"]
        assert abs(float(arrays["values"][i]) - float(arrays["values"][j])) < 1e-6
        assert np.max(np.abs(arrays["logits"][i] - arrays["logits"][j])) < 1e-6
        assert row["turn"] != meta[j]["turn"]


def test_buckets(fixture):
    _, meta, _, _ = fixture
    buckets = {r["bucket"] for r in meta}
    for name in ("middlegame", "canonical", "castling", "en_passant",
                 "promotion", "terminal", "syzygy", "mirror"):
        assert name in buckets
    assert sum(1 for r in meta if r["bucket"] == "syzygy") == 15
