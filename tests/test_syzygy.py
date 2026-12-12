"""Syzygy tablebase tests: pure selection rules, MCTS/UCI integration, real 3-4-5 tables.

Run:  uv run pytest

The real-table tests auto-skip when no tables are available.  Locally:

    uv run python scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5
"""
from __future__ import annotations

import contextlib
import io
import os

import chess
import pytest
import torch

from chessbot.encoding import NUM_MOVES
from chessbot.search import MCTS, pick
from chessbot.syzygy import (SyzygyTablebase, choose_root_move, clock_adjusted_wdl,
                             default_syzygy_path, infer_max_pieces, is_probeable,
                             split_paths, wdl_value)
from chessbot.uci_server import UciServer, parse_setoption


# ------------------------------------------------------------------ helpers ----
class CountingNet:
    """Deterministic dummy network; counts calls so tests can prove a TB hit skips it."""

    def __init__(self, value: float = 0.0):
        self.calls = self.items = 0
        self.value = value

    def __call__(self, x):
        self.calls += 1
        self.items += len(x)
        return (torch.zeros((len(x), NUM_MOVES)),
                torch.full((len(x),), self.value))


class BoomNet:
    """Any forward pass is a bug (an exact tablebase root must not call the network)."""

    def __call__(self, x):
        raise AssertionError("the network must not be called for a tablebase root")


class FakeTB:
    """Drop-in tablebase double for MCTS/UCI tests."""

    enabled = True
    max_pieces = 5
    has_dtz = True
    reason = None

    def __init__(self, root=None, leaf=None):
        self.root, self.leaf = root, leaf
        self.root_calls = self.leaf_calls = 0
        self.closed = False

    def probe_root(self, board):
        self.root_calls += 1
        return self.root(board) if callable(self.root) else self.root

    def probe_wdl_value(self, board):
        self.leaf_calls += 1
        return self.leaf(board) if callable(self.leaf) else self.leaf

    def close(self):
        self.closed = True
        self.enabled = False


def _uci(child):
    return child.move_stack[-1].uci()


def _probes(wdl: dict, dtz: dict | None = None):
    """Build child probes keyed by the move that produced the child."""
    def probe_wdl(child):
        return wdl[_uci(child)]

    if dtz is None:
        return probe_wdl, None

    def probe_dtz(child):
        return dtz[_uci(child)]

    return probe_wdl, probe_dtz


def run_lines(srv: UciServer, line: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        srv.handle(line)
    return out.getvalue()


# -------------------------------------------------------- selection rules ----
def test_fastest_win_is_selected():
    board = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    wdl = {"a1a2": -2, "a1b1": -2, "a1b2": -2}
    dtz = {"a1a2": -5, "a1b1": -2, "a1b2": -3}
    move, value, dist = choose_root_move(board, *_probes(wdl, dtz))
    assert move.uci() == "a1b1"
    assert value == 1.0 and dist == 2


def test_loss_maximises_resistance():
    board = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    wdl = {"a1a2": 2, "a1b1": 2, "a1b2": 2}
    dtz = {"a1a2": 2, "a1b1": 5, "a1b2": 3}
    move, value, dist = choose_root_move(board, *_probes(wdl, dtz))
    assert move.uci() == "a1b1"
    assert value == -1.0 and dist == -5


def test_cursed_win_loses_to_a_true_draw():
    board = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    wdl = {"a1a2": -1, "a1b1": -1, "a1b2": 0}
    dtz = {"a1a2": -101, "a1b1": -110, "a1b2": 0}
    move, value, dist = choose_root_move(board, *_probes(wdl, dtz))
    assert move.uci() == "a1b2"
    assert value == 0.0 and dist == 0


def test_cursed_win_without_a_draw_maps_to_zero():
    board = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    wdl = {"a1a2": -1, "a1b1": -1, "a1b2": -1}
    dtz = {"a1a2": -101, "a1b1": -102, "a1b2": -103}
    move, value, _ = choose_root_move(board, *_probes(wdl, dtz))
    assert value == 0.0
    assert move.uci() in wdl


def test_halfmove_clock_downgrades_a_slow_win():
    # 95 + 1 (this king move) + 10 DTZ = 106 > 100 -> draw, not a win.
    late = chess.Board("8/8/8/8/8/8/8/K6k w - - 95 1")
    wdl = {"a1a2": -2, "a1b1": -2, "a1b2": -2}
    dtz = {"a1a2": -10, "a1b1": -10, "a1b2": -10}
    move, value, _ = choose_root_move(late, *_probes(wdl, dtz))
    assert value == 0.0
    assert move.uci() in wdl

    early = chess.Board("8/8/8/8/8/8/8/K6k w - - 80 1")
    _, value, _ = choose_root_move(early, *_probes(wdl, dtz))
    assert value == 1.0


def test_missing_table_is_skipped_not_fatal():
    board = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    wdl = {"a1a2": KeyError, "a1b1": -2, "a1b2": -2}
    dtz = {"a1a2": -1, "a1b1": -2, "a1b2": -3}

    def probe_wdl(child):
        v = wdl[_uci(child)]
        if v is KeyError:
            raise KeyError("missing")
        return v

    move, value, _ = choose_root_move(board, probe_wdl,
                                      lambda c: dtz[_uci(c)])
    assert move.uci() == "a1b1" and value == 1.0

    def always_missing(child):
        raise KeyError("missing")

    assert choose_root_move(board, always_missing) is None


def test_zeroing_move_breaks_a_dtz_tie():
    board = chess.Board("7k/8/8/8/8/8/1P6/K7 w - - 0 1")
    wdl = {m.uci(): -2 for m in board.legal_moves}
    dtz = {m.uci(): -5 for m in board.legal_moves}
    move, value, dist = choose_root_move(board, *_probes(wdl, dtz))
    assert move.uci() in ("b2b3", "b2b4")       # a pawn move resets the clock
    assert value == 1.0 and dist == 5


def test_clock_adjusted_wdl_table():
    assert clock_adjusted_wdl(-2, -10, 0) == -2
    assert clock_adjusted_wdl(-2, -10, 90) == -2      # 100 exactly: still in time
    assert clock_adjusted_wdl(-2, -10, 91) == 0       # 101: claim before zeroing
    assert clock_adjusted_wdl(2, 10, 95) == 0
    assert clock_adjusted_wdl(1, 101, 0) == 0
    assert clock_adjusted_wdl(-1, -101, 0) == 0
    assert clock_adjusted_wdl(0, 0, 0) == 0
    assert clock_adjusted_wdl(-2, None, 99) == -2     # no DTZ -> WDL fallback
    assert [wdl_value(v) for v in (-2, 0, 2)] == [-1.0, 0.0, 1.0]


def test_probe_eligibility_and_inference():
    start = chess.Board()
    assert not is_probeable(start, 32)                # castling rights
    kqk = chess.Board("k7/8/8/8/8/8/5K2/6Q1 w - - 0 1")
    assert is_probeable(kqk, 5)
    assert not is_probeable(kqk, 2)                   # more pieces than the tables
    fifty = chess.Board("k7/8/8/8/8/8/5K2/6Q1 w - - 100 1")
    assert not is_probeable(fifty, 5)
    assert infer_max_pieces(["KQvK.rtbw", "KQvKR.rtbw", "KQvKR.rtbz"]) == 4
    assert infer_max_pieces([]) == 0


def test_path_normalisation():
    assert split_paths("") == []
    assert split_paths([]) == []
    assert split_paths("/a/b") == ["/a/b"]
    assert split_paths(["/a", "/b"]) == ["/a", "/b"]
    assert split_paths(f"/a{os.pathsep}/b") == ["/a", "/b"]


def test_default_path_uses_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SYZYGY_PATH", str(tmp_path))
    assert default_syzygy_path() == str(tmp_path)
    assert split_paths(None) == [str(tmp_path)]


def test_eval_forwards_syzygy_path():
    from chessbot.eval import bot_uci_cmd

    cmd = bot_uci_cmd("c.pt", 50, 1.5, syzygy_path="/tmp/tb")
    assert "--syzygy-path" in cmd
    assert cmd[cmd.index("--syzygy-path") + 1] == "/tmp/tb"
    assert "--syzygy-path" not in bot_uci_cmd("c.pt", 50, 1.5)


def test_disabled_tablebase_is_graceful():
    kqk = chess.Board("k7/8/8/8/8/8/5K2/6Q1 w - - 0 1")
    tb = SyzygyTablebase("/definitely/not/a/directory")
    assert not tb.enabled and tb.max_pieces == 0 and tb.reason
    assert tb.probe_root(kqk) is None
    assert tb.probe_wdl_value(kqk) is None
    with SyzygyTablebase("") as empty:
        assert not empty.enabled
    assert not tb.enabled


def test_tablebase_infers_the_material_set(tmp_path):
    # python-chess opens tables lazily, so placeholder names are enough to infer the set.
    for name in ("KQvK.rtbw", "KQvKR.rtbw", "KQvKR.rtbz"):
        (tmp_path / name).write_bytes(b"")
    tb = SyzygyTablebase(tmp_path)
    assert tb.enabled and tb.max_pieces == 4 and tb.has_dtz
    tb.close()
    assert not tb.enabled


# ------------------------------------------------------------- MCTS wiring ----
@pytest.mark.parametrize("batched", [False, True])
def test_mcts_root_hit_uses_no_network(batched):
    move = chess.Move.from_uci("e2e4")
    tb = FakeTB(root=lambda board: (move, 1.0, 4))
    mcts = MCTS(BoomNet(), "cpu", sims=50, batched=batched, syzygy=tb)
    root = mcts.search(chess.Board())
    assert pick(root) == move
    assert list(root.children) == [move]
    assert root.n == 1 and root.q() == 1.0
    assert mcts.stats["tb_hits"] == 1 and mcts.stats["tb_root_hits"] == 1


def test_mcts_search_level_syzygy_override():
    move = chess.Move.from_uci("d2d4")
    tb = FakeTB(root=lambda board: (move, 0.0, 0))
    mcts = MCTS(BoomNet(), "cpu", sims=20)
    root = mcts.search(chess.Board(), syzygy=tb)
    assert pick(root) == move and root.q() == 0.0
    assert mcts.stats["tb_root_hits"] == 1


@pytest.mark.parametrize("batched", [False, True])
def test_mcts_leaf_hit_backs_up_exact_value_without_network(batched):
    sims = 12
    tb = FakeTB(root=None, leaf=1.0)
    net = CountingNet(value=0.0)
    mcts = MCTS(net, "cpu", sims=sims, batch_size=4, batched=batched, syzygy=tb)
    root = mcts.search(chess.Board())
    assert mcts.stats["tb_hits"] == sims
    assert mcts.stats["tb_root_hits"] == 0
    # Only the root expansion needed the network; every leaf was finished by the tablebase.
    assert net.calls == 1
    assert all(c.q() == 1.0 for c in root.children.values() if c.n)


def test_mcts_disabled_tablebase_matches_network_search():
    tb = SyzygyTablebase("/definitely/not/a/directory")
    a = MCTS(CountingNet(value=0.25), "cpu", sims=40).search(chess.Board())
    b = MCTS(CountingNet(value=0.25), "cpu", sims=40, syzygy=tb).search(chess.Board())
    assert {m.uci(): c.n for m, c in a.children.items()} == \
           {m.uci(): c.n for m, c in b.children.items()}


# --------------------------------------------------------------- UCI wiring ----
def test_uci_advertises_syzygypath(monkeypatch):
    monkeypatch.setattr("chessbot.uci_server.SyzygyTablebase", FakeTB)
    srv = UciServer(None, "cpu", 10, 1.5)
    out = run_lines(srv, "uci")
    assert "option name SyzygyPath type string" in out
    assert "uciok" in out


def test_uci_setoption_reloads_and_disables(monkeypatch):
    monkeypatch.setattr("chessbot.uci_server.SyzygyTablebase", FakeTB)
    srv = UciServer(None, "cpu", 10, 1.5)
    run_lines(srv, "setoption name SyzygyPath value /tmp/tables")
    assert srv.syzygy_path == "/tmp/tables"
    assert isinstance(srv.syzygy, FakeTB)
    assert srv.mcts.syzygy is srv.syzygy
    old = srv.syzygy
    run_lines(srv, "setoption name SyzygyPath value")
    assert srv.syzygy is None and srv.mcts.syzygy is None
    assert old.closed


def test_uci_go_reports_a_tablebase_root():
    srv = UciServer(None, "cpu", 10, 1.5)
    move = chess.Move.from_uci("e2e4")
    srv.mcts.syzygy = FakeTB(root=lambda board: (move, 1.0, 3))
    run_lines(srv, "position startpos")
    out = run_lines(srv, "go nodes 40")
    info = next(line for line in out.splitlines() if line.startswith("info"))
    assert "depth 1" in info and "nodes 0" in info and "tbhits 1" in info
    assert "score cp" in info and "pv e2e4" in info
    assert "bestmove e2e4" in out
    assert srv.mcts.stats["tb_root_hits"] == 1


def test_uci_go_reports_leaf_tbhits():
    srv = UciServer(CountingNet(), "cpu", 10, 1.5, reuse=False)
    srv.mcts.syzygy = FakeTB(root=None, leaf=0.0)
    run_lines(srv, "position startpos")
    out = run_lines(srv, "go nodes 40")
    info = next(line for line in out.splitlines() if line.startswith("info"))
    assert "tbhits 40" in info
    assert "bestmove" in out


def test_parse_setoption_keeps_spaces():
    assert parse_setoption("name SyzygyPath value /a b/c".split()) == ("SyzygyPath", "/a b/c")
    assert parse_setoption("name Threads value 2".split()) == ("Threads", "2")
    assert parse_setoption("uci".split()) == (None, None)


# ----------------------------------------------------------- real tables ----
@pytest.fixture(scope="module")
def real_tb():
    path = default_syzygy_path()
    if not path:
        pytest.skip("no Syzygy tables (set SYZYGY_PATH or download assets/syzygy)")
    tb = SyzygyTablebase(path)
    if not tb.enabled:
        pytest.skip(f"Syzygy unavailable: {tb.reason}")
    yield tb
    tb.close()


def test_real_tables_cover_three_pieces(real_tb):
    assert real_tb.max_pieces >= 3


@pytest.mark.parametrize("fen", [
    "k7/8/8/8/8/8/5K2/6Q1 w - - 0 1",     # KQvK
    "k7/8/8/8/8/8/5K2/6R1 w - - 0 1",     # KRvK
])
def test_real_won_endgames(real_tb, fen):
    board = chess.Board(fen)
    hit = real_tb.probe_root(board)
    assert hit is not None
    move, value, dtz = hit
    assert value == 1.0 and dtz > 0
    assert move in board.legal_moves
    child = board.copy(); child.push(move)
    assert not child.is_stalemate()
    assert real_tb.probe_wdl_value(board) == 1.0


@pytest.mark.parametrize("fen", [
    "k7/8/8/8/8/8/5K2/6B1 w - - 0 1",     # KBvK
    "k7/8/8/8/8/8/5K2/6N1 w - - 0 1",     # KNvK
])
def test_real_drawn_endgames(real_tb, fen):
    board = chess.Board(fen)
    hit = real_tb.probe_root(board)
    assert hit is not None
    assert hit[1] == 0.0
    assert real_tb.probe_wdl_value(board) == 0.0


def test_real_losing_side(real_tb):
    board = chess.Board("k7/8/8/8/8/8/5K2/6Q1 b - - 0 1")
    hit = real_tb.probe_root(board)
    assert hit is not None
    move, value, dtz = hit
    assert value == -1.0 and dtz < 0 and move in board.legal_moves
    assert real_tb.probe_wdl_value(board) == -1.0


def test_real_rejects_castling_and_absent_tables(real_tb):
    assert real_tb.probe_root(chess.Board()) is None
    assert real_tb.probe_wdl_value(chess.Board()) is None


def test_real_fifty_move_rule_at_the_root_and_leaf(real_tb):
    board = chess.Board("k7/8/8/8/8/8/5K2/6Q1 w - - 99 1")
    assert real_tb.probe_wdl_value(board) == 0.0
    hit = real_tb.probe_root(board)
    assert hit is not None and hit[1] == 0.0


# ------------------------------------------------------------ downloader ----
def test_downloader_helpers():
    from scripts.download_syzygy import parse_index, piece_count, requested_tablenames

    names = requested_tablenames([3])
    assert len(names) == 5 and "KQvK" in names
    assert all(piece_count(n) == 3 for n in names)
    four = requested_tablenames([3, 4])
    assert len(four) == 35
    html = ('<a href="KQvK.rtbw">KQvK.rtbw</a> 07-Dec-2013 02:14 272\n'
            '<a href="KQvKR.rtbz">KQvKR.rtbz</a> 07-Dec-2013 02:14 12345\n')
    assert parse_index(html) == {"KQvK.rtbw": 272, "KQvKR.rtbz": 12345}
