"""Tests for the opt-in `info` telemetry that the Web GUI streams."""
from __future__ import annotations

import contextlib
import io

import chess

from chessbot import time_manager as T
from chessbot.uci_server import (MAX_MULTIPV, UciServer, principal_variation,
                                 ranked_lines, warmup)


class FakeNode:
    """Just enough of `search.Node` for the PV walker (no MCTS import needed)."""

    def __init__(self, n: int = 1, children: dict | None = None, w: float = 0.0):
        self.n = n
        self.w = w
        self.prior = 0.0
        self.children = children or {}

    def q(self):
        return self.w / self.n if self.n else 0.0


def test_principal_variation_follows_the_most_visited_path():
    uci = chess.Move.from_uci
    root = FakeNode(children={
        uci("e2e4"): FakeNode(5, {
            uci("e7e5"): FakeNode(3, {uci("g1f3"): FakeNode(2)}),
            uci("c7c5"): FakeNode(1),
        }),
    })
    pv = principal_variation(chess.Board(), root, uci("e2e4"))
    assert pv == ["e2e4", "e7e5", "g1f3"]


def test_principal_variation_stops_at_missing_or_illegal_continuations():
    uci = chess.Move.from_uci
    board = chess.Board()
    root = FakeNode(children={uci("e2e4"): FakeNode(4)})
    assert principal_variation(board, root, uci("e2e4")) == ["e2e4"]
    # A move that is not legal from the root yields no PV instead of raising.
    assert principal_variation(board, FakeNode(), uci("e2e5")) == []


def test_principal_variation_respects_max_len():
    uci = chess.Move.from_uci
    board = chess.Board()
    root = FakeNode(children={uci("e2e4"): FakeNode(2, {uci("e7e5"): FakeNode(1)})})
    assert len(principal_variation(board, root, uci("e2e4"), max_len=1)) == 1


def test_warmup_runs_one_dummy_forward_pass():
    import torch

    seen = {}

    class FakeNet(torch.nn.Module):
        def forward(self, x):
            seen["shape"] = tuple(x.shape)
            return None

    warmup(FakeNet(), "cpu")
    assert seen["shape"] == (1, 18, 8, 8)


# --------------------------------------------------- infinite / async search ----
def test_parse_go_and_allocate_infinite():
    go = T.parse_go("go infinite".split())
    assert go == {"infinite": True}
    budget = T.allocate(chess.Board(), go, overhead=0.05)
    assert budget.sims is None and budget.hard is None and budget.soft is None
    assert budget.reason == "infinite"


def test_go_infinite_keeps_priority_over_defaults():
    go = T.parse_go("infinite".split())
    budget = T.allocate(chess.Board(), go, default_movetime=0.3, default_sims=200)
    assert budget.reason == "infinite"


# ------------------------------------------------------ runtime `setoption` ----
def test_uci_setoption_updates_batch_cpuct_and_mode():
    srv = UciServer(None, "cpu", 10, 1.5)
    srv.set_batch_size("32")
    assert srv.mcts.batch_size == 32
    srv.set_batch_size("9999")                     # clamped
    assert srv.mcts.batch_size == 256
    srv.set_batch_size("nonsense")                 # ignored
    assert srv.mcts.batch_size == 256

    srv.set_cpuct("2.25")
    assert srv.mcts.c_puct == 2.25
    srv.set_cpuct("-1")                            # rejected
    assert srv.mcts.c_puct == 2.25

    srv.set_search_mode("simple")
    assert srv.search_mode == "simple" and srv.mcts.batched is False
    srv.set_search_mode("batched")
    assert srv.mcts.batched is True
    srv.set_search_mode("bogus")                   # ignored
    assert srv.search_mode == "batched"


def test_uci_setoption_tree_reuse_clears_the_tree():
    srv = UciServer(None, "cpu", 10, 1.5)
    srv.mcts._tree_root = object()
    srv.set_tree_reuse("false")
    assert srv.mcts.reuse is False
    assert srv.mcts._tree_root is None
    srv.set_tree_reuse("true")
    assert srv.mcts.reuse is True
    srv.set_tree_reuse("maybe")                    # rejected, stays on
    assert srv.mcts.reuse is True


def test_uci_setoption_unknown_names_are_ignored():
    srv = UciServer(None, "cpu", 10, 1.5)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        srv.handle("setoption name Unknown value 1")
        srv.handle("isready")
    assert "readyok" in out.getvalue()


# ------------------------------------------------------------------ multipv ----
def test_ranked_lines_orders_by_visits_and_flips_to_root_value():
    uci = chess.Move.from_uci
    root = FakeNode(children={
        uci("e2e4"): FakeNode(6, w=3.0),           # q = +0.5 for Black -> -0.5 for White
        uci("d2d4"): FakeNode(2, w=-1.0),          # q = -0.5 for Black -> +0.5 for White
        uci("g1f3"): FakeNode(0, w=0.0),           # never searched: no usable line
    })
    lines = ranked_lines(chess.Board(), root, k=5)
    assert [move.uci() for move, _v, _pv in lines] == ["e2e4", "d2d4"]
    assert [round(v, 6) for _m, v, _pv in lines] == [-0.5, 0.5]
    assert lines[0][2] == ["e2e4"]
    assert len(ranked_lines(chess.Board(), root, k=1)) == 1


def test_uci_multipv_option_is_advertised_and_clamped():
    srv = UciServer(None, "cpu", 10, 1.5)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        srv._declare_options()
    assert (f"option name MultiPV type spin default 1 min 1 max {MAX_MULTIPV}"
            in out.getvalue())

    srv.set_multipv("3")
    assert srv.multipv == 3
    srv.set_multipv("0")
    assert srv.multipv == 1
    srv.set_multipv("999")
    assert srv.multipv == MAX_MULTIPV
    srv.set_multipv("junk")
    assert srv.multipv == MAX_MULTIPV


def test_emit_info_only_tags_multipv_for_multiple_lines():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        UciServer._emit_info(4, 120, 0.5, 0.2, ["e2e4", "e7e5"], 0, 2)
        UciServer._emit_info(4, 120, 0.5, 0.2, ["e2e4"])
    first, second = out.getvalue().splitlines()
    assert " multipv 2 pv e2e4 e7e5" in first
    assert "multipv" not in second and " pv e2e4" in second

