"""Tests for the Lapis Studio backend helpers (no server or model needed)."""
from __future__ import annotations

import os
from pathlib import Path

import chess

from chessbot.gui_server import (Game, Settings, budget_from, checkpoint_list,
                                 go_command, outcome_info, parse_info_line,
                                 syzygy_available, uci_to_move)


# ------------------------------------------------------------------ info line ----
def test_parse_info_line_reads_engine_telemetry():
    info = parse_info_line(
        "info depth 12 nodes 3400 time 220 nps 15454 score cp -41 tbhits 2 "
        "pv e2e4 e7e5 g1f3"
    )
    assert info == {
        "depth": 12,
        "nodes": 3400,
        "time": 220,
        "nps": 15454,
        "cp": -41,
        "tbhits": 2,
        "pv": ["e2e4", "e7e5", "g1f3"],
    }


def test_parse_info_line_handles_mate_and_unknown_tokens():
    info = parse_info_line("info score mate -3 string searching the root")
    assert info["mate"] == -3
    assert info["string"] == "searching the root"
    assert parse_info_line("bestmove e2e4") is None
    assert parse_info_line("info string syzygy disabled")["string"] == "syzygy disabled"


# ------------------------------------------------------------------------ game ----
def test_new_game_sets_sides_and_start_position():
    game = Game()
    game.reset(color="black")
    assert game.human_color == chess.BLACK
    assert game.engine_color == chess.WHITE
    assert game.board.turn == chess.WHITE
    assert game.state()["moves"] == []

    game.reset(fen="4k3/8/8/8/8/8/8/4K2R w - - 0 1", color="white")
    assert game.start_fen.startswith("4k3/")
    assert game.state()["human_color"] == "white"


def test_reset_rejects_invalid_and_finished_positions():
    game = Game()
    for fen in ("not a fen", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
        try:
            game.reset(fen=fen)
        except ValueError:
            pass
        else:                                   # pragma: no cover - failure path
            raise AssertionError(f"accepted {fen!r}")


def test_push_tracks_san_fen_and_position_command():
    game = Game()
    move = uci_to_move(game.board.fen(), "e2e4")
    payload = game.push(move)
    assert payload["san"] == "e4"
    assert payload["uci"] == "e2e4"
    assert payload["last_move"] == {"from": "e2", "to": "e4"}
    assert game.state()["moves"][0]["san"] == "e4"
    assert game.position_command() == f"position fen {game.start_fen} moves e2e4"


def test_outcome_info_checkmate_stalemate_and_material():
    game = Game()
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        game.push(uci_to_move(game.board.fen(), uci))
    assert game.over
    assert outcome_info(game.board) == {"result": "0-1", "reason": "checkmate"}
    assert game.status()["game_over"] is True

    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert outcome_info(stalemate) == {"result": "1/2-1/2", "reason": "stalemate"}

    bare_kings = chess.Board("8/8/8/8/8/8/4k3/4K3 w - - 0 1")
    assert outcome_info(bare_kings) == {
        "result": "1/2-1/2", "reason": "insufficient material"}

    assert outcome_info(chess.Board()) is None


def test_reset_clears_the_clock_state():
    game = Game()
    game.configure_clock(5, 2)
    game.last_ts -= 3.0
    game.touch(chess.WHITE)
    game.reset(color="black")
    assert game.clocks == {chess.WHITE: 180.0, chess.BLACK: 180.0}
    assert game.increments == {chess.WHITE: 0.0, chess.BLACK: 0.0}


def test_finish_marks_a_resignation():
    game = Game()
    game.finish("0-1", "resignation")
    assert game.over
    assert game.status() == {"game_over": True, "result": "0-1", "reason": "resignation"}


# ------------------------------------------------------------------------- go ----
def test_go_command_modes():
    game = Game()
    assert go_command(game, {"mode": "time", "movetime": 0.3}) == "go movetime 300"
    assert go_command(game, {"mode": "time", "movetime": 0.001}) == "go movetime 10"
    assert go_command(game, {"mode": "sims", "sims": 800}) == "go nodes 800"
    assert go_command(game, {"mode": "infinite"}) == "go infinite"

    game.configure_clock(180, 2)
    assert go_command(game, {"mode": "clock"}) == (
        "go wtime 180000 btime 180000 winc 2000 binc 2000")


def test_budget_from_normalises_modes_and_clamps():
    assert budget_from({"budget": {"mode": "movetime", "movetime": 1.25}})["mode"] == "time"
    assert budget_from({"budget": {"mode": "movetime", "movetime": 1.25}})["movetime"] == 1.25
    assert budget_from({"mode": "sims", "sims": 999_999})["sims"] == 50_000
    clock = budget_from({"budget": {"mode": "clock", "tc_base": 0.1, "tc_inc": 99}})
    assert clock["tc_base"] == 0.5 and clock["tc_inc"] == 60.0
    assert budget_from({"budget": {"mode": "infinite"}})["mode"] == "infinite"
    default = budget_from({})
    assert default == {"mode": "time", "movetime": 0.3, "sims": 200,
                       "tc_base": 180.0, "tc_inc": 0.0}


def test_game_modes_set_the_player_map():
    game = Game()
    game.reset(game_mode="analysis")
    assert game.mode == "analysis"
    assert game.players == {chess.WHITE: "human", chess.BLACK: "human"}

    game.reset(game_mode="eve")
    assert game.mode == "play"
    assert game.players == {chess.WHITE: "engine", chess.BLACK: "engine"}

    game.reset(color="black")
    assert game.players == {chess.BLACK: "human", chess.WHITE: "engine"}
    assert game.state()["players"] == {"white": "engine", "black": "human"}


def test_load_pgn_replays_into_an_analysis_board():
    game = Game()
    game.load_pgn("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0")
    assert game.mode == "analysis"
    assert [m["san"] for m in game.moves] == ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]
    assert game.board.fen().startswith("r1bqkbnr/1ppp1ppp/p1n5/1B2p3")
    assert game.result == "1-0" and game.reason == "result recorded in PGN"

    try:
        Game().load_pgn("1. e4 e5 2. Nf3 Nf6 3. Nc6")
    except ValueError:
        pass
    else:                                            # pragma: no cover - failure path
        raise AssertionError("accepted an illegal PGN")
    try:
        Game().load_pgn("")
    except ValueError:
        pass
    else:                                            # pragma: no cover - failure path
        raise AssertionError("accepted an empty PGN")


def test_checkpoint_list_finds_pt_files(monkeypatch, tmp_path):
    from chessbot import gui_server

    monkeypatch.setattr(gui_server, "checkpoint_dir", lambda: tmp_path)
    assert checkpoint_list() == []
    (tmp_path / "b.pt").write_bytes(b"")
    (tmp_path / "a.pt").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.split("/")[-1] for p in checkpoint_list()] == ["a.pt", "b.pt"]


def test_engine_command_enables_async_search_and_tree_reuse():
    cmd = Settings(tree_reuse=True).engine_command()
    assert "--async-search" in cmd
    assert "--reuse" in cmd and "--no-reuse" not in cmd
    cmd = Settings(tree_reuse=False).engine_command()
    assert "--no-reuse" in cmd


def test_engine_command_passes_multipv_and_describe_reports_it():
    settings = Settings(multipv=3)
    cmd = settings.engine_command()
    assert cmd[cmd.index("--multipv") + 1] == "3"
    assert settings.describe()["multipv"] == 3


def test_app_exposes_health_and_favicon_routes():
    import asyncio
    import json

    from chessbot.gui_server import STATIC_DIR, create_app

    app = create_app(Settings())
    routes = {route.path: route for route in app.routes}
    assert "/health" in routes and "/favicon.ico" in routes and "/favicon.svg" in routes
    response = asyncio.run(routes["/health"].endpoint())
    assert json.loads(response.body) == {"status": "ok"}

    icon = STATIC_DIR / "icon.png"
    assert icon.is_file()
    favicon = asyncio.run(routes["/favicon.ico"].endpoint())
    assert favicon.media_type == "image/png" and Path(favicon.path) == icon



def test_clock_touch_charges_time_and_adds_increment():
    game = Game()
    game.configure_clock(10, 3)
    game.last_ts -= 2.0                              # pretend two seconds elapsed
    game.touch(chess.WHITE)
    assert 10.9 <= game.clocks[chess.WHITE] <= 11.1
    assert game.clocks[chess.BLACK] == 10


# -------------------------------------------------------------------- settings ----
def test_engine_command_defaults_to_batched_and_progress():
    cmd = Settings(syzygy_path="/tmp/tb").engine_command()
    assert "--search" in cmd and cmd[cmd.index("--search") + 1] == "batched"
    assert "--progress" in cmd
    assert "--syzygy-path" in cmd and cmd[cmd.index("--syzygy-path") + 1] == "/tmp/tb"
    assert "--device" not in cmd                     # "auto" stays implicit

    cmd = Settings(device="cpu", syzygy_path=None).engine_command()
    assert cmd[cmd.index("--device") + 1] == "cpu"
    assert "--syzygy-path" not in cmd


def test_syzygy_available_requires_real_tables(tmp_path):
    assert not syzygy_available(None)
    assert not syzygy_available("")
    assert not syzygy_available(str(tmp_path))
    (tmp_path / "KQvK.rtbw").write_bytes(b"")
    assert syzygy_available(str(tmp_path))
    assert syzygy_available(f"/does/not/exist{os.pathsep}{tmp_path}")
    assert Settings(syzygy_path=str(tmp_path)).describe()["syzygy"]["available"] is True
    assert Settings(syzygy_path="").describe()["syzygy"]["available"] is False


def test_uci_to_move_rejects_illegal_input():
    with_bad_syntax = chess.Board()
    try:
        uci_to_move(with_bad_syntax.fen(), "e2e9")
    except ValueError:
        pass
    else:                                            # pragma: no cover
        raise AssertionError("accepted invalid syntax")

    try:
        uci_to_move(chess.Board().fen(), "e2e5")
    except ValueError:
        pass
    else:                                            # pragma: no cover
        raise AssertionError("accepted an illegal move")
