"""The evaluation harness must survive a crashed engine during cleanup."""
from __future__ import annotations

from chessbot.eval import _quit_engine


class _Transport:
    def __init__(self):
        self.killed = False
        self.closed = False

    def kill(self):
        self.killed = True
        raise ProcessLookupError("already gone")

    def close(self):
        self.closed = True


class _BrokenEngine:
    def __init__(self):
        self.transport = _Transport()
        self.closed = False
        self.quit_called = False

    def quit(self):
        self.quit_called = True
        raise RuntimeError("EngineTerminatedError: process exited")

    def close(self):
        self.closed = True


def test_quit_engine_never_raises_and_still_kills_the_transport():
    engine = _BrokenEngine()
    _quit_engine(engine)                      # must not propagate quit()'s exception
    assert engine.quit_called
    assert engine.transport.killed
    assert engine.transport.closed
    assert engine.closed


def test_quit_engine_accepts_none():
    _quit_engine(None)
