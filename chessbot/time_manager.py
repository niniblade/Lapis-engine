"""Dynamic time management for the UCI server.

All clock values are in seconds. `allocate()` turns a parsed `go` command into a soft limit (stop
early when the best move is already decided), a hard limit (never exceed it), a simulation cap and
a minimum number of simulations. Explicit `movetime`/`nodes` keep their old meaning exactly.
"""
from dataclasses import dataclass

import chess

# `go` values that arrive in milliseconds (everything else is a plain count).
GO_KEYS = {"movetime": 1e-3, "wtime": 1e-3, "btime": 1e-3, "winc": 1e-3, "binc": 1e-3,
           "nodes": 1, "movestogo": 1}


def parse_go(tokens):
    """-> dict with movetime/clock values in SECONDS, nodes/movestogo as numbers."""
    out = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "infinite":
            out["infinite"] = True
            i += 1
        elif t in GO_KEYS and i + 1 < len(tokens):
            try:
                out[t] = float(tokens[i + 1]) * GO_KEYS[t]
            except ValueError:
                pass
            i += 2
        else:
            i += 1
    return out


def estimate_moves(board, movestogo=None):
    """Moves left to allocate for: `movestogo` if the GUI sent it, else a phase estimate."""
    if movestogo is not None:
        try:
            m = int(movestogo)
        except (TypeError, ValueError):
            m = 0
        if m > 0:
            return m
    pieces = len(board.piece_map())
    return int(max(10, min(40, round(0.5 * (50 - board.fullmove_number) + 0.5 * pieces))))


@dataclass(frozen=True)
class Budget:
    soft: float | None = None          # stop early after this when the move is decided
    hard: float | None = None          # never search past this
    sims: int | None = None            # explicit simulation cap (None = time based)
    min_sims: int = 16                 # simulations before stop()/early_stop() are honoured
    early_stop: bool = False           # whether the caller may stop at `soft`
    panic: bool = False                # low on time: use one position per network call
    reason: str = ""


def allocate(board, go, *, default_movetime=None, default_nodes=None, default_sims=200,
             overhead=0.05, min_sims=16):
    """Choose soft/hard limits for this move.

    Priority is unchanged: explicit `go movetime` > explicit `go nodes` > the side's clock >
    the command-line defaults (--movetime > --nodes > --sims).
    """
    movetime = go.get("movetime")
    nodes = int(go["nodes"]) if "nodes" in go else None

    if movetime is not None:                       # exact old behaviour: one limit, no early stop
        t = max(0.001, movetime)
        if nodes is not None:                      # both given: whichever limit comes first
            return Budget(soft=t, hard=t, sims=max(1, nodes), min_sims=min_sims,
                          early_stop=False, reason="movetime+nodes")
        return Budget(soft=t, hard=t, sims=None, min_sims=min_sims,
                      early_stop=False, reason="movetime")
    if nodes is not None:                          # exact simulation count, no time limit
        return Budget(soft=None, hard=None, sims=max(1, nodes), min_sims=0,
                      early_stop=False, reason="nodes")
    if go.get("infinite"):                         # run until the caller's stop() fires
        return Budget(soft=None, hard=None, sims=None, min_sims=0,
                      early_stop=False, reason="infinite")

    me, inc = ("wtime", "winc") if board.turn == chess.WHITE else ("btime", "binc")
    if me in go:
        left = max(0.0, go[me])
        plus = max(0.0, go.get(inc, 0.0))
        mtg = estimate_moves(board, go.get("movestogo"))
        usable = max(0.0, left - overhead)         # reserve for Python/UCI latency
        base = usable / mtg + 0.8 * plus           # keep part of the increment in reserve
        panic = left <= max(1.0, 8.0 * plus)       # less than ~8 increments left
        if panic:
            soft = min(base, 0.15 * usable)
            hard = min(usable, max(2.0 * soft, 0.3 * usable))
            low = 1
        else:
            soft = min(base, 0.4 * usable)         # never spend >40% of what is usable
            hard = min(0.8 * usable, max(3.0 * soft, soft + 0.25))
            low = min_sims
        soft = max(soft, 0.005)
        hard = max(hard, soft)
        return Budget(soft=soft, hard=hard, sims=None, min_sims=low, early_stop=True,
                      panic=panic,
                      reason=f"clock {left:.2f}s +{plus:.2f}s / {mtg} moves"
                             + (" panic" if panic else ""))

    if default_movetime is not None:               # bare `go`: command-line defaults
        t = max(0.001, default_movetime)
        return Budget(soft=t, hard=t, sims=None, min_sims=min_sims,
                      early_stop=False, reason="--movetime")
    if default_nodes is not None:
        return Budget(soft=None, hard=None, sims=max(1, default_nodes), min_sims=0,
                      early_stop=False, reason="--nodes")
    return Budget(soft=None, hard=None, sims=max(1, default_sims), min_sims=0,
                  early_stop=False, reason="--sims")


def parse_tc(text):
    """'60+0.6' -> (60.0, 0.6); '60' -> (60.0, 0.0). Used by the eval harness clock mode."""
    base, _, inc = str(text).partition("+")
    return float(base), float(inc or 0.0)
