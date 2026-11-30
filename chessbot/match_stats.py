"""Pure math for the evaluation harness: Elo estimate + CI and SPRT.
No torch / engine dependencies. Outcomes are from the perspective of engine A.

Draw model: trinomial with a draw-elo parameter estimated from the observed
draw rate (the standard approximation used by simple SPRT harnesses). The old
model used the logistic *expected score* as P(win), which forces P(draw)=0 and
makes the first draw decide the test. Do not reintroduce that.
"""
import math
from dataclasses import dataclass


def expected_score(elo: float) -> float:
    """Expected score (win + half draw) at Elo difference `elo`. NOT P(win)."""
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


# kept for backwards compatibility; these are score helpers, not W/L probs
def win_prob(elo: float) -> float:
    return expected_score(elo)


def loss_prob(elo: float) -> float:
    return expected_score(-elo)


def estimate_drawelo(wins: int, draws: int, losses: int) -> float:
    n = wins + draws + losses
    pd = (draws / n) if n else 0.3
    pd = min(max(pd, 0.02), 0.95)
    return 400.0 * math.log10((1.0 + pd) / (1.0 - pd))


def outcome_probs(elo: float, drawelo: float) -> tuple[float, float, float]:
    pw = 1.0 / (1.0 + 10.0 ** ((drawelo - elo) / 400.0))
    pl = 1.0 / (1.0 + 10.0 ** ((drawelo + elo) / 400.0))
    pd = max(1e-12, 1.0 - pw - pl)
    return pw, pd, pl


def elo_from_score(score: float) -> float:
    score = min(max(score, 1e-9), 1 - 1e-9)
    return -400.0 * math.log10(1.0 / score - 1.0)


@dataclass
class Result:
    games: int
    wins: int
    draws: int
    losses: int
    score: float
    elo: float
    elo_lo: float
    elo_hi: float

    @property
    def wdl(self):
        return (self.wins, self.draws, self.losses)

    @property
    def elo_err(self):
        return (self.elo_hi - self.elo_lo) / 2.0


def elo_ci_from_score(wins, draws, losses, spread: float = 1.96):
    n = wins + draws + losses
    if n == 0:
        return (0.0, 0.0)
    s = (wins + 0.5 * draws) / n
    var = (wins + 0.25 * draws) / n - s * s
    se = math.sqrt(max(var, 1e-12) / n)
    lo = elo_from_score(min(max(s - spread * se, 1e-9), 1 - 1e-9))
    hi = elo_from_score(min(max(s + spread * se, 1e-9), 1 - 1e-9))
    return (min(lo, hi), max(lo, hi))


def evaluate(wins, draws, losses, opp_elo=None) -> Result:
    n = wins + draws + losses
    if n == 0:
        return Result(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    score = (wins + 0.5 * draws) / n
    diff = elo_from_score(score)
    lo, hi = elo_ci_from_score(wins, draws, losses)
    if opp_elo is not None:
        return Result(n, wins, draws, losses, score, opp_elo + diff, opp_elo + lo, opp_elo + hi)
    return Result(n, wins, draws, losses, score, diff, lo, hi)


@dataclass
class Sprt:
    elo0: float
    elo1: float
    alpha: float
    beta: float
    llr: float
    decision: str
    games: int = 0
    drawelo: float = 100.0

    @property
    def bounds(self):
        return (math.log(self.beta / (1.0 - self.alpha)),
                math.log((1.0 - self.beta) / self.alpha))


def sprt_status(wins, draws, losses, elo0, elo1, alpha=0.05, beta=0.05) -> Sprt:
    de = estimate_drawelo(wins, draws, losses)
    p0 = outcome_probs(elo0, de)
    p1 = outcome_probs(elo1, de)
    llr = sum(c * math.log(max(b, 1e-12) / max(a, 1e-12))
              for c, a, b in zip((wins, draws, losses), p0, p1))
    lo, hi = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
    decision = "H1" if llr >= hi else ("H0" if llr <= lo else "continue")
    return Sprt(elo0, elo1, alpha, beta, llr, decision, wins + draws + losses, de)


def sprt_run(results, elo0, elo1, alpha=0.05, beta=0.05) -> Sprt:
    w = results.count("W"); d = results.count("D"); l = results.count("L")
    return sprt_status(w, d, l, elo0, elo1, alpha, beta)
