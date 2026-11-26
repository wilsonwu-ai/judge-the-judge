"""Judge interfaces and a simulated judge with planted, documented biases.

A judge gives a pairwise verdict, judge(question, answer_a, answer_b) -> "A" | "B" | "tie",
or a pointwise score, score(question, answer) -> float. Your own judge plugs in
through judge_the_judge.adapters; the simulated judge here exists so that every probe
can be shown to find a bias whose size is known.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Optional, Protocol, runtime_checkable

VERDICTS = ("A", "B", "tie")
FACT_PREFIX = "fact_"


class JudgeFailure(Exception):
    """A judge call failed (timeout, crash, bad output). Probes count these as unscored."""


class UnsupportedMode(TypeError):
    """The judge cannot do the asked mode (for example, pairwise from a score-only judge)."""


def normalize_verdict(raw: Any) -> str:
    """Return 'A', 'B' or 'tie' for a verdict string, or raise JudgeFailure."""
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "a":
            return "A"
        if low == "b":
            return "B"
        if low == "tie":
            return "tie"
    raise JudgeFailure(f"verdict must be A, B or tie, got {raw!r}")


@runtime_checkable
class Judge(Protocol):
    """What a probe needs from a judge."""

    def judge(self, question: str, answer_a: str, answer_b: str) -> str:
        """Pairwise verdict: 'A', 'B' or 'tie'."""
        ...

    def score(self, question: str, answer: str) -> float:
        """Pointwise score for one answer."""
        ...


class BaseJudge:
    """Base class with the optional time-window hook and capability flags."""

    can_pair = True
    can_score = True
    window_index = 0
    window_label: Any = None

    def set_window(self, index: int, label: Any = None) -> None:
        """Called by probes before each item: the item's window rank (0 is the earliest)."""
        self.window_index = index
        self.window_label = label

    def judge(self, question: str, answer_a: str, answer_b: str) -> str:
        """Pairwise verdict; subclasses override."""
        raise UnsupportedMode("this judge has no pairwise mode")

    def score(self, question: str, answer: str) -> float:
        """Pointwise score; subclasses override."""
        raise UnsupportedMode("this judge has no pointwise mode")


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


class SimulatedJudge(BaseJudge):
    """A judge with biases planted at known sizes. Everything is seeded.

    An answer's true quality is the number of whitespace-separated tokens that start
    with 'fact_'. Everything else is filler. Parameters:

    signal           How much one unit of quality moves the judge's internal score.
    position_bias    Chance of picking the first slot (A) when the two answers are
                     close, meaning their quality differs by close_margin or less.
                     The draw is fixed by the exact input (question, answer_a, answer_b),
                     so repeating the same call gives the same habit; swapping the order
                     is a new input and gets an independent draw.
    verbosity_bias   Score bonus per word of length, for both modes.
    noise            Chance that a pairwise verdict is replaced by a fair coin flip
                     between A and B. Fresh draw on every call.
    drift            Grows with the item's time window. Pairwise: in window w, with
                     chance min(1, drift * w) the judge answers A whatever the content.
                     Pointwise: the score rises by 10 * drift * w.
    score_noise_sd   Standard deviation of Gaussian noise on pointwise scores.
    close_margin     Largest quality difference that counts as close.
    seed             Seeds both the noise draws and the per-input position habit.
    """

    def __init__(self, *, signal: float = 1.0, position_bias: float = 0.0,
                 verbosity_bias: float = 0.0, noise: float = 0.0, drift: float = 0.0,
                 score_noise_sd: float = 0.5, close_margin: int = 2, seed: int = 0) -> None:
        _check_probability("position_bias", position_bias)
        _check_probability("noise", noise)
        if signal < 0:
            raise ValueError("signal must not be negative")
        if drift < 0:
            raise ValueError("drift must not be negative")
        if score_noise_sd < 0:
            raise ValueError("score_noise_sd must not be negative")
        if close_margin < 0:
            raise ValueError("close_margin must not be negative")
        self.signal = float(signal)
        self.position_bias = float(position_bias)
        self.verbosity_bias = float(verbosity_bias)
        self.noise = float(noise)
        self.drift = float(drift)
        self.score_noise_sd = float(score_noise_sd)
        self.close_margin = int(close_margin)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)

    @staticmethod
    def quality_of(text: str) -> int:
        """True quality of an answer: how many 'fact_' tokens it holds."""
        return sum(1 for word in text.split() if word.startswith(FACT_PREFIX))

    def _unit(self, tag: str, *parts: str) -> float:
        """A repeatable uniform number in [0, 1) derived from the seed and the inputs."""
        raw = "\x1f".join((str(self.seed), tag) + parts).encode("utf-8")
        return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / 2.0 ** 64

    def habit(self) -> float:
        """Chance of answering A regardless of content in the current window."""
        return min(1.0, self.drift * self.window_index)

    def judge(self, question: str, answer_a: str, answer_b: str) -> str:
        """Pairwise verdict with the planted biases applied."""
        qa = self.quality_of(answer_a)
        qb = self.quality_of(answer_b)
        sa = self.signal * qa + self.verbosity_bias * len(answer_a.split())
        sb = self.signal * qb + self.verbosity_bias * len(answer_b.split())
        verdict = "A" if sa > sb else ("B" if sb > sa else "tie")
        if self._unit("drift", question, answer_a, answer_b) < self.habit():
            verdict = "A"
        elif (abs(qa - qb) <= self.close_margin
              and self._unit("slot", question, answer_a, answer_b) < self.position_bias):
            verdict = "A"
        if self.noise > 0.0 and self.rng.random() < self.noise:
            verdict = "A" if self.rng.random() < 0.5 else "B"
        return verdict

    def score(self, question: str, answer: str) -> float:
        """Pointwise score with verbosity bonus, drift offset and Gaussian noise."""
        value = self.signal * self.quality_of(answer)
        value += self.verbosity_bias * len(answer.split())
        value += 10.0 * self.drift * self.window_index
        if self.score_noise_sd > 0.0:
            value += self.rng.gauss(0.0, self.score_noise_sd)
        return value


def describe(judge: Optional[SimulatedJudge]) -> dict:
    """The planted parameters of a simulated judge, for reports and manifests."""
    if judge is None:
        return {}
    return {"signal": judge.signal, "position_bias": judge.position_bias,
            "verbosity_bias": judge.verbosity_bias, "noise": judge.noise,
            "drift": judge.drift, "score_noise_sd": judge.score_noise_sd,
            "close_margin": judge.close_margin, "judge_seed": judge.seed}
