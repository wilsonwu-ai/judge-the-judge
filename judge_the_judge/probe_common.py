"""Shared pieces for the probes: the result record and safe judge calls."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .judges import JudgeFailure, normalize_verdict
from .stats import Interval

# flag values: found (a problem was detected), clear (nothing found), inconclusive,
# skipped (the probe does not apply), too_few (not enough scored items).
FLAGS = ("found", "clear", "inconclusive", "skipped", "too_few")


@dataclass
class ProbeResult:
    """What one probe reports: intervals, counts, a plain verdict line and notes."""

    name: str
    mode: str
    estimates: Dict[str, Interval] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    flag: str = "clear"
    verdict: str = ""
    notes: List[str] = field(default_factory=list)
    example: str = ""

    def to_dict(self) -> dict:
        """Plain dict with sorted keys, for JSON manifests."""
        return {"name": self.name, "mode": self.mode, "flag": self.flag,
                "verdict": self.verdict, "counts": dict(sorted(self.counts.items())),
                "estimates": {k: v.to_dict() for k, v in sorted(self.estimates.items())},
                "notes": list(self.notes), "example": self.example}


def swap_verdict(verdict: str) -> str:
    """Re-express a verdict given for swapped slots in terms of the original slots."""
    if verdict == "A":
        return "B"
    if verdict == "B":
        return "A"
    return verdict


def win_value(verdict: str, slot: str) -> float:
    """1 if the verdict picks the slot, 0.5 for a tie, else 0."""
    if verdict == slot:
        return 1.0
    return 0.5 if verdict == "tie" else 0.0


def window_sort_key(window: Any) -> tuple:
    """Order windows: integers by value first, then text labels alphabetically."""
    if isinstance(window, int):
        return (0, window, "")
    return (1, 0, str(window))


def window_index(items: Any) -> dict:
    """Map each window label to its rank, 0 for the earliest."""
    labels = sorted({it.window for it in items if it.window is not None},
                    key=window_sort_key)
    return {label: rank for rank, label in enumerate(labels)}


def enter_window(judge: Any, item: Any, wmap: dict) -> None:
    """Tell a window-aware judge which time window the next call belongs to."""
    setter = getattr(judge, "set_window", None)
    if callable(setter):
        if item.window is None:
            setter(0, None)
        else:
            setter(wmap.get(item.window, 0), item.window)


def safe_pair(judge: Any, question: str, answer_a: str, answer_b: str) -> Optional[str]:
    """One pairwise call. Returns the verdict, or None when the judge failed."""
    try:
        return normalize_verdict(judge.judge(question, answer_a, answer_b))
    except JudgeFailure:
        return None


def safe_score(judge: Any, question: str, answer: str) -> Optional[float]:
    """One pointwise call. Returns the score, or None when the judge failed."""
    try:
        raw = judge.score(question, answer)
    except JudgeFailure:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value
