"""Statistics helpers: percentile bootstrap intervals and Cohen's kappa.

Standard library only. Every random draw comes from random.Random(seed).
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

NAN = float("nan")


def _clean(value: float) -> Optional[float]:
    """Turn nan into None so JSON output stays valid."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@dataclass(frozen=True)
class Interval:
    """An estimate with a confidence interval and the number of items behind it."""

    estimate: float
    low: float
    high: float
    n: int

    @property
    def half_width(self) -> float:
        """Half of the interval's width."""
        return (self.high - self.low) / 2.0

    def covers(self, value: float) -> bool:
        """True when value lies inside the interval (false for nan intervals)."""
        return self.low <= value <= self.high

    def shifted(self, offset: float) -> "Interval":
        """Add a constant to the estimate and both ends."""
        return Interval(self.estimate + offset, self.low + offset, self.high + offset, self.n)

    def scaled(self, factor: float) -> "Interval":
        """Multiply the estimate and both ends by a constant (swaps ends if negative)."""
        a, b = self.low * factor, self.high * factor
        return Interval(self.estimate * factor, min(a, b), max(a, b), self.n)

    def fmt(self, digits: int = 3) -> str:
        """Text such as '0.412 [0.350, 0.470]', or 'n/a' when there is no data."""
        if math.isnan(self.estimate):
            return "n/a"
        return (f"{self.estimate:.{digits}f} "
                f"[{self.low:.{digits}f}, {self.high:.{digits}f}]")

    def to_dict(self) -> dict:
        """Plain dict for JSON output."""
        return {"estimate": _clean(self.estimate), "low": _clean(self.low),
                "high": _clean(self.high), "n": self.n}


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean of a non-empty sequence."""
    if len(values) == 0:
        raise ValueError("mean of an empty sequence")
    return sum(values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q between 0 and 1) of an already sorted list."""
    if len(sorted_values) == 0:
        raise ValueError("percentile of an empty sequence")
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    a, b = sorted_values[lo], sorted_values[hi]
    if a == b:
        return a
    return a + (b - a) * (pos - lo)


def _empty_interval(n: int) -> Interval:
    return Interval(NAN, NAN, NAN, n)


def bootstrap_interval(data: Sequence[Any], stat: Callable[[Sequence[Any]], float], *,
                       n_boot: int = 1000, seed: int = 0,
                       confidence: float = 0.95) -> Interval:
    """Percentile bootstrap interval for stat(data), resampling items with replacement."""
    items = list(data)
    n = len(items)
    if n == 0:
        return _empty_interval(0)
    estimate = stat(items)
    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        reps.append(stat(rng.choices(items, k=n)))
    reps.sort()
    tail = (1.0 - confidence) / 2.0
    return Interval(estimate, percentile(reps, tail), percentile(reps, 1.0 - tail), n)


def bootstrap_difference(data_a: Sequence[Any], data_b: Sequence[Any],
                         stat: Callable[[Sequence[Any]], float], *,
                         n_boot: int = 1000, seed: int = 0,
                         confidence: float = 0.95) -> Interval:
    """Bootstrap interval for stat(data_a) - stat(data_b) with the two samples independent."""
    a, b = list(data_a), list(data_b)
    if not a or not b:
        return _empty_interval(len(a) + len(b))
    estimate = stat(a) - stat(b)
    rng = random.Random(seed)
    reps = []
    for _ in range(n_boot):
        reps.append(stat(rng.choices(a, k=len(a))) - stat(rng.choices(b, k=len(b))))
    reps.sort()
    tail = (1.0 - confidence) / 2.0
    return Interval(estimate, percentile(reps, tail), percentile(reps, 1.0 - tail),
                    len(a) + len(b))


def cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Cohen's kappa: (observed - chance agreement) / (1 - chance agreement).

    If both raters use one single label throughout, kappa is undefined; this returns
    1.0 when they agree on every item and 0.0 otherwise.
    """
    n = len(rater_a)
    if n != len(rater_b):
        raise ValueError("raters must label the same number of items")
    if n == 0:
        raise ValueError("kappa needs at least one item")
    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    observed = sum(1 for x, y in zip(rater_a, rater_b) if x == y) / n
    chance = sum(counts_a[c] * counts_b[c] for c in counts_a) / (n * n)
    if chance >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - chance) / (1.0 - chance)


def weighted_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any],
                   categories: Optional[Sequence[Any]] = None,
                   weights: str = "quadratic") -> float:
    """Weighted kappa for ordered categories.

    categories lists the scale in order (default: the sorted values seen). Weights
    are 'linear' (distance) or 'quadratic' (squared distance), scaled to 0..1.
    """
    n = len(rater_a)
    if n != len(rater_b):
        raise ValueError("raters must label the same number of items")
    if n == 0:
        raise ValueError("kappa needs at least one item")
    if weights not in ("linear", "quadratic"):
        raise ValueError("weights must be 'linear' or 'quadratic'")
    cats = sorted(set(rater_a) | set(rater_b)) if categories is None else list(categories)
    k = len(cats)
    if k < 2:
        return 1.0
    pos = {c: i for i, c in enumerate(cats)}

    def weight(i: int, j: int) -> float:
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    joint = Counter(zip(rater_a, rater_b))
    rows = Counter(rater_a)
    cols = Counter(rater_b)
    observed = sum(weight(pos[x], pos[y]) * c for (x, y), c in joint.items()) / n
    expected = sum(weight(pos[x], pos[y]) * rows[x] * cols[y]
                   for x in rows for y in cols) / (n * n)
    if expected == 0.0:
        return 1.0 if observed == 0.0 else 0.0
    return 1.0 - observed / expected
