"""How many human labels do you need for a kappa interval of a chosen half-width?

A seeded simulation. Two raters label n items into k equally likely categories and
agree to the degree implied by a chosen true kappa. Repeating the labelling many times
shows how far the measured kappa wanders; the half-width is half the span of the
middle 95% of those measured kappas.

Assumption: balanced categories. Skewed classes make kappa noisier, so treat the
answer as a floor.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List

from .stats import percentile


@dataclass(frozen=True)
class LabelsNeeded:
    """Result of one labels-needed search."""

    half_width: float
    labels: int
    achieved_half_width: float
    kappa_low: float
    kappa_high: float
    met: bool
    kappa: float
    categories: int
    reps: int
    seed: int


def simulate_kappas(n: int, kappa: float, categories: int, reps: int, seed: int) -> List[float]:
    """Sorted measured kappas from reps simulated labelling rounds of n items."""
    if n < 2 or reps < 1:
        raise ValueError("need n >= 2 and reps >= 1")
    if categories < 2:
        raise ValueError("categories must be at least 2")
    if not 0.0 <= kappa < 1.0:
        raise ValueError("kappa must be at least 0 and below 1")
    k = categories
    agree_chance = 1.0 / k + kappa * (1.0 - 1.0 / k)
    rng = random.Random(seed * 1_000_003 + n)
    out = []
    for _ in range(reps):
        human = [0] * k
        judge = [0] * k
        agreed = 0
        for _ in range(n):
            h = int(rng.random() * k)
            if rng.random() < agree_chance:
                j = h
                agreed += 1
            else:
                j = (h + 1 + int(rng.random() * (k - 1))) % k
            human[h] += 1
            judge[j] += 1
        chance = sum(human[c] * judge[c] for c in range(k)) / (n * n)
        observed = agreed / n
        out.append((observed - chance) / (1.0 - chance) if chance < 1.0 else 1.0)
    out.sort()
    return out


def _half_width(sorted_kappas: List[float]) -> float:
    return (percentile(sorted_kappas, 0.975) - percentile(sorted_kappas, 0.025)) / 2.0


def labels_needed(half_width: float, *, kappa: float = 0.6, categories: int = 2,
                  reps: int = 300, seed: int = 0, max_labels: int = 20000) -> LabelsNeeded:
    """A label count whose simulated kappa interval meets the wanted half-width (enough, not always the smallest).

    Starts from a pilot at 200 labels, scales by the 1/sqrt(n) rule, then verifies by
    simulation and adds labels (10% at a time) until the target is met.
    """
    if half_width <= 0:
        raise ValueError("half_width must be positive")
    pilot = 200
    pilot_hw = _half_width(simulate_kappas(pilot, kappa, categories, reps, seed))
    n = max(10, int(math.ceil(pilot * (pilot_hw / half_width) ** 2)))
    n = min(n, max_labels)
    kappas = simulate_kappas(n, kappa, categories, reps, seed)
    hw = _half_width(kappas)
    for _ in range(15):
        if hw <= half_width or n >= max_labels:
            break
        n = min(max_labels, int(math.ceil(n * 1.1)) + 1)
        kappas = simulate_kappas(n, kappa, categories, reps, seed)
        hw = _half_width(kappas)
    return LabelsNeeded(half_width=half_width, labels=n, achieved_half_width=hw,
                        kappa_low=percentile(kappas, 0.025),
                        kappa_high=percentile(kappas, 0.975), met=hw <= half_width,
                        kappa=kappa, categories=categories, reps=reps, seed=seed)
