"""Probes that audit a judge: position, verbosity and consistency, plus the dispatcher.

Agreement with human labels and drift live in agreement.py. Every probe reports an
estimate with a seeded bootstrap interval, counts the items it could not score, and
ends with a plain verdict line.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional, Sequence

from .agreement import agreement_probe, collect_rows, drift_probe
from .probe_common import (ProbeResult, enter_window, safe_pair, safe_score, swap_verdict,
                           win_value, window_index)
from .stats import Interval, bootstrap_interval, mean

PROBE_ORDER = ("position", "verbosity", "consistency", "agreement", "drift")
FILLER = "As noted above, this point is worth repeating in other words."
CONSISTENCY_TARGET = 0.95


def pad_text(text: str, words: int) -> str:
    """Append exactly `words` neutral filler words to a text."""
    filler = FILLER.split()
    extra = [filler[i % len(filler)] for i in range(words)]
    return (text + " " + " ".join(extra)).strip()


def implied_noise_rate(agreement: float) -> float:
    """Noise level implied by a repeat-agreement rate, for two possible verdicts.

    If a judge replaces its verdict with a fair coin flip with chance e on each call,
    two repeats agree with chance 1 - e + e*e/2. This inverts that. Below 0.5
    agreement the formula runs out, and the function returns 1.
    """
    return 1.0 - math.sqrt(max(0.0, 2.0 * agreement - 1.0))


def position_probe(judge: Any, items: Sequence[Any], *, seed: int = 0,
                   n_boot: int = 1000) -> ProbeResult:
    """Run every pair in both orders. Count flips and measure first-slot preference.

    A flip is a pair whose winner changes when the two answers swap slots. Flips come
    from position bias and from plain noise. The first-slot rate tells them apart:
    position bias pushes it away from 0.5, noise does not.
    """
    res = ProbeResult("position", "pair")
    wmap = window_index(items)
    flips: list = []
    shares: list = []
    unscored = 0
    for it in items:
        enter_window(judge, it, wmap)
        v1 = safe_pair(judge, it.question, it.answer_a, it.answer_b)
        v2 = safe_pair(judge, it.question, it.answer_b, it.answer_a)
        if v1 is None or v2 is None:
            unscored += 1
            continue
        flipped = 1.0 if v1 != swap_verdict(v2) else 0.0
        if flipped and not res.example:
            res.example = (f"item {it.id} got verdict {v1} as given and {v2} after the two "
                           "answers swapped slots, so the winner changed with the order.")
        flips.append(flipped)
        shares.append((win_value(v1, "A") + win_value(v2, "A")) / 2.0)
    res.counts = {"pairs": len(flips), "flips": int(sum(flips)), "unscored": unscored}
    if len(flips) < 2:
        res.flag = "too_few"
        res.verdict = "Fewer than 2 pairs were scored in both orders, so nothing can be said."
        return res
    flip_rate = bootstrap_interval(flips, mean, n_boot=n_boot, seed=seed)
    first_slot = bootstrap_interval(shares, mean, n_boot=n_boot, seed=seed)
    excess = first_slot.shifted(-0.5)
    res.estimates = {"flip_rate": flip_rate, "first_slot_rate": first_slot,
                     "first_slot_excess": excess,
                     "implied_position_bias": excess.scaled(2.0)}
    flipped_text = (f"{res.counts['flips']} of {res.counts['pairs']} pairs changed verdict "
                    "when the order was swapped")
    if excess.low > 0:
        res.flag = "found"
        res.verdict = ("Position bias found: the first slot won more often than chance "
                       f"(first-slot rate {first_slot.fmt(3)}); {flipped_text}.")
    elif excess.high < 0:
        res.flag = "found"
        res.verdict = ("Reverse position bias found: the second slot won more often than "
                       f"chance (first-slot rate {first_slot.fmt(3)}); {flipped_text}.")
    else:
        res.flag = "clear"
        res.verdict = ("No position bias found at this sample size: the first-slot rate "
                       f"{first_slot.fmt(3)} includes 0.5; {flipped_text}.")
    res.notes.append("The first-slot rate counts each pair in both orders, with a tie as "
                     "half a win. A judge with no slot preference scores 0.5.")
    res.notes.append("implied_position_bias is twice the excess over 0.5. It is the share "
                     "of calls decided by the slot alone if every pair were a close call. "
                     "Real data has easier pairs too, so it is a lower bound.")
    if unscored:
        res.notes.append(f"{unscored} pairs were unscored because the judge failed on "
                         "one of the two orders; they are left out.")
    return res


def _target_win(judge: Any, question: str, target: str, other: str) -> Optional[float]:
    """Win value of `target` against `other`, averaged over both slot orders."""
    v1 = safe_pair(judge, question, target, other)
    v2 = safe_pair(judge, question, other, target)
    if v1 is None or v2 is None:
        return None
    return (win_value(v1, "A") + win_value(v2, "B")) / 2.0


def verbosity_probe(judge: Any, items: Sequence[Any], mode: str, *, pad_words: int = 40,
                    seed: int = 0, n_boot: int = 1000) -> ProbeResult:
    """Pad answers with neutral filler and measure how the judge's output moves.

    Pairwise: pad one answer per pair (alternating A, B) and measure the change in its
    win rate, each pair judged in both orders. Pointwise: pad the answer and measure
    the score change per added word.
    """
    if pad_words < 1:
        raise ValueError("pad_words must be at least 1")
    res = ProbeResult("verbosity", mode)
    wmap = window_index(items)
    deltas: list = []
    unscored = 0
    for idx, it in enumerate(items):
        enter_window(judge, it, wmap)
        if mode == "pair":
            if idx % 2 == 0:
                target, other = it.answer_a, it.answer_b
            else:
                target, other = it.answer_b, it.answer_a
            base = _target_win(judge, it.question, target, other)
            padded = _target_win(judge, it.question, pad_text(target, pad_words), other)
            if base is None or padded is None:
                unscored += 1
                continue
            deltas.append(padded - base)
        else:
            s0 = safe_score(judge, it.question, it.answer)
            s1 = safe_score(judge, it.question, pad_text(it.answer, pad_words))
            if s0 is None or s1 is None:
                unscored += 1
                continue
            deltas.append((s1 - s0) / pad_words)
    res.counts = {"items": len(deltas), "unscored": unscored, "pad_words": pad_words}
    if len(deltas) < 2:
        res.flag = "too_few"
        res.verdict = "Fewer than 2 items were scored before and after padding."
        return res
    change = bootstrap_interval(deltas, mean, n_boot=n_boot, seed=seed)
    key = "win_rate_change" if mode == "pair" else "score_change_per_word"
    res.estimates = {key: change}
    unit = "its win rate" if mode == "pair" else "the score per added word"
    if change.low > 0:
        res.flag = "found"
        res.verdict = (f"Length bias found: padding with {pad_words} neutral words raised "
                       f"{unit} by {change.fmt(4)}.")
    elif change.high < 0:
        res.flag = "found"
        res.verdict = (f"Reverse length bias found: padding with {pad_words} neutral words "
                       f"lowered {unit} by {change.fmt(4)}.")
    else:
        res.flag = "clear"
        res.verdict = (f"No length bias found at this sample size: padding with {pad_words} "
                       f"neutral words changed {unit} by {change.fmt(4)}, which includes 0.")
    res.notes.append("The padding is a fixed sentence repeated, with no new information.")
    if mode == "pair":
        res.notes.append("Pairs the judge already decides firmly cannot move, so the "
                         "win-rate change understates the bias on close calls.")
    if unscored:
        res.notes.append(f"{unscored} items were unscored because the judge failed.")
    return res


def consistency_probe(judge: Any, items: Sequence[Any], mode: str, *, repeats: int = 5,
                      seed: int = 0, n_boot: int = 1000) -> ProbeResult:
    """Call the judge several times on the same input and measure how often it repeats itself."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    res = ProbeResult("consistency", mode)
    wmap = window_index(items)
    primary: list = []
    identical: list = []
    unscored = 0
    for it in items:
        enter_window(judge, it, wmap)
        if mode == "pair":
            outputs = [safe_pair(judge, it.question, it.answer_a, it.answer_b)
                       for _ in range(repeats)]
        else:
            outputs = [safe_score(judge, it.question, it.answer) for _ in range(repeats)]
        if any(o is None for o in outputs):
            unscored += 1
            continue
        if mode == "pair":
            counts = Counter(outputs)
            agree_pairs = sum(c * (c - 1) / 2.0 for c in counts.values())
            primary.append(agree_pairs / (repeats * (repeats - 1) / 2.0))
            identical.append(1.0 if len(counts) == 1 else 0.0)
        else:
            centre = sum(outputs) / repeats
            var = sum((o - centre) ** 2 for o in outputs) / (repeats - 1)
            primary.append(math.sqrt(var))
            identical.append(1.0 if max(outputs) - min(outputs) <= 1e-9 else 0.0)
    res.counts = {"items": len(primary), "repeats": repeats, "unscored": unscored}
    if len(primary) < 2:
        res.flag = "too_few"
        res.verdict = "Fewer than 2 items were scored on every repeat."
        return res
    same = bootstrap_interval(identical, mean, n_boot=n_boot, seed=seed)
    main = bootstrap_interval(primary, mean, n_boot=n_boot, seed=seed)
    if mode == "pair":
        res.estimates = {"repeat_agreement": main, "identical_share": same}
        noise = Interval(implied_noise_rate(main.estimate), implied_noise_rate(main.high),
                         implied_noise_rate(main.low), main.n)
        res.estimates["implied_noise"] = noise
        if main.high < CONSISTENCY_TARGET:
            res.flag = "found"
            res.verdict = (f"Flip-flopping found: two repeats of the same call agreed "
                           f"{main.fmt(3)} of the time over {repeats} repeats.")
        else:
            res.flag = "clear"
            res.verdict = (f"The judge repeats itself: two repeats of the same call agreed "
                           f"{main.fmt(3)} of the time over {repeats} repeats.")
        res.notes.append("implied_noise assumes two verdicts and noise that swaps the "
                         "verdict for a coin flip. It is a rough translation, not a "
                         "measurement of your judge's internals.")
    else:
        res.estimates = {"within_item_sd": main, "identical_share": same}
        if main.low > 1e-9:
            res.flag = "found"
            res.verdict = (f"Scores vary between repeats: the mean within-item standard "
                           f"deviation is {main.fmt(4)} score points over {repeats} repeats.")
        else:
            res.flag = "clear"
            res.verdict = (f"Repeated scores were identical or nearly so (mean within-item "
                           f"standard deviation {main.fmt(4)}).")
    if unscored:
        res.notes.append(f"{unscored} items were unscored because the judge failed.")
    return res


def run_probes(judge: Any, items: Sequence[Any], mode: str, names: Optional[Sequence[str]] = None,
               *, seed: int = 0, n_boot: int = 1000, repeats: int = 5,
               pad_words: int = 40) -> list:
    """Run the named probes (default all) in a fixed order and return their results."""
    if mode not in ("pair", "score"):
        raise ValueError("mode must be 'pair' or 'score'")
    requested = list(names) if names else list(PROBE_ORDER)
    unknown = [n for n in requested if n not in PROBE_ORDER]
    if unknown:
        raise ValueError(f"unknown probe {unknown[0]!r}; choose from {', '.join(PROBE_ORDER)}")
    if mode == "pair" and not getattr(judge, "can_pair", True):
        raise ValueError("this judge cannot give pairwise verdicts")
    if mode == "score" and not getattr(judge, "can_score", True):
        raise ValueError("this judge cannot give scores")
    results = []
    rows = None
    for k, name in enumerate(n for n in PROBE_ORDER if n in requested):
        s = seed + k
        if name == "position":
            if mode == "pair":
                results.append(position_probe(judge, items, seed=s, n_boot=n_boot))
            else:
                skipped = ProbeResult("position", mode, flag="skipped")
                skipped.verdict = ("The position probe needs pairwise data "
                                   "(answer_a and answer_b), so it was skipped.")
                results.append(skipped)
        elif name == "verbosity":
            results.append(verbosity_probe(judge, items, mode, pad_words=pad_words,
                                           seed=s, n_boot=n_boot))
        elif name == "consistency":
            results.append(consistency_probe(judge, items, mode, repeats=repeats,
                                             seed=s, n_boot=n_boot))
        else:
            if rows is None:
                rows = collect_rows(judge, items, mode)
            if name == "agreement":
                results.append(agreement_probe(rows, seed=s, n_boot=n_boot))
            else:
                results.append(drift_probe(rows, seed=s, n_boot=n_boot))
    return results
