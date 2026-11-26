"""Agreement with human labels (Cohen's kappa) and drift across time windows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

from .judges import BaseJudge
from .probe_common import (ProbeResult, enter_window, safe_pair, safe_score,
                           window_index, window_sort_key)
from .stats import (Interval, bootstrap_difference, bootstrap_interval, cohens_kappa,
                    weighted_kappa)

KAPPA_TARGET = 0.6
MIN_WINDOW_ITEMS = 10


@dataclass
class AgreementRows:
    """Judge output paired with human labels: (window, human, predicted) per item."""

    mode: str
    rows: List[tuple] = field(default_factory=list)
    categories: Optional[List[int]] = None
    unscored: int = 0
    items_total: int = 0


def collect_rows(judge: Any, items: Any, mode: str) -> AgreementRows:
    """Run the judge once per human-labelled item, in the order given in the file.

    Pairwise rows hold verdicts. Pointwise rows hold scores rounded to whole numbers,
    with human scores rounded the same way, on an ordinal scale with no gaps.
    """
    wmap = window_index(items)
    out = AgreementRows(mode=mode, items_total=len(items))
    for it in items:
        enter_window(judge, it, wmap)
        if mode == "pair":
            if it.human is None:
                continue
            predicted = safe_pair(judge, it.question, it.answer_a, it.answer_b)
            human = it.human
        else:
            if it.human_score is None:
                continue
            raw = safe_score(judge, it.question, it.answer)
            predicted = None if raw is None else int(round(raw))
            human = int(round(it.human_score))
        if predicted is None:
            out.unscored += 1
            continue
        out.rows.append((it.window, human, predicted))
    if mode == "score" and out.rows:
        values = [r[1] for r in out.rows] + [r[2] for r in out.rows]
        low, high = min(values), max(values)
        if high - low > 1000:
            raise ValueError("score range is too wide for an ordinal kappa; "
                             "rescale scores to a small whole-number scale")
        out.categories = list(range(low, high + 1))
    return out


def _kappa_stat(mode: str, categories: Optional[List[int]]):
    def stat(pairs: Any) -> float:
        human = [p[0] for p in pairs]
        predicted = [p[1] for p in pairs]
        if mode == "pair":
            return cohens_kappa(human, predicted)
        return weighted_kappa(human, predicted, categories, "quadratic")
    return stat


def _band(kappa: float) -> str:
    if kappa < 0.2:
        return "slight"
    if kappa < 0.4:
        return "fair"
    if kappa < 0.6:
        return "moderate"
    if kappa < 0.8:
        return "substantial"
    return "almost perfect"


def agreement_probe(data: AgreementRows, *, seed: int = 0, n_boot: int = 1000) -> ProbeResult:
    """Kappa between the judge and human labels, with a seeded bootstrap interval.

    Pairwise data uses Cohen's kappa. Pointwise data uses quadratic-weighted kappa.
    """
    res = ProbeResult("agreement", data.mode)
    res.counts = {"labelled_scored": len(data.rows), "unscored": data.unscored,
                  "items": data.items_total}
    if not data.rows and data.unscored == 0:
        res.flag = "skipped"
        res.verdict = "No human labels in the data, so agreement cannot be measured."
        return res
    if len(data.rows) < 2:
        res.flag = "too_few"
        res.verdict = "Fewer than 2 labelled items were scored, so kappa is not meaningful."
        return res
    pairs = [(r[1], r[2]) for r in data.rows]
    stat = _kappa_stat(data.mode, data.categories)
    kappa = bootstrap_interval(pairs, stat, n_boot=n_boot, seed=seed)
    exact = bootstrap_interval([1.0 if h == p else 0.0 for h, p in pairs],
                               lambda s: sum(s) / len(s), n_boot=n_boot, seed=seed)
    key = "kappa" if data.mode == "pair" else "weighted_kappa"
    res.estimates = {key: kappa, "raw_agreement": exact}
    name = "kappa" if data.mode == "pair" else "weighted kappa"
    res.verdict = (f"Agreement with human labels: {name} {kappa.fmt(3)} on {len(pairs)} "
                   f"labelled items ({_band(kappa.estimate)}).")
    if kappa.low >= KAPPA_TARGET:
        res.flag = "clear"
    elif kappa.high < KAPPA_TARGET:
        res.flag = "found"
        res.verdict += f" The whole interval is below {KAPPA_TARGET}."
    else:
        res.flag = "inconclusive"
        res.verdict += f" The interval straddles {KAPPA_TARGET}, so more labels are needed."
    res.notes.append(
        f"Kappa describes the judge only if the {len(pairs)} human-labelled items were "
        "drawn at random from the items you care about. If they were picked because they "
        "were hard, borderline or high scoring, the number is biased, and adding more "
        "such labels does not remove the bias.")
    if data.mode == "pair":
        res.notes.append("Each item was judged once, in the order it appears in the file.")
    else:
        res.notes.append("Scores and human scores were rounded to whole numbers.")
    if data.unscored:
        res.notes.append(f"{data.unscored} labelled items were unscored because the judge "
                         "failed on them; they are left out of kappa.")
    res.notes.append("Run labels-needed to see how many labels a narrower interval takes.")
    return res


def drift_probe(data: AgreementRows, *, seed: int = 0, n_boot: int = 1000) -> ProbeResult:
    """Kappa per time window, and whether the first-to-last change exceeds its interval."""
    res = ProbeResult("drift", data.mode)
    by_window: dict = {}
    for window, human, predicted in data.rows:
        if window is not None:
            by_window.setdefault(window, []).append((human, predicted))
    labels = sorted(by_window, key=window_sort_key)
    usable = [w for w in labels if len(by_window[w]) >= MIN_WINDOW_ITEMS]
    res.counts = {"windows": len(labels), "usable_windows": len(usable),
                  "unscored": data.unscored}
    if len(usable) < 2:
        res.flag = "too_few"
        res.verdict = ("Drift needs at least two windows with "
                       f"{MIN_WINDOW_ITEMS} or more labelled items each; found "
                       f"{len(usable)}.")
        return res
    stat = _kappa_stat(data.mode, data.categories)
    for w in usable:
        res.estimates[f"kappa_window_{w}"] = bootstrap_interval(
            by_window[w], stat, n_boot=n_boot, seed=seed)
    first, last = usable[0], usable[-1]
    change = bootstrap_difference(by_window[last], by_window[first], stat,
                                  n_boot=n_boot, seed=seed)
    res.estimates["change_last_vs_first"] = change
    first_k = res.estimates[f"kappa_window_{first}"].estimate
    last_k = res.estimates[f"kappa_window_{last}"].estimate
    if change.high < 0 or change.low > 0:
        res.flag = "found"
        direction = "fell" if change.estimate < 0 else "rose"
        res.verdict = (f"Drift found: agreement {direction} from {first_k:.3f} in window "
                       f"{first} to {last_k:.3f} in window {last} (change {change.fmt(3)}).")
    else:
        res.flag = "clear"
        res.verdict = (f"No drift found: the change from window {first} to window {last} "
                       f"is {change.fmt(3)}, which includes 0.")
    res.notes.append("Windows come from the window field of your data. Each window is a "
                     "separate sample, so small windows give wide intervals.")
    skipped = [w for w in labels if w not in usable]
    if skipped:
        res.notes.append("Windows left out for having fewer than "
                         f"{MIN_WINDOW_ITEMS} labelled items: "
                         + ", ".join(str(w) for w in skipped) + ".")
    return res
