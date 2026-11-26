"""Load and write JSONL items, and generate seeded synthetic items with known truth.

Pairwise item:   id, question, answer_a, answer_b, optional human ("A", "B" or "tie"),
                 optional window, optional attribute.
Pointwise item:  id, question, answer, optional human_score, optional window,
                 optional attribute.

A window is a time bucket (an integer such as a week number, or a text label).
The attribute names what the judge was asked to score, such as "correctness".
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence, Union

FILLER_WORDS = ("indeed", "overall", "further", "moreover", "thus", "hence",
                "simply", "clearly", "also", "then", "notably", "again")
_LABELS = {"a": "A", "b": "B", "tie": "tie"}


@dataclass(frozen=True)
class PairItem:
    """One pairwise item."""

    id: str
    question: str
    answer_a: str
    answer_b: str
    human: Optional[str] = None
    window: Union[int, str, None] = None
    attribute: Optional[str] = None


@dataclass(frozen=True)
class ScoreItem:
    """One pointwise item."""

    id: str
    question: str
    answer: str
    human_score: Optional[float] = None
    window: Union[int, str, None] = None
    attribute: Optional[str] = None


def _read_jsonl(path: str) -> list:
    records = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise ValueError(f"line {number}: each line must be a JSON object")
            records.append((number, record))
    return records


def _label(value: Any, number: int) -> Optional[str]:
    if value is None:
        return None
    low = str(value).strip().lower()
    if low not in _LABELS:
        raise ValueError(f"line {number}: human label must be A, B or tie, got {value!r}")
    return _LABELS[low]


def _window(value: Any, number: int) -> Union[int, str, None]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"line {number}: window must be an integer or text")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text
    raise ValueError(f"line {number}: window must be an integer or text")


def _need(record: dict, key: str, number: int) -> Any:
    if key not in record:
        raise ValueError(f"line {number}: missing field {key!r}")
    return record[key]


def _parse_pair(number: int, record: dict) -> PairItem:
    return PairItem(
        id=str(record.get("id", f"line{number}")),
        question=str(record.get("question", "")),
        answer_a=str(_need(record, "answer_a", number)),
        answer_b=str(_need(record, "answer_b", number)),
        human=_label(record.get("human"), number),
        window=_window(record.get("window"), number),
        attribute=record.get("attribute"))


def _parse_score(number: int, record: dict) -> ScoreItem:
    human = record.get("human_score")
    if human is not None:
        try:
            human = float(human)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: human_score must be a number") from exc
    return ScoreItem(
        id=str(record.get("id", f"line{number}")),
        question=str(record.get("question", "")),
        answer=str(_need(record, "answer", number)),
        human_score=human,
        window=_window(record.get("window"), number),
        attribute=record.get("attribute"))


def load_pairs(path: str) -> list:
    """Load a pairwise JSONL file."""
    return [_parse_pair(n, r) for n, r in _read_jsonl(path)]


def load_scores(path: str) -> list:
    """Load a pointwise JSONL file."""
    return [_parse_score(n, r) for n, r in _read_jsonl(path)]


def load_items(path: str) -> tuple:
    """Load a JSONL file and detect its kind. Returns ('pair' | 'score', items)."""
    records = _read_jsonl(path)
    if not records:
        raise ValueError("the data file has no items")
    first = records[0][1]
    if "answer_a" in first:
        return "pair", [_parse_pair(n, r) for n, r in records]
    if "answer" in first:
        return "score", [_parse_score(n, r) for n, r in records]
    raise ValueError("the first item has neither 'answer_a' nor 'answer'")


def write_jsonl(path: str, items: Sequence[Any]) -> int:
    """Write items as JSONL (None fields dropped, keys sorted). Returns the count."""
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            record = {k: v for k, v in asdict(item).items() if v is not None}
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return len(items)


def _answer_text(rng: random.Random, facts: int, filler: int, tag: str) -> str:
    tokens = [f"fact_{tag}_{k}" for k in range(facts)]
    tokens += [rng.choice(FILLER_WORDS) for _ in range(filler)]
    rng.shuffle(tokens)
    return " ".join(tokens)


def make_pairs(n: int, seed: int = 0, *, windows: int = 1, close_fraction: float = 0.5,
               human_noise: float = 0.1, close_margin: int = 2,
               max_quality: int = 10) -> list:
    """Seeded synthetic pairs with a known better answer.

    The better answer holds more 'fact_' tokens. A share close_fraction of the pairs
    differ by only 1..close_margin facts (hard, close calls); the rest differ by
    close_margin+1 .. close_margin+6. Length is random and independent of quality.
    The human label is the truth, flipped with chance human_noise. Windows are
    contiguous blocks, numbered from 0.
    """
    if windows < 1:
        raise ValueError("windows must be at least 1")
    if close_margin < 1:
        raise ValueError("close_margin must be at least 1")
    if not 0.0 <= close_fraction <= 1.0 or not 0.0 <= human_noise <= 1.0:
        raise ValueError("close_fraction and human_noise must be between 0 and 1")
    rng = random.Random(seed)
    items = []
    for i in range(n):
        if rng.random() < close_fraction:
            gap = rng.randint(1, close_margin)
        else:
            gap = rng.randint(close_margin + 1, close_margin + 6)
        low = rng.randint(0, max_quality)
        high = low + gap
        a_better = rng.random() < 0.5
        qa, qb = (high, low) if a_better else (low, high)
        answer_a = _answer_text(rng, qa, rng.randint(2, 40), f"{i}a")
        answer_b = _answer_text(rng, qb, rng.randint(2, 40), f"{i}b")
        truth = "A" if a_better else "B"
        human = truth
        if rng.random() < human_noise:
            human = "B" if truth == "A" else "A"
        items.append(PairItem(id=f"p{i:04d}", question=f"Question {i}: explain topic {i % 17}.",
                              answer_a=answer_a, answer_b=answer_b, human=human,
                              window=i * windows // n, attribute="correctness"))
    return items


def make_scores(n: int, seed: int = 0, *, windows: int = 1, human_noise: float = 0.1,
                max_quality: int = 10) -> list:
    """Seeded synthetic pointwise items. The true score is the number of 'fact_' tokens.

    The human score is the truth, moved by one point with chance human_noise.
    """
    if windows < 1:
        raise ValueError("windows must be at least 1")
    if not 0.0 <= human_noise <= 1.0:
        raise ValueError("human_noise must be between 0 and 1")
    rng = random.Random(seed)
    items = []
    for i in range(n):
        quality = rng.randint(0, max_quality)
        answer = _answer_text(rng, quality, rng.randint(2, 40), f"{i}s")
        human = quality
        if rng.random() < human_noise:
            human = max(0, quality + rng.choice((-1, 1)))
        items.append(ScoreItem(id=f"s{i:04d}", question=f"Question {i}: explain topic {i % 17}.",
                               answer=answer, human_score=float(human),
                               window=i * windows // n, attribute="correctness"))
    return items
