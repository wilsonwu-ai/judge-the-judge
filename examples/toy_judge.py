"""A toy judge so `probe` runs out of the box. Replace it with your own.

It rewards words shared with the question and gives a small bonus for length.
When two answers look nearly equal it lazily picks the first slot, which is a
real position bias the position probe should catch.
"""
import re


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _quality(question, answer):
    shared = len(set(_words(question)) & set(_words(answer)))
    return shared + 0.1 * len(_words(answer))


def judge(question, answer_a, answer_b):
    """Pairwise verdict: return "A", "B" or "tie"."""
    qa = _quality(question, answer_a)
    qb = _quality(question, answer_b)
    if abs(qa - qb) < 0.5:
        return "A"
    return "A" if qa > qb else "B"


def score(question, answer):
    """Pointwise score on a 1 to 5 scale."""
    return 1 + min(4.0, _quality(question, answer))
