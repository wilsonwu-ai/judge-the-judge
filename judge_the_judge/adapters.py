"""Plug a real judge in: as a Python callable or as an external command.

No API client ships in this package. If your judge calls a hosted model, that call
lives in your own function or script.

Callable: 'module:function' or 'path/to/file.py:function'. The function takes
(question, answer_a, answer_b) and returns "A", "B" or "tie" (pairwise mode), or takes
(question, answer) and returns a number (score mode).

Command: a program that reads ONE JSON object on stdin and prints ONE JSON value on
stdout. Items always travel as JSON, so quotes and newlines in the text cannot break
out of their field.
  pairwise in:  {"mode": "pair", "question": ..., "answer_a": ..., "answer_b": ...,
                 "window": ..., "window_index": ...}
  pairwise out: {"verdict": "A"}   (a bare "A" also works)
  score in:     {"mode": "score", "question": ..., "answer": ..., "window": ...,
                 "window_index": ...}
  score out:    {"score": 4.5}     (a bare number also works)
A timeout, a non-zero exit or unreadable output raises JudgeFailure. Probes count those
items as unscored and report the count.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
from typing import Any, Callable, Optional, Sequence

from .judges import BaseJudge, JudgeFailure, UnsupportedMode, normalize_verdict


def _to_float(raw: Any) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise JudgeFailure(f"score must be a number, got {raw!r}") from exc
    if not math.isfinite(value):
        raise JudgeFailure("score must be a finite number")
    return value


class CallableJudge(BaseJudge):
    """Wrap a Python function as a judge. mode is 'pair' or 'score'."""

    def __init__(self, fn: Callable[..., Any], mode: str = "pair") -> None:
        if mode not in ("pair", "score"):
            raise ValueError("mode must be 'pair' or 'score'")
        self.fn = fn
        self.mode = mode
        self.can_pair = mode == "pair"
        self.can_score = mode == "score"

    def judge(self, question: str, answer_a: str, answer_b: str) -> str:
        """Call the function pairwise and normalise its verdict."""
        if not self.can_pair:
            raise UnsupportedMode("this adapter was built for pointwise scores")
        try:
            raw = self.fn(question, answer_a, answer_b)
        except Exception as exc:
            raise JudgeFailure(f"judge function raised {type(exc).__name__}: {exc}") from exc
        return normalize_verdict(raw)

    def score(self, question: str, answer: str) -> float:
        """Call the function pointwise and return a finite float."""
        if not self.can_score:
            raise UnsupportedMode("this adapter was built for pairwise verdicts")
        try:
            raw = self.fn(question, answer)
        except Exception as exc:
            raise JudgeFailure(f"judge function raised {type(exc).__name__}: {exc}") from exc
        return _to_float(raw)


class CommandJudge(BaseJudge):
    """Run an external command once per call. See the module docstring for the contract."""

    def __init__(self, argv: Sequence[str], mode: str = "pair", timeout: float = 30.0) -> None:
        if not argv:
            raise ValueError("the command is empty")
        if mode not in ("pair", "score"):
            raise ValueError("mode must be 'pair' or 'score'")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.argv = list(argv)
        self.mode = mode
        self.timeout = float(timeout)
        self.can_pair = mode == "pair"
        self.can_score = mode == "score"

    def _call(self, payload: dict) -> Any:
        payload = dict(payload, window=self.window_label, window_index=self.window_index)
        try:
            done = subprocess.run(self.argv, input=json.dumps(payload), capture_output=True,
                                  text=True, timeout=self.timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise JudgeFailure(f"timed out after {self.timeout} seconds") from exc
        except OSError as exc:
            raise JudgeFailure(f"could not run the command: {exc}") from exc
        if done.returncode != 0:
            raise JudgeFailure(f"command exited with status {done.returncode}")
        try:
            return json.loads(done.stdout)
        except ValueError as exc:
            raise JudgeFailure("command did not print valid JSON") from exc

    def judge(self, question: str, answer_a: str, answer_b: str) -> str:
        """Ask the command for a pairwise verdict."""
        if not self.can_pair:
            raise UnsupportedMode("this adapter was built for pointwise scores")
        parsed = self._call({"mode": "pair", "question": question,
                             "answer_a": answer_a, "answer_b": answer_b})
        return normalize_verdict(parsed.get("verdict") if isinstance(parsed, dict) else parsed)

    def score(self, question: str, answer: str) -> float:
        """Ask the command for a score."""
        if not self.can_score:
            raise UnsupportedMode("this adapter was built for pairwise verdicts")
        parsed = self._call({"mode": "score", "question": question, "answer": answer})
        return _to_float(parsed.get("score") if isinstance(parsed, dict) else parsed)


def load_callable(spec: str) -> Callable[..., Any]:
    """Resolve 'module:function' or 'path/to/file.py:function' to a callable."""
    module_part, sep, func_name = spec.rpartition(":")
    if not sep or not module_part or not func_name:
        raise ValueError("a judge spec looks like module:function or path/to/file.py:function")
    if module_part.endswith(".py") or os.sep in module_part or "/" in module_part:
        path = os.path.abspath(module_part)
        if not os.path.isfile(path):
            raise ValueError(f"no such file: {module_part}")
        module_name = "_jtj_user_judge"
        mod_spec = importlib.util.spec_from_file_location(module_name, path)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"cannot load {module_part} as a Python file")
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[module_name] = module
        mod_spec.loader.exec_module(module)
    else:
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        module = importlib.import_module(module_part)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise ValueError(f"{module_part} has no callable named {func_name}")
    return fn


def build_judge(*, spec: Optional[str] = None, command: Optional[str] = None,
                mode: str = "pair", timeout: float = 30.0) -> BaseJudge:
    """Build a judge from exactly one of a callable spec or a command line string."""
    if bool(spec) == bool(command):
        raise ValueError("give exactly one of a judge function and a judge command")
    if spec:
        return CallableJudge(load_callable(spec), mode)
    return CommandJudge(shlex.split(command or ""), mode, timeout)
