"""judge-the-judge: test your LLM judge for bias and drift before you trust its scores."""
__version__ = "0.1.0"

from .adapters import CallableJudge, CommandJudge, build_judge, load_callable
from .data import (PairItem, ScoreItem, load_items, load_pairs, load_scores, make_pairs,
                   make_scores, write_jsonl)
from .judges import BaseJudge, Judge, JudgeFailure, SimulatedJudge, normalize_verdict
from .probes import PROBE_ORDER, run_probes
from .report import render_report, to_manifest
from .sample_size import labels_needed
from .stats import (Interval, bootstrap_difference, bootstrap_interval, cohens_kappa,
                    weighted_kappa)

__all__ = [
    "__version__", "CallableJudge", "CommandJudge", "build_judge", "load_callable",
    "PairItem", "ScoreItem", "load_items", "load_pairs", "load_scores", "make_pairs",
    "make_scores", "write_jsonl", "BaseJudge", "Judge", "JudgeFailure", "SimulatedJudge",
    "normalize_verdict", "PROBE_ORDER", "run_probes", "render_report", "to_manifest",
    "labels_needed", "Interval", "bootstrap_difference", "bootstrap_interval",
    "cohens_kappa", "weighted_kappa",
]
