"""Command line: probe, simulate, labels-needed and make-data."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, List, Optional

from . import __version__
from .adapters import build_judge
from .data import load_items, make_pairs, make_scores, write_jsonl
from .judges import SimulatedJudge, describe
from .probes import PROBE_ORDER, run_probes
from .report import dumps_manifest, render_report, to_manifest
from .sample_size import labels_needed


def _parse_names(text: Optional[str]) -> Optional[List[str]]:
    if not text:
        return None
    names = [p.strip() for p in text.split(",") if p.strip()]
    for name in names:
        if name not in PROBE_ORDER:
            raise ValueError(f"unknown probe {name!r}; choose from {', '.join(PROBE_ORDER)}")
    return names


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--probes", help="comma list from: " + ",".join(PROBE_ORDER)
                   + " (default: all)")
    p.add_argument("--seed", type=int, default=0, help="seed for every bootstrap (default 0)")
    p.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples (default 1000)")
    p.add_argument("--repeats", type=int, default=5, help="repeats per item for consistency")
    p.add_argument("--pad-words", type=int, default=40, help="filler words for verbosity")
    p.add_argument("--json", metavar="PATH", help="also write a JSON manifest to PATH")
    p.add_argument("--out", metavar="PATH", help="also write the markdown report to PATH")
    p.add_argument("--strict", action="store_true",
                   help="exit with status 1 if any probe found a problem")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for all subcommands."""
    parser = argparse.ArgumentParser(
        prog="judge-the-judge",
        description="Test your LLM judge for position bias, length bias, flip-flopping "
                    "and drift before you trust its scores.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe", help="run the probes on your judge and your items")
    probe.add_argument("--data", required=True, help="JSONL file of pairwise or pointwise items")
    probe.add_argument("--judge", help="module:function or path/to/file.py:function")
    probe.add_argument("--judge-cmd", help="a command that reads JSON on stdin and prints JSON")
    probe.add_argument("--timeout", type=float, default=30.0,
                       help="seconds allowed per call of --judge-cmd (default 30)")
    probe.add_argument("--max-items", type=int, default=0,
                       help="use only the first N items (default: all)")
    _add_run_options(probe)

    sim = sub.add_parser("simulate", help="run the probes on a simulated judge with planted biases")
    sim.add_argument("--mode", choices=("pair", "score"), default="pair")
    sim.add_argument("--n", type=int, default=400, help="number of items (default 400)")
    sim.add_argument("--windows", type=int, default=1, help="time windows (default 1)")
    sim.add_argument("--position-bias", type=float, default=0.0)
    sim.add_argument("--verbosity-bias", type=float, default=0.0,
                     help="score bonus per word (default 0)")
    sim.add_argument("--noise", type=float, default=0.0, help="chance of a random verdict")
    sim.add_argument("--drift", type=float, default=0.0, help="bias growth per window")
    sim.add_argument("--signal", type=float, default=1.0, help="quality signal strength")
    sim.add_argument("--score-noise-sd", type=float, default=0.5)
    sim.add_argument("--close-fraction", type=float, default=0.5,
                     help="share of pairs whose quality is close (default 0.5)")
    sim.add_argument("--human-noise", type=float, default=0.1,
                     help="chance a simulated human label is wrong (default 0.1)")
    _add_run_options(sim)

    need = sub.add_parser("labels-needed",
                          help="human labels needed for a kappa interval of a given half-width")
    need.add_argument("--half-width", type=float, nargs="+", required=True)
    need.add_argument("--kappa", type=float, default=0.6, help="assumed true kappa (default 0.6)")
    need.add_argument("--categories", type=int, default=2, help="label categories (default 2)")
    need.add_argument("--reps", type=int, default=300, help="simulated rounds per size")
    need.add_argument("--seed", type=int, default=0)

    make = sub.add_parser("make-data", help="write synthetic items with known truth")
    make.add_argument("--kind", choices=("pairs", "scores"), default="pairs")
    make.add_argument("--n", type=int, default=100)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--windows", type=int, default=1)
    make.add_argument("--out", required=True, metavar="PATH")
    return parser


def _finish(results: list, meta: dict, args: Any, title: str) -> int:
    text = render_report(results, title=title, meta=meta)
    print(text, end="")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(dumps_manifest(to_manifest(results, meta)) + "\n")
    if args.strict and any(r.flag == "found" for r in results):
        return 1
    return 0


def _cmd_probe(args: Any) -> int:
    try:
        mode, items = load_items(args.data)
        names = _parse_names(args.probes)
        judge = build_judge(spec=args.judge, command=args.judge_cmd, mode=mode,
                            timeout=args.timeout)
        if args.max_items > 0:
            items = items[:args.max_items]
        results = run_probes(judge, items, mode, names, seed=args.seed, n_boot=args.n_boot,
                             repeats=args.repeats, pad_words=args.pad_words)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta = {"data": os.path.basename(args.data), "items": len(items),
            "mode": "pairwise" if mode == "pair" else "pointwise", "seed": args.seed}
    return _finish(results, meta, args, "Judge report")


def _cmd_simulate(args: Any) -> int:
    try:
        judge = SimulatedJudge(signal=args.signal, position_bias=args.position_bias,
                               verbosity_bias=args.verbosity_bias, noise=args.noise,
                               drift=args.drift, score_noise_sd=args.score_noise_sd,
                               seed=args.seed + 1)
        if args.mode == "pair":
            items = make_pairs(args.n, args.seed, windows=args.windows,
                               close_fraction=args.close_fraction,
                               human_noise=args.human_noise)
        else:
            items = make_scores(args.n, args.seed, windows=args.windows,
                                human_noise=args.human_noise)
        names = _parse_names(args.probes)
        results = run_probes(judge, items, args.mode, names, seed=args.seed,
                             n_boot=args.n_boot, repeats=args.repeats,
                             pad_words=args.pad_words)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta = {"items": len(items), "mode": "pairwise" if args.mode == "pair" else "pointwise",
            "seed": args.seed, "windows": args.windows,
            "close_fraction": args.close_fraction, "human_noise": args.human_noise}
    for key, value in describe(judge).items():
        meta[f"planted_{key}"] = value
    return _finish(results, meta, args, "Simulated judge report")


def _cmd_labels_needed(args: Any) -> int:
    try:
        rows = [labels_needed(h, kappa=args.kappa, categories=args.categories,
                              reps=args.reps, seed=args.seed) for h in args.half_width]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("| kappa half-width | human labels needed | simulated 95% range of kappa at that size |")
    print("|---|---|---|")
    for r in rows:
        mark = "" if r.met else " (target not reached)"
        print(f"| {r.half_width:g} | {r.labels}{mark} | "
              f"[{r.kappa_low:.3f}, {r.kappa_high:.3f}] |")
    print()
    print(f"Assumes a true kappa of {args.kappa:g}, {args.categories} equally likely "
          f"categories, {args.reps} simulated labelling rounds per size and seed {args.seed}. "
          "Skewed classes need more labels.")
    return 0


def _cmd_make_data(args: Any) -> int:
    try:
        if args.kind == "pairs":
            items = make_pairs(args.n, args.seed, windows=args.windows)
        else:
            items = make_scores(args.n, args.seed, windows=args.windows)
        count = write_jsonl(args.out, items)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {count} {args.kind} to {args.out}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point. Returns the process exit status."""
    args = build_parser().parse_args(argv)
    handlers = {"probe": _cmd_probe, "simulate": _cmd_simulate,
                "labels-needed": _cmd_labels_needed, "make-data": _cmd_make_data}
    return handlers[args.command](args)
