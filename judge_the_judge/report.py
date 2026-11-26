"""Markdown report and JSON manifest for a set of probe results."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

from .probe_common import ProbeResult

FLAG_TEXT = {"found": "problem found", "clear": "nothing found",
             "inconclusive": "inconclusive", "skipped": "skipped",
             "too_few": "too few items"}
MODE_TEXT = {"pair": "pairwise", "score": "pointwise"}


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_report(results: Sequence[ProbeResult], *, title: str = "Judge report",
                  meta: Optional[Dict[str, Any]] = None) -> str:
    """Render each probe with its estimates, intervals and a plain verdict line."""
    lines = [f"# {title}", ""]
    if meta:
        for key in sorted(meta):
            lines.append(f"- {key}: {meta[key]}")
        lines.append("")
    lines += ["## Summary", "", "| probe | result | verdict |", "|---|---|---|"]
    for r in results:
        lines.append(f"| {r.name} | {FLAG_TEXT.get(r.flag, r.flag)} | {_cell(r.verdict)} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r.name} ({MODE_TEXT.get(r.mode, r.mode)})")
        lines.append("")
        lines.append(f"**Verdict:** {r.verdict}")
        lines.append("")
        if r.estimates:
            lines += ["| measure | estimate and 95% interval | items |", "|---|---|---|"]
            for key, interval in r.estimates.items():
                lines.append(f"| {key} | {interval.fmt(3)} | {interval.n} |")
            lines.append("")
        if r.counts:
            parts = [f"{k} {v}" for k, v in sorted(r.counts.items())]
            lines.append("Counts: " + ", ".join(parts) + ".")
            lines.append("")
        if r.example:
            lines.append(f"Example: {r.example}")
            lines.append("")
        for note in r.notes:
            lines.append(f"- {note}")
        if r.notes:
            lines.append("")
    lines.append("Intervals are 95% percentile bootstrap intervals over items, "
                 "resampled with a fixed seed.")
    return "\n".join(lines) + "\n"


def to_manifest(results: Sequence[ProbeResult], meta: Optional[Dict[str, Any]] = None) -> dict:
    """A JSON-ready record of the run: settings, estimates, intervals and counts."""
    return {"meta": dict(sorted((meta or {}).items())),
            "probes": [r.to_dict() for r in results]}


def dumps_manifest(manifest: dict) -> str:
    """Stable JSON text for a manifest."""
    return json.dumps(manifest, indent=2, sort_keys=True)
