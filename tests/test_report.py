import json
import unittest

from judge_the_judge.data import make_pairs
from judge_the_judge.judges import SimulatedJudge
from judge_the_judge.probe_common import ProbeResult
from judge_the_judge.probes import PROBE_ORDER, run_probes
from judge_the_judge.report import dumps_manifest, render_report, to_manifest
from judge_the_judge.stats import Interval


class ReportTests(unittest.TestCase):
    def sample(self):
        res = ProbeResult("position", "pair", flag="found", verdict="Bias | found.",
                          example="item x flipped")
        res.estimates["first_slot_rate"] = Interval(0.6, 0.55, 0.65, 100)
        res.counts = {"pairs": 100, "flips": 12, "unscored": 3}
        res.notes.append("A note.")
        empty = ProbeResult("drift", "pair", flag="too_few", verdict="Not enough windows.")
        return [res, empty]

    def test_report_shows_estimate_interval_verdict_counts_and_notes(self):
        text = render_report(self.sample(), meta={"seed": 4, "items": 100})
        self.assertIn("0.600 [0.550, 0.650]", text)
        self.assertIn("**Verdict:** Bias | found.", text)
        self.assertIn("Bias \\| found.", text)          # escaped inside the summary table
        self.assertIn("flips 12", text)
        self.assertIn("unscored 3", text)
        self.assertIn("Example: item x flipped", text)
        self.assertIn("- A note.", text)
        self.assertIn("- items: 100", text)
        self.assertIn("too few items", text)
        self.assertTrue(text.index("## position") < text.index("## drift"))

    def test_report_is_deterministic(self):
        self.assertEqual(render_report(self.sample()), render_report(self.sample()))

    def test_no_data_interval_prints_na(self):
        res = ProbeResult("agreement", "pair")
        res.estimates["kappa"] = Interval(float("nan"), float("nan"), float("nan"), 0)
        self.assertIn("n/a", render_report([res]))

    def test_manifest_is_valid_json_with_sorted_keys(self):
        manifest = to_manifest(self.sample(), {"seed": 4})
        text = dumps_manifest(manifest)
        loaded = json.loads(text)
        self.assertEqual(loaded["meta"], {"seed": 4})
        self.assertEqual([p["name"] for p in loaded["probes"]], ["position", "drift"])
        self.assertEqual(loaded["probes"][0]["estimates"]["first_slot_rate"]["low"], 0.55)
        self.assertEqual(list(loaded["probes"][0]["counts"]), ["flips", "pairs", "unscored"])

    def test_nan_becomes_null_in_the_manifest(self):
        res = ProbeResult("agreement", "pair")
        res.estimates["kappa"] = Interval(float("nan"), float("nan"), float("nan"), 0)
        loaded = json.loads(dumps_manifest(to_manifest([res])))
        self.assertIsNone(loaded["probes"][0]["estimates"]["kappa"]["estimate"])

    def test_full_run_report_names_every_probe(self):
        items = make_pairs(60, 1, windows=2)
        results = run_probes(SimulatedJudge(noise=0.1, seed=1), items, "pair", n_boot=60)
        text = render_report(results)
        for name in PROBE_ORDER:
            self.assertIn(f"## {name} (pairwise)", text)


if __name__ == "__main__":
    unittest.main()
