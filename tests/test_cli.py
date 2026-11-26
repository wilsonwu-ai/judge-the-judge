import contextlib
import io
import json
import os
import pathlib
import shlex
import sys
import tempfile
import unittest

from judge_the_judge import cli
from judge_the_judge.adapters import load_callable
from judge_the_judge.data import load_items
from judge_the_judge.probes import PROBE_ORDER

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAIRS = str(ROOT / "examples" / "pairs.jsonl")
SCORES = str(ROOT / "examples" / "scores.jsonl")
TOY = str(ROOT / "examples" / "toy_judge.py")


def run_cli(argv):
    """Call cli.main and return (exit code, stdout text, stderr text)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def swap(verdict):
    return {"A": "B", "B": "A"}.get(verdict, verdict)


class HelpTests(unittest.TestCase):
    def test_help_lists_every_subcommand(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        for name in ("probe", "simulate", "labels-needed", "make-data"):
            self.assertIn(name, out.getvalue())

    def test_missing_subcommand_is_an_error(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli.main([])
        self.assertNotEqual(ctx.exception.code, 0)


class ProbeCommandTests(unittest.TestCase):
    def test_probe_on_the_examples_prints_every_probe(self):
        code, out, _ = run_cli(["probe", "--judge", TOY + ":judge", "--data", PAIRS,
                                "--n-boot", "200"])
        self.assertEqual(code, 0)
        for name in PROBE_ORDER:
            self.assertIn(f"## {name}", out)

    def test_probe_prints_the_flip_count_of_the_users_pairs(self):
        judge = load_callable(TOY + ":judge")
        _, items = load_items(PAIRS)
        flips = sum(1 for it in items
                    if judge(it.question, it.answer_a, it.answer_b)
                    != swap(judge(it.question, it.answer_b, it.answer_a)))
        code, out, _ = run_cli(["probe", "--judge", TOY + ":judge", "--data", PAIRS,
                                "--probes", "position", "--n-boot", "100"])
        self.assertEqual(code, 0)
        self.assertIn(f"{flips} of {len(items)} pairs changed verdict", out)

    def test_probe_selected_probes_only(self):
        code, out, _ = run_cli(["probe", "--judge", TOY + ":judge", "--data", PAIRS,
                                "--probes", "position,agreement", "--n-boot", "100"])
        self.assertEqual(code, 0)
        self.assertIn("## position", out)
        self.assertIn("## agreement", out)
        self.assertNotIn("## drift", out)

    def test_probe_on_pointwise_data_skips_position(self):
        code, out, _ = run_cli(["probe", "--judge", TOY + ":score", "--data", SCORES,
                                "--n-boot", "100"])
        self.assertEqual(code, 0)
        self.assertIn("## position (pointwise)", out)
        self.assertIn("skipped", out)
        self.assertIn("weighted_kappa", out)

    def test_probe_with_a_command_judge(self):
        script = (
            "import json, sys\n"
            "p = json.load(sys.stdin)\n"
            "print(json.dumps({'verdict': 'A' if len(p['answer_a']) >= len(p['answer_b']) "
            "else 'B'}))\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cmd_judge.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(script)
            command = shlex.join([sys.executable, path])
            code, out, _ = run_cli(["probe", "--judge-cmd", command, "--data", PAIRS,
                                    "--probes", "position", "--max-items", "6",
                                    "--n-boot", "50"])
        self.assertEqual(code, 0)
        self.assertIn("pairs changed verdict", out)
        self.assertIn("pairs 6", out)

    def test_failing_command_is_reported_as_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "broken.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("import sys\nsys.exit(1)\n")
            command = shlex.join([sys.executable, path])
            code, out, _ = run_cli(["probe", "--judge-cmd", command, "--data", PAIRS,
                                    "--probes", "position", "--max-items", "4"])
        self.assertEqual(code, 0)
        self.assertIn("unscored 4", out)
        self.assertIn("too few items", out)

    def test_writes_report_and_manifest_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "report.md")
            json_path = os.path.join(tmp, "run.json")
            code, out, _ = run_cli(["probe", "--judge", TOY + ":judge", "--data", PAIRS,
                                    "--n-boot", "50", "--out", report_path,
                                    "--json", json_path])
            self.assertEqual(code, 0)
            with open(report_path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), out)
            with open(json_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        self.assertEqual([p["name"] for p in manifest["probes"]], list(PROBE_ORDER))
        self.assertEqual(manifest["meta"]["items"], 24)

    def test_bad_arguments_exit_with_status_two(self):
        cases = [
            ["probe", "--data", PAIRS],                                       # no judge
            ["probe", "--judge", TOY + ":judge", "--judge-cmd", "echo", "--data", PAIRS],
            ["probe", "--judge", TOY + ":judge", "--data", PAIRS + ".missing"],
            ["probe", "--judge", TOY + ":nope", "--data", PAIRS],
            ["probe", "--judge", TOY + ":judge", "--data", PAIRS, "--probes", "bogus"],
        ]
        for argv in cases:
            with self.subTest(argv=argv[1:]):
                code, _, err = run_cli(argv)
                self.assertEqual(code, 2)
                self.assertTrue(err.startswith("error:"))

    def test_a_judge_of_the_wrong_shape_is_reported_not_crashed(self):
        # The score function takes two arguments, so every pairwise call fails. Those
        # calls are counted as unscored rather than aborting the run.
        code, out, _ = run_cli(["probe", "--judge", TOY + ":score", "--data", PAIRS,
                                "--probes", "position", "--n-boot", "50"])
        self.assertEqual(code, 0)
        self.assertIn("unscored 24", out)


class SimulateCommandTests(unittest.TestCase):
    def test_simulate_reports_planted_values_and_finds_position_bias(self):
        code, out, _ = run_cli(["simulate", "--n", "600", "--position-bias", "0.3",
                                "--noise", "0.05", "--probes", "position", "--n-boot", "200"])
        self.assertEqual(code, 0)
        self.assertIn("planted_position_bias: 0.3", out)
        self.assertIn("Position bias found", out)

    def test_simulate_is_deterministic(self):
        argv = ["simulate", "--n", "120", "--position-bias", "0.2", "--noise", "0.1",
                "--windows", "2", "--n-boot", "60", "--seed", "5"]
        self.assertEqual(run_cli(argv), run_cli(argv))

    def test_simulate_pointwise(self):
        code, out, _ = run_cli(["simulate", "--mode", "score", "--n", "100",
                                "--verbosity-bias", "0.05", "--probes", "verbosity",
                                "--n-boot", "100"])
        self.assertEqual(code, 0)
        self.assertIn("Length bias found", out)

    def test_strict_exits_one_when_a_problem_is_found(self):
        argv = ["simulate", "--n", "300", "--position-bias", "1.0", "--probes", "position",
                "--n-boot", "100"]
        self.assertEqual(run_cli(argv + ["--strict"])[0], 1)
        self.assertEqual(run_cli(argv)[0], 0)

    def test_bad_simulation_parameters(self):
        code, _, err = run_cli(["simulate", "--position-bias", "2"])
        self.assertEqual(code, 2)
        self.assertIn("position_bias", err)


class LabelsNeededCommandTests(unittest.TestCase):
    def test_prints_a_row_per_half_width(self):
        code, out, _ = run_cli(["labels-needed", "--half-width", "0.2", "0.1", "--reps", "40"])
        self.assertEqual(code, 0)
        self.assertIn("| 0.2 |", out)
        self.assertIn("| 0.1 |", out)
        self.assertIn("true kappa of 0.6", out)

    def test_wider_interval_needs_fewer_labels(self):
        _, out, _ = run_cli(["labels-needed", "--half-width", "0.2", "0.1", "--reps", "40"])
        counts = [int(line.split("|")[2].split()[0]) for line in out.splitlines()
                  if line.startswith("| 0.")]
        self.assertEqual(len(counts), 2)
        self.assertLess(counts[0], counts[1])

    def test_bad_half_width(self):
        code, _, _ = run_cli(["labels-needed", "--half-width", "0"])
        self.assertEqual(code, 2)


class MakeDataCommandTests(unittest.TestCase):
    def test_writes_loadable_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "items.jsonl")
            code, out, _ = run_cli(["make-data", "--n", "30", "--seed", "2", "--windows", "3",
                                    "--out", path])
            self.assertEqual(code, 0)
            self.assertIn("wrote 30 pairs", out)
            mode, items = load_items(path)
            self.assertEqual((mode, len(items)), ("pair", 30))
            code, _, _ = run_cli(["make-data", "--kind", "scores", "--n", "12", "--out", path])
            self.assertEqual(code, 0)
            self.assertEqual(load_items(path)[0], "score")

    def test_generated_data_runs_through_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "items.jsonl")
            run_cli(["make-data", "--n", "40", "--out", path])
            code, out, _ = run_cli(["probe", "--judge", TOY + ":judge", "--data", path,
                                    "--n-boot", "50"])
        self.assertEqual(code, 0)
        self.assertIn("## consistency", out)


if __name__ == "__main__":
    unittest.main()
