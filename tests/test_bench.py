import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = str(ROOT / "bench" / "run_bench.py")


def run_bench(*extra):
    return subprocess.run([sys.executable, BENCH, "--quick", *extra], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=120)


class BenchTests(unittest.TestCase):
    def test_quick_bench_prints_only_a_markdown_block(self):
        done = run_bench()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stderr, "")
        lines = done.stdout.rstrip("\n").split("\n")
        self.assertTrue(lines[0].startswith("| judge |"))
        tables = [line for line in lines if line.startswith("|")]
        self.assertGreaterEqual(len(tables), 9)       # 2 header rows + 3 rows, then 2 + 3
        self.assertTrue(lines[-1].startswith("Measured with python3 bench/run_bench.py"))
        self.assertIn("Python " + ".".join(map(str, sys.version_info[:3])), lines[-1])
        self.assertNotIn(str(ROOT), done.stdout)

    def test_quick_bench_is_deterministic(self):
        first = run_bench()
        second = run_bench()
        self.assertEqual(first.stdout, second.stdout)

    def test_manifest_records_seeds_sizes_and_recovered_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "manifest.json")
            done = run_bench("--manifest", path)
            self.assertEqual(done.returncode, 0, done.stderr)
            with open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        self.assertEqual(manifest["seed"], 2026)
        self.assertEqual(len(manifest["judges"]), 3)
        self.assertEqual([j["planted_position_bias"] for j in manifest["judges"]],
                         [0.0, 0.15, 0.30])
        self.assertEqual(len(manifest["labels_needed"]), 3)
        # Narrower intervals need more labels.
        labels = [row["labels"] for row in manifest["labels_needed"]]
        self.assertEqual(labels, sorted(labels))
        self.assertLess(labels[0], labels[-1])

    def test_strongest_planted_bias_is_recovered_above_the_unbiased_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "manifest.json")
            run_bench("--manifest", path)
            with open(path, encoding="utf-8") as handle:
                judges = json.load(handle)["judges"]
        estimates = [j["recovered_position_bias"]["estimate"] for j in judges]
        # The quick run uses few items, so only the widest gap (0 against 0.30) is asserted.
        self.assertLess(estimates[0], estimates[2])
        self.assertGreater(estimates[2], 0.1)


if __name__ == "__main__":
    unittest.main()
