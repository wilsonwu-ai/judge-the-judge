import os
import sys
import tempfile
import time
import unittest

from judge_the_judge.adapters import CallableJudge, CommandJudge, build_judge, load_callable
from judge_the_judge.judges import JudgeFailure, UnsupportedMode

QUESTION = 'He said "hi"\n{"mode": "evil"} \\ end'

SCRIPT = "\n".join([
    "import json, sys",
    "payload = json.load(sys.stdin)",
    "if payload['mode'] == 'pair':",
    "    intact = payload['question'].startswith('He said \"hi\"') and '\\n' in payload['question']",
    "    longer_b = len(payload['answer_b']) > len(payload['answer_a'])",
    "    print(json.dumps({'verdict': 'B' if (intact and longer_b) else 'A'}))",
    "else:",
    "    print(json.dumps({'score': float(len(payload['answer']))}))",
])


def write_script(directory, body, name="judge_script.py"):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(body)
    return path


class CommandAdapterTests(unittest.TestCase):
    def test_round_trip_keeps_hostile_text_inside_its_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = write_script(tmp, SCRIPT)
            judge = CommandJudge([sys.executable, script], "pair", timeout=20)
            self.assertEqual(judge.judge(QUESTION, "short", "a much longer answer"), "B")
            self.assertEqual(judge.judge(QUESTION, "a much longer answer", "short"), "A")

    def test_score_mode_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = write_script(tmp, SCRIPT)
            judge = CommandJudge([sys.executable, script], "score", timeout=20)
            self.assertEqual(judge.score("q", "twelve chars"), 12.0)

    def test_wrong_mode_is_refused(self):
        judge = CommandJudge([sys.executable, "-c", "pass"], "score")
        with self.assertRaises(UnsupportedMode):
            judge.judge("q", "a", "b")

    def test_times_out_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = write_script(tmp, "import time\ntime.sleep(30)\n", "slow.py")
            judge = CommandJudge([sys.executable, script], "pair", timeout=0.5)
            started = time.monotonic()
            with self.assertRaises(JudgeFailure) as ctx:
                judge.judge("q", "a", "b")
            self.assertLess(time.monotonic() - started, 15)
            self.assertIn("timed out", str(ctx.exception))

    def test_failures_become_judge_failure(self):
        bodies = {
            "crash": "import sys\nsys.exit(3)\n",
            "not json": "print('hello')\n",
            "bad verdict": "import json\nprint(json.dumps({'verdict': 'maybe'}))\n",
            "empty": "",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in bodies.items():
                script = write_script(tmp, body, "case.py")
                judge = CommandJudge([sys.executable, script], "pair", timeout=20)
                with self.subTest(name):
                    with self.assertRaises(JudgeFailure):
                        judge.judge("q", "a", "b")

    def test_missing_program_is_a_failure_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge = CommandJudge([os.path.join(tmp, "no-such-program")], "pair")
            with self.assertRaises(JudgeFailure):
                judge.judge("q", "a", "b")

    def test_bare_values_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = write_script(tmp, "print('\"tie\"')\n")
            judge = CommandJudge([sys.executable, script], "pair", timeout=20)
            self.assertEqual(judge.judge("q", "a", "b"), "tie")

    def test_window_travels_in_the_payload(self):
        body = ("import json, sys\n"
                "p = json.load(sys.stdin)\n"
                "print(json.dumps({'verdict': 'A' if p['window_index'] == 2 and "
                "p['window'] == 'w9' else 'B'}))\n")
        with tempfile.TemporaryDirectory() as tmp:
            script = write_script(tmp, body)
            judge = CommandJudge([sys.executable, script], "pair", timeout=20)
            judge.set_window(2, "w9")
            self.assertEqual(judge.judge("q", "a", "b"), "A")
            judge.set_window(0, None)
            self.assertEqual(judge.judge("q", "a", "b"), "B")

    def test_bad_constructor_arguments(self):
        with self.assertRaises(ValueError):
            CommandJudge([], "pair")
        with self.assertRaises(ValueError):
            CommandJudge(["x"], "other")
        with self.assertRaises(ValueError):
            CommandJudge(["x"], "pair", timeout=0)


class CallableAdapterTests(unittest.TestCase):
    def test_verdicts_are_normalised(self):
        judge = CallableJudge(lambda q, a, b: " b ", "pair")
        self.assertEqual(judge.judge("q", "a", "b"), "B")

    def test_exceptions_and_bad_output_become_judge_failure(self):
        def boom(q, a, b):
            raise RuntimeError("model unavailable")
        with self.assertRaises(JudgeFailure):
            CallableJudge(boom, "pair").judge("q", "a", "b")
        with self.assertRaises(JudgeFailure):
            CallableJudge(lambda q, a, b: "maybe", "pair").judge("q", "a", "b")
        with self.assertRaises(JudgeFailure):
            CallableJudge(lambda q, a: "high", "score").score("q", "a")
        with self.assertRaises(JudgeFailure):
            CallableJudge(lambda q, a: float("nan"), "score").score("q", "a")

    def test_score_mode(self):
        judge = CallableJudge(lambda q, a: len(a), "score")
        self.assertEqual(judge.score("q", "four"), 4.0)
        with self.assertRaises(UnsupportedMode):
            judge.judge("q", "a", "b")

    def test_load_callable_from_a_file_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_script(tmp, "def pick(q, a, b):\n    return 'B'\n", "my_judge.py")
            fn = load_callable(path + ":pick")
            self.assertEqual(fn("q", "a", "b"), "B")
            self.assertEqual(build_judge(spec=path + ":pick", mode="pair").judge("q", "a", "b"), "B")

    def test_load_callable_rejects_bad_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_script(tmp, "x = 1\n", "plain.py")
            for spec in ("no_colon", ":fn", "module:", path + ":missing",
                         os.path.join(tmp, "absent.py") + ":fn"):
                with self.subTest(spec):
                    with self.assertRaises(ValueError):
                        load_callable(spec)

    def test_build_judge_needs_exactly_one_source(self):
        with self.assertRaises(ValueError):
            build_judge()
        with self.assertRaises(ValueError):
            build_judge(spec="a.py:f", command="echo hi")


if __name__ == "__main__":
    unittest.main()
