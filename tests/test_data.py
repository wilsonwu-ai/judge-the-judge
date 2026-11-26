import json
import os
import tempfile
import unittest

from judge_the_judge.data import (PairItem, ScoreItem, load_items, load_pairs, load_scores,
                                  make_pairs, make_scores, write_jsonl)


def facts(text):
    return sum(1 for word in text.split() if word.startswith("fact_"))


class GeneratorTests(unittest.TestCase):
    def test_same_seed_same_items(self):
        self.assertEqual(make_pairs(50, 3), make_pairs(50, 3))
        self.assertNotEqual(make_pairs(50, 3), make_pairs(50, 4))
        self.assertEqual(make_scores(30, 3), make_scores(30, 3))

    def test_human_labels_follow_the_truth_with_the_stated_noise(self):
        items = make_pairs(2000, 1, human_noise=0.1)
        agree = 0
        for it in items:
            truth = "A" if facts(it.answer_a) > facts(it.answer_b) else "B"
            agree += it.human == truth
        # 0.9 expected; the standard error at n=2000 is about 0.007, so 0.03 is 4 sigma.
        self.assertAlmostEqual(agree / len(items), 0.9, delta=0.03)

    def test_pairs_never_tie_on_quality(self):
        for it in make_pairs(300, 2):
            self.assertNotEqual(facts(it.answer_a), facts(it.answer_b))

    def test_close_fraction_is_respected(self):
        items = make_pairs(2000, 5, close_fraction=0.5, close_margin=2)
        close = sum(1 for it in items if abs(facts(it.answer_a) - facts(it.answer_b)) <= 2)
        self.assertAlmostEqual(close / len(items), 0.5, delta=0.04)

    def test_windows_are_contiguous_blocks_from_zero(self):
        items = make_pairs(90, 0, windows=3)
        windows = [it.window for it in items]
        self.assertEqual(windows, sorted(windows))
        self.assertEqual(set(windows), {0, 1, 2})
        self.assertEqual(windows.count(1), 30)

    def test_score_items_carry_a_human_score_near_the_truth(self):
        for it in make_scores(200, 6, human_noise=0.2):
            self.assertLessEqual(abs(it.human_score - facts(it.answer)), 1.0)

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            make_pairs(10, windows=0)
        with self.assertRaises(ValueError):
            make_pairs(10, close_margin=0)
        with self.assertRaises(ValueError):
            make_scores(10, human_noise=2.0)


class LoadingTests(unittest.TestCase):
    def test_round_trip_through_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pairs.jsonl")
            items = make_pairs(25, 8, windows=2)
            self.assertEqual(write_jsonl(path, items), 25)
            mode, loaded = load_items(path)
            self.assertEqual(mode, "pair")
            self.assertEqual(loaded, items)
            self.assertEqual(load_pairs(path), items)

    def test_score_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scores.jsonl")
            items = make_scores(10, 1)
            write_jsonl(path, items)
            mode, loaded = load_items(path)
            self.assertEqual(mode, "score")
            self.assertEqual(loaded, items)
            self.assertEqual(load_scores(path), items)

    def test_optional_fields_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"answer_a": "x", "answer_b": "y"}) + "\n\n")
                handle.write(json.dumps({"id": "k", "question": "q", "answer_a": "x",
                                         "answer_b": "y", "human": " a ", "window": "3"}) + "\n")
            items = load_pairs(path)
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0].id, "line1")
            self.assertIsNone(items[0].human)
            self.assertEqual(items[1], PairItem("k", "q", "x", "y", "A", 3, None))

    def test_text_windows_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": "1", "question": "q", "answer": "a",
                                         "human_score": 3, "window": "2026-W10"}) + "\n")
            item = load_scores(path)[0]
            self.assertEqual(item, ScoreItem("1", "q", "a", 3.0, "2026-W10", None))

    def test_bad_files_raise_value_error(self):
        cases = {
            "invalid json": "{not json}\n",
            "bad label": json.dumps({"answer_a": "x", "answer_b": "y", "human": "C"}) + "\n",
            "missing field": json.dumps({"answer_a": "x"}) + "\n",
            "not an object": "[1, 2]\n",
            "unknown kind": json.dumps({"foo": "bar"}) + "\n",
            "empty": "",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in cases.items():
                path = os.path.join(tmp, "bad.jsonl")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)
                with self.subTest(name):
                    with self.assertRaises(ValueError):
                        load_items(path)

    def test_missing_file_raises_os_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                load_items(os.path.join(tmp, "nope.jsonl"))


if __name__ == "__main__":
    unittest.main()
