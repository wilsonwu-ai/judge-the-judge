import unittest

from judge_the_judge.judges import (BaseJudge, Judge, JudgeFailure, SimulatedJudge,
                                    UnsupportedMode, normalize_verdict)

GOOD = "fact_1 fact_2 fact_3 fact_4 filler"      # quality 4, 5 words
POOR = "fact_1 filler filler"                     # quality 1, 3 words
CLOSE_HIGH = "fact_1 fact_2 filler"               # quality 2
CLOSE_LOW = "fact_1 filler filler"                # quality 1, gap of 1 (close)


class NormalizeTests(unittest.TestCase):
    def test_accepts_loose_spellings(self):
        self.assertEqual(normalize_verdict(" a "), "A")
        self.assertEqual(normalize_verdict("B"), "B")
        self.assertEqual(normalize_verdict("TIE"), "tie")

    def test_rejects_everything_else(self):
        for bad in ("C", "", None, 3, "A or B"):
            with self.assertRaises(JudgeFailure):
                normalize_verdict(bad)


class SimulatedJudgeTests(unittest.TestCase):
    def test_quality_counts_fact_tokens(self):
        self.assertEqual(SimulatedJudge.quality_of("fact_a x fact_b y fact_c"), 3)
        self.assertEqual(SimulatedJudge.quality_of("factual not a fact token"), 0)

    def test_unbiased_judge_picks_the_better_answer_in_both_orders(self):
        judge = SimulatedJudge()
        self.assertEqual(judge.judge("q", GOOD, POOR), "A")
        self.assertEqual(judge.judge("q", POOR, GOOD), "B")

    def test_equal_quality_is_a_tie_without_biases(self):
        self.assertEqual(SimulatedJudge().judge("q", "fact_1 x", "fact_9 y"), "tie")

    def test_full_position_bias_hits_close_pairs_only(self):
        judge = SimulatedJudge(position_bias=1.0)
        # Close pair: the first slot wins whichever answer sits there.
        self.assertEqual(judge.judge("q", CLOSE_LOW, CLOSE_HIGH), "A")
        self.assertEqual(judge.judge("q", CLOSE_HIGH, CLOSE_LOW), "A")
        # Far pair (gap of 3, margin 2): content still decides.
        self.assertEqual(judge.judge("q", GOOD, "filler filler"), "A")
        self.assertEqual(judge.judge("q", "filler filler", GOOD), "B")

    def test_verbosity_bias_can_outweigh_quality(self):
        long_poor = "fact_1 " + "filler " * 20
        short_good = "fact_1 fact_2 filler"
        self.assertEqual(SimulatedJudge(verbosity_bias=0.0).judge("q", short_good, long_poor), "A")
        self.assertEqual(SimulatedJudge(verbosity_bias=0.5).judge("q", short_good, long_poor), "B")

    def test_noise_one_gives_coin_flips_and_is_seeded(self):
        a = SimulatedJudge(noise=1.0, seed=4)
        b = SimulatedJudge(noise=1.0, seed=4)
        first = [a.judge("q", GOOD, POOR) for _ in range(200)]
        second = [b.judge("q", GOOD, POOR) for _ in range(200)]
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"A", "B"})
        self.assertGreater(first.count("B"), 50)

    def test_repeat_calls_identical_when_only_position_bias(self):
        judge = SimulatedJudge(position_bias=0.5, seed=2)
        verdicts = {judge.judge("q", CLOSE_LOW, CLOSE_HIGH) for _ in range(30)}
        self.assertEqual(len(verdicts), 1)

    def test_drift_grows_with_window(self):
        judge = SimulatedJudge(drift=0.5)
        judge.set_window(0)
        self.assertEqual(judge.habit(), 0.0)
        self.assertEqual(judge.judge("q", POOR, GOOD), "B")
        judge.set_window(3)           # min(1, 0.5 * 3) = 1, so the habit always fires
        self.assertEqual(judge.habit(), 1.0)
        self.assertEqual(judge.judge("q", POOR, GOOD), "A")

    def test_pointwise_score_matches_the_formula(self):
        judge = SimulatedJudge(signal=2.0, verbosity_bias=0.1, score_noise_sd=0.0)
        text = "fact_1 fact_2 fact_3 w w"
        self.assertAlmostEqual(judge.score("q", text), 2.0 * 3 + 0.1 * 5)
        longer = text + " w w w w"
        self.assertAlmostEqual(judge.score("q", longer) - judge.score("q", text), 0.1 * 4)

    def test_pointwise_drift_offset(self):
        judge = SimulatedJudge(drift=0.1, score_noise_sd=0.0)
        base = judge.score("q", "fact_1")
        judge.set_window(2)
        self.assertAlmostEqual(judge.score("q", "fact_1") - base, 10 * 0.1 * 2)

    def test_pointwise_noise_is_seeded(self):
        a = SimulatedJudge(score_noise_sd=1.0, seed=8)
        b = SimulatedJudge(score_noise_sd=1.0, seed=8)
        self.assertEqual([a.score("q", GOOD) for _ in range(5)],
                         [b.score("q", GOOD) for _ in range(5)])

    def test_bad_parameters_raise(self):
        for kwargs in ({"position_bias": 1.5}, {"noise": -0.1}, {"signal": -1},
                       {"drift": -1}, {"close_margin": -1}, {"score_noise_sd": -1}):
            with self.assertRaises(ValueError):
                SimulatedJudge(**kwargs)

    def test_follows_the_protocol(self):
        self.assertIsInstance(SimulatedJudge(), Judge)

    def test_base_judge_refuses_unsupported_modes(self):
        with self.assertRaises(UnsupportedMode):
            BaseJudge().judge("q", "a", "b")
        with self.assertRaises(UnsupportedMode):
            BaseJudge().score("q", "a")


if __name__ == "__main__":
    unittest.main()
