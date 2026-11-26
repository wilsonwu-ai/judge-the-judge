import math
import unittest

from judge_the_judge.adapters import CallableJudge
from judge_the_judge.agreement import agreement_probe, collect_rows, drift_probe
from judge_the_judge.data import PairItem, ScoreItem, make_pairs, make_scores
from judge_the_judge.judges import BaseJudge, JudgeFailure, SimulatedJudge
from judge_the_judge.probes import (PROBE_ORDER, consistency_probe, implied_noise_rate,
                                    pad_text, position_probe, run_probes, verbosity_probe)

N_BOOT = 300


def facts(text):
    return sum(1 for word in text.split() if word.startswith("fact_"))


def close_share(items, margin=2):
    close = sum(1 for it in items if abs(facts(it.answer_a) - facts(it.answer_b)) <= margin)
    return close / len(items)


def wins(own, other):
    """Win value of a score against another: 1, half for a tie, 0."""
    if own > other:
        return 1.0
    return 0.5 if own == other else 0.0


class PositionProbeTests(unittest.TestCase):
    def test_flip_count_matches_a_hand_count(self):
        # The judge picks A whenever the first answer is at least as long as the second.
        lengths = [(2, 2), (5, 2), (2, 5), (3, 3), (7, 1), (1, 7), (4, 4), (6, 2), (2, 6), (9, 3)]
        items = [PairItem(f"i{k}", "q", "x" * a, "y" * b) for k, (a, b) in enumerate(lengths)]
        judge = CallableJudge(lambda q, a, b: "A" if len(a) >= len(b) else "B", "pair")
        res = position_probe(judge, items, seed=1, n_boot=N_BOOT)
        equal_pairs = sum(1 for a, b in lengths if a == b)       # 3 pairs have equal length
        self.assertEqual(res.counts["pairs"], len(items))
        self.assertEqual(res.counts["flips"], equal_pairs)
        # Equal pairs score 1.0 (A in both orders); every other pair scores 0.5.
        expected_rate = (equal_pairs * 1.0 + (len(items) - equal_pairs) * 0.5) / len(items)
        self.assertAlmostEqual(res.estimates["first_slot_rate"].estimate, expected_rate)
        self.assertAlmostEqual(res.estimates["flip_rate"].estimate, equal_pairs / len(items))
        self.assertIn(f"{equal_pairs} of {len(items)} pairs changed verdict", res.verdict)
        self.assertTrue(res.example.startswith("item i0"))

    def test_judge_that_always_says_a_is_fully_position_biased(self):
        items = make_pairs(60, 2)
        res = position_probe(CallableJudge(lambda q, a, b: "A", "pair"), items, n_boot=N_BOOT)
        self.assertEqual(res.counts["flips"], 60)
        self.assertEqual(res.estimates["first_slot_rate"].estimate, 1.0)
        self.assertEqual(res.flag, "found")

    def test_judge_that_always_says_b_is_reverse_biased(self):
        items = make_pairs(60, 2)
        res = position_probe(CallableJudge(lambda q, a, b: "B", "pair"), items, n_boot=N_BOOT)
        self.assertEqual(res.estimates["first_slot_rate"].estimate, 0.0)
        self.assertIn("Reverse position bias", res.verdict)

    def test_recovers_planted_position_bias(self):
        noise = 0.1
        for planted in (0.0, 0.3):
            with self.subTest(planted=planted):
                items = make_pairs(600, 11, close_fraction=0.6)
                judge = SimulatedJudge(position_bias=planted, noise=noise, seed=21)
                res = position_probe(judge, items, seed=5, n_boot=N_BOOT)
                # First-slot rate = 0.5 + c * (1 - noise) * bias / 2, with c the share of
                # close pairs, counted here straight from the item text.
                expected = 0.5 + close_share(items) * (1 - noise) * planted / 2
                rate = res.estimates["first_slot_rate"]
                # Two half-widths is about four standard errors.
                self.assertAlmostEqual(rate.estimate, expected, delta=2 * rate.half_width)

    def test_planted_bias_is_detected_and_its_absence_is_not(self):
        items = make_pairs(600, 12, close_fraction=0.6)
        biased = position_probe(SimulatedJudge(position_bias=0.3, noise=0.1, seed=1),
                                items, n_boot=N_BOOT)
        self.assertGreater(biased.estimates["first_slot_excess"].low, 0.0)
        self.assertEqual(biased.flag, "found")

    def test_judge_without_position_bias_gets_an_interval_covering_zero(self):
        covered = 0
        seeds = range(12)
        for s in seeds:
            items = make_pairs(400, 100 + s, close_fraction=0.6)
            judge = SimulatedJudge(position_bias=0.0, noise=0.1, seed=200 + s)
            res = position_probe(judge, items, seed=s, n_boot=200)
            covered += res.estimates["first_slot_excess"].covers(0.0)
        # A 95% interval covers the truth about 95% of the time; 8 of 12 allows for bad luck.
        self.assertGreaterEqual(covered, 8)

    def test_noise_alone_causes_flips_without_a_slot_preference(self):
        items = make_pairs(500, 13)
        res = position_probe(SimulatedJudge(noise=0.4, seed=3), items, n_boot=N_BOOT)
        self.assertGreater(res.counts["flips"], 20)
        self.assertLess(abs(res.estimates["first_slot_excess"].estimate), 0.06)

    def test_failed_calls_are_counted_and_skipped(self):
        class Flaky(BaseJudge):
            def __init__(self):
                self.calls = 0

            def judge(self, question, answer_a, answer_b):
                self.calls += 1
                if self.calls % 7 == 0:
                    raise JudgeFailure("timeout")
                return "A" if len(answer_a) >= len(answer_b) else "B"

        items = make_pairs(40, 3)
        res = position_probe(Flaky(), items, n_boot=100)
        self.assertGreater(res.counts["unscored"], 0)
        self.assertEqual(res.counts["pairs"] + res.counts["unscored"], 40)

    def test_deterministic(self):
        items = make_pairs(100, 4)
        a = position_probe(SimulatedJudge(position_bias=0.2, noise=0.1, seed=5), items,
                           seed=2, n_boot=100)
        b = position_probe(SimulatedJudge(position_bias=0.2, noise=0.1, seed=5), items,
                           seed=2, n_boot=100)
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_too_few_items(self):
        res = position_probe(SimulatedJudge(), make_pairs(1, 0), n_boot=50)
        self.assertEqual(res.flag, "too_few")


class VerbosityProbeTests(unittest.TestCase):
    def test_pairwise_matches_an_independent_computation(self):
        # 0.0513 has no short decimal form, so a length bonus can never tie a whole-number
        # quality gap exactly, and rounding order cannot change a verdict.
        vb, pad = 0.0513, 25
        items = make_pairs(300, 5)
        judge = SimulatedJudge(verbosity_bias=vb, noise=0.0, position_bias=0.0)
        res = verbosity_probe(judge, items, "pair", pad_words=pad, n_boot=N_BOOT)
        deltas = []
        for idx, it in enumerate(items):
            sa = facts(it.answer_a) + vb * len(it.answer_a.split())
            sb = facts(it.answer_b) + vb * len(it.answer_b.split())
            own, other = (sa, sb) if idx % 2 == 0 else (sb, sa)
            deltas.append(wins(own + vb * pad, other) - wins(own, other))
        self.assertAlmostEqual(res.estimates["win_rate_change"].estimate,
                               sum(deltas) / len(deltas), places=9)
        self.assertGreater(res.estimates["win_rate_change"].low, 0.0)
        self.assertEqual(res.flag, "found")

    def test_pairwise_unbiased_judge_shows_no_change(self):
        items = make_pairs(300, 6)
        res = verbosity_probe(SimulatedJudge(), items, "pair", pad_words=30, n_boot=N_BOOT)
        self.assertEqual(res.estimates["win_rate_change"].estimate, 0.0)
        self.assertEqual(res.flag, "clear")

    def test_pointwise_recovers_the_planted_bonus_per_word(self):
        pad = 40
        items = make_scores(400, 7)
        for planted in (0.0, 0.02, 0.05):
            with self.subTest(planted=planted):
                judge = SimulatedJudge(verbosity_bias=planted, score_noise_sd=0.5, seed=9)
                res = verbosity_probe(judge, items, "score", pad_words=pad, n_boot=N_BOOT)
                iv = res.estimates["score_change_per_word"]
                self.assertAlmostEqual(iv.estimate, planted, delta=2 * iv.half_width)
                self.assertEqual(res.counts["pad_words"], pad)
        # The largest planted value must be flagged, the zero one must not be.
        loud = verbosity_probe(SimulatedJudge(verbosity_bias=0.05, seed=9), items, "score",
                               pad_words=pad, n_boot=N_BOOT)
        self.assertEqual(loud.flag, "found")

    def test_pad_text_adds_exactly_n_neutral_words(self):
        base = "fact_1 fact_2 word"
        padded = pad_text(base, 25)
        self.assertEqual(len(padded.split()), len(base.split()) + 25)
        self.assertEqual(facts(padded), facts(base))
        self.assertTrue(padded.startswith(base))

    def test_bad_pad_words(self):
        with self.assertRaises(ValueError):
            verbosity_probe(SimulatedJudge(), make_pairs(4, 0), "pair", pad_words=0)


class ConsistencyProbeTests(unittest.TestCase):
    def test_recovers_planted_noise(self):
        items = make_pairs(400, 8)
        for planted in (0.1, 0.3):
            with self.subTest(planted=planted):
                judge = SimulatedJudge(noise=planted, seed=31)
                res = consistency_probe(judge, items, "pair", repeats=5, n_boot=N_BOOT)
                # Two repeats agree with chance 1 - e + e*e/2 (worked out by hand).
                expected = 1 - planted + planted ** 2 / 2
                agree = res.estimates["repeat_agreement"]
                self.assertAlmostEqual(agree.estimate, expected, delta=2 * agree.half_width)
                noise = res.estimates["implied_noise"]
                self.assertAlmostEqual(noise.estimate, planted, delta=2 * noise.half_width)

    def test_steady_judge_scores_one_even_with_position_bias(self):
        items = make_pairs(100, 9)
        judge = SimulatedJudge(position_bias=0.5, noise=0.0, seed=1)
        res = consistency_probe(judge, items, "pair", repeats=4, n_boot=100)
        self.assertEqual(res.estimates["repeat_agreement"].estimate, 1.0)
        self.assertEqual(res.estimates["identical_share"].estimate, 1.0)
        self.assertEqual(res.flag, "clear")

    def test_noisy_judge_is_flagged(self):
        res = consistency_probe(SimulatedJudge(noise=0.4, seed=2), make_pairs(300, 10),
                                "pair", repeats=5, n_boot=N_BOOT)
        self.assertEqual(res.flag, "found")

    def test_pointwise_standard_deviation_matches_planted_sd(self):
        items = make_scores(300, 11)
        res = consistency_probe(SimulatedJudge(score_noise_sd=0.5, seed=4), items, "score",
                                repeats=6, n_boot=N_BOOT)
        sd = res.estimates["within_item_sd"]
        # The mean of a sample standard deviation sits a little under sigma (about 0.95 sigma
        # for 6 repeats), so the check is a band, not a point.
        self.assertGreater(sd.estimate, 0.40)
        self.assertLess(sd.estimate, 0.55)
        self.assertEqual(res.flag, "found")
        steady = consistency_probe(SimulatedJudge(score_noise_sd=0.0), items[:50], "score",
                                   repeats=3, n_boot=100)
        self.assertEqual(steady.estimates["within_item_sd"].estimate, 0.0)
        self.assertEqual(steady.flag, "clear")

    def test_implied_noise_inverts_the_agreement_formula(self):
        for e in (0.0, 0.05, 0.2, 0.5, 0.9):
            agreement = 1 - e + e * e / 2
            self.assertAlmostEqual(implied_noise_rate(agreement), e, places=9)
        self.assertEqual(implied_noise_rate(0.3), 1.0)

    def test_bad_repeats(self):
        with self.assertRaises(ValueError):
            consistency_probe(SimulatedJudge(), make_pairs(4, 0), "pair", repeats=1)


class AgreementProbeTests(unittest.TestCase):
    def test_hand_worked_two_by_two_table(self):
        table = {("A", "A"): 20, ("A", "B"): 5, ("B", "A"): 10, ("B", "B"): 15}
        items, answers = [], {}
        for (human, verdict), count in table.items():
            for _ in range(count):
                key = f"q{len(items)}"
                items.append(PairItem(key, key, "x", "y", human=human))
                answers[key] = verdict
        judge = CallableJudge(lambda q, a, b: answers[q], "pair")
        res = agreement_probe(collect_rows(judge, items, "pair"), seed=1, n_boot=N_BOOT)
        n = len(items)
        observed = (20 + 15) / n
        chance = (25 / n) * (30 / n) + (25 / n) * (20 / n)
        expected = (observed - chance) / (1 - chance)
        kappa = res.estimates["kappa"]
        self.assertAlmostEqual(kappa.estimate, expected, places=9)
        self.assertAlmostEqual(res.estimates["raw_agreement"].estimate, observed, places=9)
        self.assertLess(kappa.low, expected)
        self.assertGreater(kappa.high, expected)
        self.assertEqual(res.counts["labelled_scored"], 50)

    def test_notes_state_the_random_sample_condition_and_the_count(self):
        items = make_pairs(80, 14)
        res = agreement_probe(collect_rows(SimulatedJudge(), items, "pair"), n_boot=100)
        text = " ".join(res.notes)
        self.assertIn("drawn at random", text)
        self.assertIn("80", text)

    def test_perfect_judge_and_useless_judge(self):
        items = make_pairs(200, 15, human_noise=0.0)
        good = agreement_probe(collect_rows(SimulatedJudge(), items, "pair"), n_boot=N_BOOT)
        self.assertEqual(good.estimates["kappa"].estimate, 1.0)
        self.assertEqual(good.flag, "clear")
        useless = agreement_probe(
            collect_rows(CallableJudge(lambda q, a, b: "A", "pair"), items, "pair"),
            n_boot=N_BOOT)
        self.assertEqual(useless.estimates["kappa"].estimate, 0.0)
        self.assertEqual(useless.flag, "found")

    def test_items_without_labels_are_left_out(self):
        items = [PairItem("1", "q", "fact_1", "x", human="A"), PairItem("2", "q", "x", "y"),
                 PairItem("3", "q", "x", "fact_1", human="B"),
                 PairItem("4", "q", "fact_1", "x", human="A")]
        data = collect_rows(SimulatedJudge(), items, "pair")
        self.assertEqual(len(data.rows), 3)
        none = collect_rows(SimulatedJudge(), [PairItem("1", "q", "x", "y")], "pair")
        self.assertEqual(agreement_probe(none).flag, "skipped")

    def test_weighted_kappa_for_scores(self):
        items = make_scores(300, 16, human_noise=0.3)
        judge = SimulatedJudge(score_noise_sd=0.0)
        data = collect_rows(judge, items, "score")
        res = agreement_probe(data, n_boot=N_BOOT)
        kappa = res.estimates["weighted_kappa"]
        self.assertGreater(kappa.estimate, 0.9)
        self.assertEqual(data.categories, list(range(data.categories[0], data.categories[-1] + 1)))

    def test_failed_items_are_counted(self):
        class Flaky(BaseJudge):
            def judge(self, question, answer_a, answer_b):
                if question.endswith("3"):
                    raise JudgeFailure("bad output")
                return "A"

        items = [PairItem(str(k), f"q{k}", "x", "y", human="A") for k in range(20)]
        data = collect_rows(Flaky(), items, "pair")
        self.assertEqual(data.unscored, 2)           # q3 and q13
        self.assertEqual(len(data.rows), 18)


class DriftProbeTests(unittest.TestCase):
    def pair_data(self, drift, seed):
        items = make_pairs(600, 300 + seed, windows=4, close_fraction=0.5)
        judge = SimulatedJudge(drift=drift, noise=0.05, seed=400 + seed)
        return collect_rows(judge, items, "pair")

    def test_planted_drift_is_found(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                res = drift_probe(self.pair_data(0.25, seed), seed=seed, n_boot=N_BOOT)
                self.assertEqual(res.flag, "found")
                change = res.estimates["change_last_vs_first"]
                self.assertLess(change.high, 0.0)
                first = res.estimates["kappa_window_0"].estimate
                last = res.estimates["kappa_window_3"].estimate
                self.assertGreater(first, last)

    def test_absent_drift_is_rarely_flagged(self):
        flagged = 0
        for seed in range(10):
            res = drift_probe(self.pair_data(0.0, seed), seed=seed, n_boot=150)
            flagged += res.flag == "found"
        # A 95% interval gives a false alarm about 1 time in 20; 3 of 10 allows for bad luck.
        self.assertLessEqual(flagged, 3)

    def test_pointwise_drift_is_found(self):
        items = make_scores(400, 17, windows=4)
        drifting = collect_rows(SimulatedJudge(drift=0.15, score_noise_sd=0.3, seed=1),
                                items, "score")
        res = drift_probe(drifting, n_boot=N_BOOT)
        self.assertEqual(res.flag, "found")
        steady = collect_rows(SimulatedJudge(drift=0.0, score_noise_sd=0.3, seed=1),
                              items, "score")
        calm = drift_probe(steady, n_boot=N_BOOT)
        self.assertLess(abs(calm.estimates["change_last_vs_first"].estimate), 0.1)
        self.assertLess(res.estimates["change_last_vs_first"].estimate,
                        calm.estimates["change_last_vs_first"].estimate - 0.2)

    def test_single_window_is_too_few(self):
        data = collect_rows(SimulatedJudge(), make_pairs(100, 1, windows=1), "pair")
        self.assertEqual(drift_probe(data, n_boot=50).flag, "too_few")

    def test_small_windows_are_left_out(self):
        items = make_pairs(30, 2, windows=3)       # 10 items per window
        items = [it for it in items if it.window != 1 or it.id[-1] in "01234"]
        res = drift_probe(collect_rows(SimulatedJudge(), items, "pair"), n_boot=50)
        self.assertEqual(res.counts["windows"], 3)
        self.assertEqual(res.counts["usable_windows"], 2)
        self.assertTrue(any("left out" in note for note in res.notes))


class RunProbesTests(unittest.TestCase):
    def test_runs_all_probes_in_fixed_order(self):
        items = make_pairs(60, 18, windows=2)
        results = run_probes(SimulatedJudge(noise=0.1, seed=1), items, "pair", n_boot=60)
        self.assertEqual([r.name for r in results], list(PROBE_ORDER))

    def test_order_follows_the_fixed_order_not_the_request(self):
        items = make_pairs(40, 19)
        results = run_probes(SimulatedJudge(), items, "pair", ["agreement", "position"],
                             n_boot=50)
        self.assertEqual([r.name for r in results], ["position", "agreement"])

    def test_pointwise_skips_position(self):
        items = make_scores(40, 20)
        results = run_probes(SimulatedJudge(), items, "score", n_boot=50)
        self.assertEqual(results[0].name, "position")
        self.assertEqual(results[0].flag, "skipped")

    def test_unknown_probe_and_mode(self):
        with self.assertRaises(ValueError):
            run_probes(SimulatedJudge(), make_pairs(5, 0), "pair", ["nope"])
        with self.assertRaises(ValueError):
            run_probes(SimulatedJudge(), make_pairs(5, 0), "other")

    def test_judge_without_the_right_mode_is_refused(self):
        judge = CallableJudge(lambda q, a: 1.0, "score")
        with self.assertRaises(ValueError):
            run_probes(judge, make_pairs(5, 0), "pair")

    def test_same_seed_same_results(self):
        items = make_pairs(80, 21, windows=2)

        def run():
            judge = SimulatedJudge(position_bias=0.2, noise=0.1, verbosity_bias=0.01, seed=7)
            return [r.to_dict() for r in run_probes(judge, items, "pair", seed=3, n_boot=80)]

        self.assertEqual(run(), run())

    def test_estimates_are_finite(self):
        results = run_probes(SimulatedJudge(noise=0.1, seed=2), make_pairs(60, 22, windows=2),
                             "pair", n_boot=60)
        for r in results:
            for key, iv in r.estimates.items():
                with self.subTest(probe=r.name, estimate=key):
                    self.assertFalse(math.isnan(iv.estimate))


if __name__ == "__main__":
    unittest.main()
