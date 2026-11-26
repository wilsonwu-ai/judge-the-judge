import math
import random
import unittest

from judge_the_judge.stats import (Interval, bootstrap_difference, bootstrap_interval,
                                   cohens_kappa, mean, percentile, weighted_kappa)


def expand(table):
    """Turn {(rater1, rater2): count} into two label lists."""
    first, second = [], []
    for (x, y), count in table.items():
        first += [x] * count
        second += [y] * count
    return first, second


class KappaTests(unittest.TestCase):
    def test_two_by_two_hand_worked(self):
        # Rater 1 says A and rater 2 says A on 20 items, and so on. 50 items in all.
        table = {("A", "A"): 20, ("A", "B"): 5, ("B", "A"): 10, ("B", "B"): 15}
        first, second = expand(table)
        n = sum(table.values())
        observed = (table[("A", "A")] + table[("B", "B")]) / n
        first_a = (table[("A", "A")] + table[("A", "B")]) / n
        second_a = (table[("A", "A")] + table[("B", "A")]) / n
        chance = first_a * second_a + (1 - first_a) * (1 - second_a)
        expected = (observed - chance) / (1 - chance)
        self.assertAlmostEqual(cohens_kappa(first, second), expected, places=12)
        # Worked by hand: observed 0.7, chance 0.5, so kappa is 0.2 / 0.5.
        self.assertAlmostEqual(expected, 0.4, places=12)

    def test_perfect_and_opposite(self):
        self.assertEqual(cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]), 1.0)
        self.assertAlmostEqual(cohens_kappa(["A", "B", "A", "B"], ["B", "A", "B", "A"]), -1.0)

    def test_single_label_edge_case(self):
        self.assertEqual(cohens_kappa(["A"] * 5, ["A"] * 5), 1.0)
        self.assertEqual(cohens_kappa(["A"] * 5, ["B"] * 5), 0.0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            cohens_kappa(["A"], ["A", "B"])
        with self.assertRaises(ValueError):
            cohens_kappa([], [])

    def test_weighted_kappa_hand_worked(self):
        first = [1, 2, 3, 3, 2, 1]
        second = [1, 2, 3, 2, 3, 1]
        # Two of six pairs are one step apart. Both raters use each of 1, 2, 3 twice.
        # Linear weights: observed disagreement = 2 * 0.5 / 6; expected = 4 / 9.
        observed = 2 * 0.5 / 6
        expected_dis = 4 * 0.5 / 9 + 2 * 1.0 / 9
        self.assertAlmostEqual(weighted_kappa(first, second, [1, 2, 3], "linear"),
                               1 - observed / expected_dis, places=12)
        self.assertAlmostEqual(weighted_kappa(first, second, [1, 2, 3], "linear"), 0.625,
                               places=12)
        # Quadratic weights: one step = 0.25, two steps = 1.
        observed_q = 2 * 0.25 / 6
        expected_q = 4 * 0.25 / 9 + 2 * 1.0 / 9
        self.assertAlmostEqual(weighted_kappa(first, second, [1, 2, 3], "quadratic"),
                               1 - observed_q / expected_q, places=12)
        self.assertAlmostEqual(weighted_kappa(first, second, [1, 2, 3], "quadratic"), 0.75,
                               places=12)

    def test_weighted_equals_plain_for_two_categories(self):
        rng = random.Random(5)
        first = [rng.randint(0, 1) for _ in range(80)]
        second = [x if rng.random() < 0.7 else 1 - x for x in first]
        for weights in ("linear", "quadratic"):
            self.assertAlmostEqual(weighted_kappa(first, second, [0, 1], weights),
                                   cohens_kappa(first, second), places=12)

    def test_weighted_punishes_far_misses_more(self):
        truth = [1, 2, 3, 4, 5] * 4
        near = [min(5, x + 1) if i % 2 == 0 else x for i, x in enumerate(truth)]
        far = [6 - x if i % 2 == 0 else x for i, x in enumerate(truth)]
        cats = [1, 2, 3, 4, 5]
        self.assertGreater(weighted_kappa(truth, near, cats), weighted_kappa(truth, far, cats))

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            weighted_kappa([1, 2], [1, 2], weights="cubic")


class PercentileTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertAlmostEqual(percentile([0, 10], 0.25), 2.5)
        self.assertEqual(percentile([4, 4, 4], 0.9), 4)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile([], 0.5)


class BootstrapTests(unittest.TestCase):
    def test_estimate_is_the_plain_statistic(self):
        data = [1.0] * 30 + [0.0] * 70
        iv = bootstrap_interval(data, mean, n_boot=300, seed=1)
        self.assertEqual(iv.estimate, 0.3)
        self.assertLess(iv.low, 0.3)
        self.assertGreater(iv.high, 0.3)
        self.assertEqual(iv.n, 100)

    def test_deterministic_under_a_seed(self):
        data = [1.0] * 12 + [0.0] * 18
        a = bootstrap_interval(data, mean, n_boot=200, seed=9)
        b = bootstrap_interval(data, mean, n_boot=200, seed=9)
        c = bootstrap_interval(data, mean, n_boot=200, seed=10)
        self.assertEqual(a, b)
        self.assertNotEqual((a.low, a.high), (c.low, c.high))

    def test_widens_as_n_shrinks(self):
        rng = random.Random(7)
        population = [1.0 if rng.random() < 0.4 else 0.0 for _ in range(400)]
        small = bootstrap_interval(population[:40], mean, n_boot=400, seed=3)
        large = bootstrap_interval(population, mean, n_boot=400, seed=3)
        self.assertGreater(small.half_width, large.half_width)

    def test_constant_data_has_zero_width(self):
        iv = bootstrap_interval([0.5] * 50, mean, n_boot=100, seed=0)
        self.assertEqual((iv.low, iv.high), (0.5, 0.5))
        self.assertTrue(iv.covers(0.5))

    def test_empty_data_gives_nan(self):
        iv = bootstrap_interval([], mean)
        self.assertTrue(math.isnan(iv.estimate))
        self.assertFalse(iv.covers(0.0))
        self.assertEqual(iv.fmt(), "n/a")

    def test_difference_sign_and_size(self):
        high = [1.0] * 45 + [0.0] * 5
        low = [1.0] * 10 + [0.0] * 40
        iv = bootstrap_difference(high, low, mean, n_boot=300, seed=2)
        self.assertAlmostEqual(iv.estimate, 0.9 - 0.2)
        self.assertGreater(iv.low, 0.0)

    def test_interval_helpers(self):
        iv = Interval(0.6, 0.5, 0.8, 10)
        self.assertAlmostEqual(iv.half_width, 0.15)
        self.assertAlmostEqual(iv.shifted(-0.5).low, 0.0)
        scaled = iv.scaled(-2.0)
        self.assertAlmostEqual(scaled.low, -1.6)
        self.assertAlmostEqual(scaled.high, -1.0)
        self.assertEqual(iv.to_dict()["n"], 10)


if __name__ == "__main__":
    unittest.main()
