import unittest

from judge_the_judge.sample_size import labels_needed, simulate_kappas
from judge_the_judge.stats import percentile


class SimulationTests(unittest.TestCase):
    def test_simulated_kappas_centre_on_the_true_kappa(self):
        kappas = simulate_kappas(400, 0.6, 2, 100, seed=1)
        self.assertEqual(kappas, sorted(kappas))
        average = sum(kappas) / len(kappas)
        # Standard error of the average is about 0.06 / 10; 0.05 is far outside that.
        self.assertAlmostEqual(average, 0.6, delta=0.05)

    def test_three_categories_also_centre_on_the_true_kappa(self):
        kappas = simulate_kappas(400, 0.5, 3, 100, seed=2)
        self.assertAlmostEqual(sum(kappas) / len(kappas), 0.5, delta=0.05)

    def test_more_labels_narrow_the_spread(self):
        def spread(n):
            k = simulate_kappas(n, 0.6, 2, 120, seed=3)
            return percentile(k, 0.975) - percentile(k, 0.025)
        self.assertGreater(spread(50), spread(200))
        self.assertGreater(spread(200), spread(800))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            simulate_kappas(1, 0.6, 2, 10, 0)
        with self.assertRaises(ValueError):
            simulate_kappas(50, 1.0, 2, 10, 0)
        with self.assertRaises(ValueError):
            simulate_kappas(50, 0.6, 1, 10, 0)


class LabelsNeededTests(unittest.TestCase):
    def test_target_is_met_and_reported_honestly(self):
        result = labels_needed(0.15, kappa=0.6, reps=80, seed=4)
        self.assertTrue(result.met)
        self.assertLessEqual(result.achieved_half_width, 0.15)
        self.assertLess(result.kappa_low, 0.6)
        self.assertGreater(result.kappa_high, 0.6)
        # The reported range is half-width wide, up to the stated achieved value.
        self.assertAlmostEqual((result.kappa_high - result.kappa_low) / 2,
                               result.achieved_half_width, places=9)

    def test_narrower_interval_needs_more_labels(self):
        wide = labels_needed(0.2, reps=80, seed=5)
        narrow = labels_needed(0.1, reps=80, seed=5)
        self.assertLess(wide.labels, narrow.labels)
        ratio = narrow.labels / wide.labels
        # Halving the half-width should take roughly four times the labels.
        self.assertGreater(ratio, 2.5)
        self.assertLess(ratio, 6.5)

    def test_deterministic(self):
        self.assertEqual(labels_needed(0.2, reps=50, seed=6), labels_needed(0.2, reps=50, seed=6))

    def test_cap_is_reported_as_not_met(self):
        result = labels_needed(0.01, reps=30, seed=1, max_labels=100)
        self.assertEqual(result.labels, 100)
        self.assertFalse(result.met)

    def test_bad_half_width(self):
        with self.assertRaises(ValueError):
            labels_needed(0.0)


if __name__ == "__main__":
    unittest.main()
