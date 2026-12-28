"""Project 2: the metrics against values worked out by hand."""

import importlib
import random
import unittest
from fractions import Fraction

metrics = importlib.import_module("projects.02-hybrid-search.metrics")
TEN = [f"s{i}" for i in range(1, 11)]


class RankingTest(unittest.TestCase):
    def test_recall(self) -> None:
        cases = [
            ("two of three", TEN, {"s1", "s10", "x"}, 2 / 3),
            ("rank 11 is too late", [*TEN, "x"], {"x"}, 0.0),
            ("rank 10 counts", TEN, {"s10"}, 1.0),
            ("short list, divided by all relevant", ["s1"], {"s1", "x", "y", "z"}, 0.25),
            ("empty list", [], {"x"}, 0.0),
        ]
        for name, ranked, relevant, expected in cases:
            with self.subTest(name):
                self.assertEqual(metrics.recall_at(10, ranked, relevant), expected)

    def test_ndcg(self) -> None:
        # Discounts: rank 1: 1, rank 2: 1/log2(3) = 0.63093, rank 3: 1/log2(4) = 0.5, rank 10: 1/log2(11) = 0.28906.
        cases = [
            ("first", TEN, {"s1"}, 1.0),
            ("second", TEN, {"s2"}, 0.63093),
            ("third", TEN, {"s3"}, 0.5),
            ("tenth", TEN, {"s10"}, 0.28906),
            ("eleventh", [*TEN, "x"], {"x"}, 0.0),
            ("ranks 1 and 3: 1.5 / 1.63093", TEN, {"s1", "s3"}, 0.91972),
            ("rank 1, one never found: 1 / 1.63093", TEN, {"s1", "x"}, 0.61315),
            ("best order of three", TEN, {"s1", "s2", "s3"}, 1.0),
            ("short list, best order counts all three: 0.63093 / 2.13093", ["a", "s1"], {"s1", "x", "y"}, 0.29608),
            ("empty list", [], {"x"}, 0.0),
        ]
        for name, ranked, relevant, expected in cases:
            with self.subTest(name):
                self.assertAlmostEqual(metrics.ndcg_at(10, ranked, relevant), expected, places=5)

    def test_more_relevant_sentences_than_places(self) -> None:
        self.assertEqual(metrics.ndcg_at(2, ["a", "b"], {"a", "b", "c"}), 1.0)
        self.assertEqual(metrics.recall_at(2, ["a", "b", "c"], {"a", "b", "c", "d"}), 0.5)

    def test_no_relevant_sentence_is_undefined(self) -> None:
        for score in (metrics.recall_at, metrics.ndcg_at):
            for ranked in (TEN, []):
                with self.subTest(score=score.__name__, ranked=len(ranked)), self.assertRaises(metrics.UndefinedScore):
                    score(10, ranked, set())

    def test_bad_input(self) -> None:
        for score in (metrics.recall_at, metrics.ndcg_at):
            with self.assertRaisesRegex(ValueError, "twice"):
                score(10, ["a", "a"], {"a"})
            with self.assertRaisesRegex(ValueError, "k must"):
                score(0, ["a"], {"a"})


class PercentileTest(unittest.TestCase):
    def test_positions(self) -> None:
        shuffled = random.Random(1).sample(range(10_000), 10_000)
        self.assertEqual(metrics.percentile_95(shuffled), (250, 9749))  # 250 values below, 250 above
        self.assertEqual(metrics.percentile_95(range(1000)), (25, 974))
        self.assertEqual(metrics.percentile_95(range(79)), (1, 77))  # 0.025 * 79 = 1.975, rounded down
        self.assertEqual(metrics.percentile_95(range(39)), (0, 38))
        self.assertEqual(metrics.percentile_95([5]), (5, 5))


class BootstrapTest(unittest.TestCase):
    def test_defaults_are_those_of_the_plan(self) -> None:
        self.assertEqual((metrics.RESAMPLES, metrics.SEED), (10_000, 20261228))

    def test_against_a_plain_version_in_exact_numbers(self) -> None:
        values = [0.0, 0.25, 0.5, 1.0, -0.5, 0.75, 0.125]
        rng = random.Random(7)
        means = []
        for _ in range(400):
            total = Fraction(0)
            for _ in range(7):
                total += Fraction(values[int(rng.random() * 7)])
            means.append(float(total) / 7)
        means.sort()
        expected = metrics.Estimate(2.125 / 7, means[10], means[389])
        self.assertEqual(metrics.bootstrap_mean(values, resamples=400, seed=7), expected)

    def test_known_width(self) -> None:
        # 400 values of 0 and 1: the standard error is 0.5 / sqrt(400) = 0.025, so the interval is about 0.5 +- 0.049.
        found = metrics.bootstrap_mean([0.0, 1.0] * 200, resamples=2000)
        self.assertAlmostEqual(found.low, 0.451, delta=0.006)
        self.assertAlmostEqual(found.high, 0.549, delta=0.006)

    def test_a_constant_gain_has_no_width(self) -> None:
        # The claims differ a lot and the gain does not, so only an unpaired draw gives a width.
        baseline = {str(i): i / 64 for i in range(32)}
        system = {claim: score + 0.25 for claim, score in baseline.items()}
        self.assertEqual(metrics.paired_gain(system, baseline, resamples=200), metrics.Estimate(0.25, 0.25, 0.25))

    def test_gain_is_system_minus_baseline_in_any_order(self) -> None:
        system = {"1": 1.0, "2": 0.5, "3": 0.0, "10": 0.25}
        baseline = {"1": 0.0, "2": 0.5, "3": 0.25, "10": 0.0}
        found = metrics.paired_gain(system, baseline, resamples=200)
        self.assertEqual(found.mean, 0.25)
        self.assertLess(found.low, found.high)
        reordered = dict(reversed(system.items())), dict(reversed(baseline.items()))
        self.assertEqual(metrics.paired_gain(*reordered, resamples=200), found)

    def test_different_claims_or_none(self) -> None:
        with self.assertRaisesRegex(ValueError, "same claims"):
            metrics.paired_gain({"1": 1.0}, {"1": 1.0, "2": 0.0})
        with self.assertRaisesRegex(ValueError, "no values"):
            metrics.bootstrap_mean([])


class WilsonTest(unittest.TestCase):
    def test_known_values(self) -> None:
        # 8 of 10 is in eval/README.md. For 0 of 10 the formula shrinks to z^2 / (10 + z^2) = 3.8415 / 13.8415.
        for successes, total, low, high in (
            (8, 10, 0.4902, 0.9433),
            (0, 10, 0.0, 0.2775),
            (10, 10, 0.7225, 1.0),
            (50, 100, 0.4038, 0.5962),
        ):
            with self.subTest(successes=successes, total=total):
                found = metrics.wilson_interval(successes, total)
                self.assertAlmostEqual(found[0], low, places=4)
                self.assertAlmostEqual(found[1], high, places=4)
                self.assertTrue(0 <= found[0] <= found[1] <= 1)

    def test_bad_counts(self) -> None:
        for successes, total in ((0, 0), (-1, 5), (6, 5)):
            with self.subTest(successes=successes, total=total), self.assertRaises(ValueError):
                metrics.wilson_interval(successes, total)


if __name__ == "__main__":
    unittest.main()
