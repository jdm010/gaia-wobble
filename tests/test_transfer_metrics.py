"""Tests for the threshold transfer metrics."""

import json
import math
import unittest

import numpy as np

from gaia_wobble import transfer_metrics as tm


class ThresholdTests(unittest.TestCase):
    def test_default_alpha_is_conservative_order_statistic(self):
        # n=99, alpha=.02: m=floor(.02*100)=2 -> second largest null score.
        scores = list(range(1, 100))
        self.assertEqual(tm.threshold(scores), 98.0)
        self.assertIsInstance(tm.threshold(scores), float)

    def test_boundary_sample_sizes(self):
        # n=49 is the smallest n for which m >= 1 at alpha=.02.
        self.assertEqual(tm.threshold(list(range(49))), 48.0)
        self.assertEqual(tm.threshold(list(range(48))), float("inf"))
        self.assertTrue(math.isinf(tm.threshold([1.0, 2.0])))

    def test_alpha_and_order_statistic(self):
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        # n=5: alpha=.5 -> m=floor(.5*6)=3 -> third largest = 30.
        self.assertEqual(tm.threshold(values, 0.5), 30.0)
        # alpha=.2 -> m=floor(1.2)=1 -> largest.
        self.assertEqual(tm.threshold(values, 0.2), 50.0)
        # alpha=.8 -> m=floor(4.8)=4 -> second smallest.
        self.assertEqual(tm.threshold(values, 0.8), 20.0)

    def test_order_does_not_matter_and_ties_are_allowed(self):
        self.assertEqual(tm.threshold([5, 1, 5, 1, 5], 0.5), 5.0)
        self.assertEqual(tm.threshold(np.array([3, 1, 2]), 0.25), 3.0)

    def test_accepts_numpy_and_float_values(self):
        got = tm.threshold(np.array([0.1, 0.2, 0.3, 0.4]), 0.2)
        self.assertEqual(got, 0.4)

    def test_invalid_null_scores(self):
        for bad in (
            [],
            [1.0, float("nan")],
            [1.0, float("inf")],
            [[1.0, 2.0]],
            1.0,
            "123",
            [True, False],
            [1, "2"],
            None,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tm.threshold(bad)

    def test_invalid_alpha(self):
        for alpha in (0, 1, -0.1, 1.1, float("nan"), float("inf"), True, "0.05", None, [0.05]):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    tm.threshold([1.0, 2.0, 3.0], alpha)


class ClassifyTests(unittest.TestCase):
    def test_strictly_greater(self):
        flags = tm.classify([0.2, 0.5, 0.8], 0.5)
        self.assertEqual(flags, [False, False, True])
        self.assertTrue(all(isinstance(v, bool) for v in flags))

    def test_infinite_threshold_flags_nothing(self):
        self.assertEqual(tm.classify([1.0, 100.0], float("inf")), [False, False])
        self.assertEqual(tm.classify([1.0, 100.0], float("-inf")), [True, True])

    def test_cut_can_be_infinite_from_threshold(self):
        self.assertEqual(tm.classify([1.0, 2.0], float("inf")), [False, False])
        self.assertEqual(tm.classify([1.0, 2.0], float("-inf")), [True, True])
        cut = tm.threshold([1.0, 2.0])  # +inf at alpha=.02 for n=2
        result = tm.metrics([0, 1], [0.1, 0.9], cut)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fpr"], 0.0)
        self.assertEqual(result["tpr"], 0.0)

    def test_numpy_inputs(self):
        flags = tm.classify(np.array([0.1, 0.3]), np.float64(0.3))
        self.assertEqual(flags, [False, False])

    def test_invalid_inputs(self):
        for scores in ([], [float("nan")], [1.0, float("inf")], [[0.1]], "0.5", [True], None):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    tm.classify(scores, 0.5)
        for cut in (float("nan"), True, None, "0.5", [0.5]):
            with self.subTest(cut=cut):
                with self.assertRaises(ValueError):
                    tm.classify([0.1, 0.2], cut)


class MetricsTests(unittest.TestCase):
    def test_known_metrics_and_auc(self):
        result = tm.metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 0.4)
        self.assertEqual(
            set(result), {"auc", "fpr", "tpr", "fp", "tp", "neg", "pos", "fpr_ci", "tpr_ci"}
        )
        self.assertAlmostEqual(result["auc"], 0.75, places=15)
        self.assertAlmostEqual(result["fpr"], 0.0, places=15)
        self.assertAlmostEqual(result["tpr"], 0.5, places=15)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["neg"], 2)
        self.assertEqual(result["pos"], 2)
        self.assertEqual(result["fpr_ci"][0], 0.0)
        self.assertGreater(result["fpr_ci"][1], 0.0)
        self.assertAlmostEqual(result["tpr_ci"][1], 0.9054687942657693, places=12)
        self.assertLess(result["tpr_ci"][0], 0.5)
        self.assertLess(0.5, result["tpr_ci"][1])

    def test_cut_is_strict_and_counts_false_positives(self):
        result = tm.metrics([1, 0, 0, 0], [0.9, 0.5, 0.5, 0.4], 0.5)
        # Only 0.9 is strictly above 0.5; equal scores are not flagged.
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertAlmostEqual(result["tpr"], 1.0)
        self.assertAlmostEqual(result["fpr"], 0.0)

        result = tm.metrics([1, 0, 0, 0], [0.9, 0.51, 0.5, 0.4], 0.5)
        self.assertEqual(result["fp"], 1)
        self.assertAlmostEqual(result["fpr"], 1.0 / 3.0)

    def test_auc_ties_get_half_credit(self):
        result = tm.metrics([0, 1], [0.5, 0.5], 0.5)
        self.assertAlmostEqual(result["auc"], 0.5, places=15)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 0)

        mixed = tm.metrics([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.9], 0.5)
        # Pairs: pos .5: beats .2, ties .5 (0.5), beats? no vs none.
        # pos .9 beats both negatives. Total 1 + 0.5 + 2 = 3.5 / 4.
        self.assertAlmostEqual(mixed["auc"], 0.875, places=15)

    def test_auc_perfect_and_reversed(self):
        self.assertEqual(tm.metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)["auc"], 1.0)
        self.assertEqual(tm.metrics([0, 0, 1, 1], [0.8, 0.9, 0.1, 0.2], 0.5)["auc"], 0.0)

    def test_wilson_interval_matches_closed_form(self):
        # One positive and 1400 negatives; 58 negatives exceed the cut.
        labels = [0] * 1400 + [1]
        scores = [1.0] * 58 + [0.0] * 1342 + [1.0]
        result = tm.metrics(labels, scores, 0.5)
        self.assertEqual(result["fp"], 58)
        self.assertEqual(result["neg"], 1400)
        self.assertAlmostEqual(result["fpr"], 58 / 1400, places=15)
        z = tm.WILSON_Z
        p = 58 / 1400
        n = 1400
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n**2)) / denom
        self.assertAlmostEqual(result["fpr_ci"][0], centre - margin, places=12)
        self.assertAlmostEqual(result["fpr_ci"][1], centre + margin, places=12)
        self.assertLessEqual(result["fpr_ci"][0], result["fpr"])
        self.assertLessEqual(result["fpr"], result["fpr_ci"][1])
        self.assertEqual(result["tpr_ci"][1], 1.0)

    def test_wilson_boundaries(self):
        result = tm.metrics([0] * 200 + [1] * 200, [0.0] * 200 + [1.0] * 200, 0.5)
        self.assertEqual(result["fpr"], 0.0)
        self.assertEqual(result["fpr_ci"][0], 0.0)
        self.assertGreater(result["fpr_ci"][1], 0.0)
        self.assertLess(result["fpr_ci"][1], 0.03)
        self.assertEqual(result["tpr"], 1.0)
        self.assertEqual(result["tpr_ci"][1], 1.0)
        self.assertLess(result["tpr_ci"][0], 1.0)

    def test_result_is_json_native(self):
        result = tm.metrics(np.array([0, 1, 1]), np.array([0.2, 0.7, 0.9]), 0.5)
        for key in ("auc", "fpr", "tpr"):
            self.assertIs(type(result[key]), float)
        for key in ("fp", "tp", "neg", "pos"):
            self.assertIs(type(result[key]), int)
        for key in ("fpr_ci", "tpr_ci"):
            self.assertIs(type(result[key]), list)
            self.assertEqual(len(result[key]), 2)
            self.assertTrue(all(type(v) is float for v in result[key]))
        restored = json.loads(json.dumps(result))
        self.assertEqual(restored, result)

    def test_accepts_booleans_and_float_labels(self):
        a = tm.metrics([False, False, True, True], [0.1, 0.2, 0.8, 0.9], 0.5)
        b = tm.metrics([0.0, 0.0, 1.0, 1.0], [0.1, 0.2, 0.8, 0.9], 0.5)
        self.assertEqual(a, b)

    def test_invalid_labels_scores_and_cut(self):
        bad_labels = (
            [],
            [0, 2],
            [0, 0.5],
            ["0", "1"],
            [0, float("nan")],
            [[0, 1]],
            [0, 0],
            [1, 1],
            None,
        )
        for labels in bad_labels:
            n = 2 if not hasattr(labels, "__len__") or labels is None else len(labels)
            scores = [0.1, 0.2, 0.3, 0.4][: max(n, 1)]
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    tm.metrics(labels, scores, 0.5)

        # Mismatched lengths.
        with self.assertRaises(ValueError):
            tm.metrics([0, 1], [0.1, 0.2, 0.3], 0.5)
        with self.assertRaises(ValueError):
            tm.metrics([0, 1, 1], [0.1, 0.2], 0.5)

        for scores in ([], [0.1], [0.1, float("nan")], [0.1, float("inf")], "01", [[0.1, 0.2]]):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    tm.metrics([0, 1], scores, 0.5)

        for cut in (float("nan"), True, None, "0.5"):
            with self.subTest(cut=cut):
                with self.assertRaises(ValueError):
                    tm.metrics([0, 1], [0.1, 0.9], cut)

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            tm.metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
        with self.assertRaises(ValueError):
            tm.metrics([1, 1, 1], [0.1, 0.2, 0.3], 0.5)


if __name__ == "__main__":
    unittest.main()
