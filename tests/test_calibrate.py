"""Tests for the calibration helpers and exported calibration.js."""

import json
import unittest

import numpy as np
from scipy.special import expit, logit

from gaia_wobble.calibrate import (
    EXPORT,
    brier_score,
    build_split,
    calibrated_probability,
    decision_metrics,
    fit_platt,
    fpr_threshold,
    load_frozen,
)


class CalibrationMathTests(unittest.TestCase):
    def test_calibrated_probability_formula(self):
        raw = np.array([0.1, 0.5, 0.9])
        slope, intercept = 1.7, -0.4
        expected = expit(slope * logit(raw) + intercept)
        np.testing.assert_allclose(
            calibrated_probability(raw, slope, intercept), expected, rtol=0, atol=1e-15
        )

    def test_calibrated_probability_clips_and_is_monotone(self):
        raw = np.array([0.0, 0.2, 0.8, 1.0])
        out = calibrated_probability(raw, 1.2, 0.3)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.all(np.diff(out) > 0))
        self.assertTrue(np.all((out > 0) & (out < 1)))

    def test_fit_platt_recovers_known_logistic(self):
        rng = np.random.default_rng(5)
        x = rng.normal(0.0, 2.0, 8000)
        raw = expit(x)
        true_slope, true_intercept = 1.3, -0.5
        labels = rng.random(x.size) < expit(true_slope * x + true_intercept)
        slope, intercept = fit_platt(raw, labels)
        self.assertAlmostEqual(slope, true_slope, delta=0.15)
        self.assertAlmostEqual(intercept, true_intercept, delta=0.15)

    def test_platt_improves_brier_of_miscalibrated_scores(self):
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 2.0, 8000)
        raw = expit(2.5 * x)  # overconfident probabilities
        labels = (rng.random(x.size) < expit(x)).astype(float)
        slope, intercept = fit_platt(raw, labels)
        self.assertGreater(slope, 0)
        self.assertLess(
            brier_score(calibrated_probability(raw, slope, intercept), labels),
            brier_score(raw, labels),
        )

    def test_fpr_threshold_targets_requested_rate(self):
        negatives = np.arange(600) / 600.0
        threshold = fpr_threshold(negatives, 0.02)
        self.assertAlmostEqual(float(np.mean(negatives >= threshold)), 0.02, places=12)
        threshold = fpr_threshold(negatives[::-1] * 10.0, 0.05)
        self.assertAlmostEqual(float(np.mean(negatives[::-1] * 10.0 >= threshold)), 0.05, places=12)
        self.assertAlmostEqual(fpr_threshold(np.array([3.0]), 0.02), 3.0)

    def test_fpr_threshold_rejects_empty(self):
        with self.assertRaises(ValueError):
            fpr_threshold([], 0.02)

    def test_decision_metrics_and_brier(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 0, 1, 0])
        metrics = decision_metrics(scores, labels, 0.5)
        self.assertEqual(metrics, dict(accuracy=0.5, recall=0.5, fpr=0.5))
        self.assertAlmostEqual(brier_score(scores, labels), 0.325, places=12)
        perfect = decision_metrics(np.array([0.9, 0.1]), np.array([1, 0]), 0.5)
        self.assertEqual(perfect, dict(accuracy=1.0, recall=1.0, fpr=0.0))


class TransformerSplitTests(unittest.TestCase):
    def test_split_uses_frozen_model_and_balanced_labels(self):
        import torch

        torch.set_num_threads(3)
        model, mean, std = load_frozen()
        split = build_split(20261229, 6, model, mean, std)
        np.testing.assert_array_equal(split["labels"], [0, 1, 0, 1, 0, 1])
        self.assertEqual(split["raw"].shape, (6,))
        self.assertEqual(split["peak"].shape, (6,))
        self.assertTrue(np.isfinite(split["raw"]).all())
        self.assertTrue(((split["raw"] >= 0) & (split["raw"] <= 1)).all())
        self.assertTrue(np.isfinite(split["peak"]).all())


class ExportTests(unittest.TestCase):
    def _payload(self):
        text = EXPORT.read_text()
        prefix = "const calibration = "
        self.assertTrue(text.startswith(prefix))
        self.assertTrue(text.rstrip().endswith(";"))
        body = text[len(prefix) :].rstrip()
        self.assertTrue(body.endswith(";"))
        return json.loads(body[:-1])

    def test_export_schema_and_ranges(self):
        self.assertTrue(EXPORT.exists())
        payload = self._payload()
        self.assertEqual(
            list(payload), ["slope", "intercept", "threshold", "raw", "calibrated", "peak"]
        )
        self.assertEqual(list(payload["raw"]), ["accuracy", "recall", "fpr", "brier"])
        self.assertEqual(list(payload["calibrated"]), ["accuracy", "recall", "fpr", "brier"])
        self.assertEqual(list(payload["peak"]), ["accuracy", "recall", "fpr"])
        for key in ("slope", "intercept", "threshold"):
            self.assertIsInstance(payload[key], float)
            self.assertTrue(np.isfinite(payload[key]))
        self.assertGreater(payload["slope"], 0)
        self.assertGreater(payload["threshold"], 0)
        self.assertLess(payload["threshold"], 1)
        for group in ("raw", "calibrated", "peak"):
            for name, value in payload[group].items():
                self.assertIsInstance(value, float, msg=f"{group}.{name}")
                self.assertTrue(0.0 <= value <= 1.0, msg=f"{group}.{name}={value}")

    def test_export_metrics_consistent_with_balanced_evaluation(self):
        # Evaluation has 600 companions and 600 controls, so
        # accuracy = (recall + (1 - fpr)) / 2 for every detector.
        payload = self._payload()
        for group in ("raw", "calibrated", "peak"):
            m = payload[group]
            expected = 0.5 * (m["recall"] + (1.0 - m["fpr"]))
            self.assertAlmostEqual(m["accuracy"], expected, places=12, msg=group)

    def test_export_shows_false_alarm_control(self):
        payload = self._payload()
        self.assertLess(payload["calibrated"]["fpr"], payload["raw"]["fpr"])
        self.assertLess(payload["calibrated"]["fpr"], 0.05)
        self.assertGreater(payload["calibrated"]["brier"], 0)
        self.assertLess(payload["calibrated"]["brier"], payload["raw"]["brier"])


if __name__ == "__main__":
    unittest.main()
