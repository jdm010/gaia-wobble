import json
import unittest
from pathlib import Path

import numpy as np
import torch

from gaia_wobble import transformer as T
from gaia_wobble.experiment import simulate
from gaia_wobble.physics import design


def _read_web_export():
    text = Path("web/transformer.js").read_text().strip()
    prefix = "const transformer = "
    assert text.startswith(prefix), text[:40]
    assert text.endswith(";"), text[-20:]
    return json.loads(text[len(prefix) : -1])


class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.ckpt = T.load_checkpoint()
        cls.mean = cls.ckpt["mean"].numpy()
        cls.std = cls.ckpt["std"].numpy()
        cls.web = _read_web_export()

    def test_web_export_shape_and_real_metrics(self):
        self.assertEqual(list(self.web.keys()), ["accuracy", "recall", "falsePositive", "scores"])
        self.assertEqual(len(self.web["scores"]), 4)
        for key in ("accuracy", "recall", "falsePositive"):
            self.assertGreaterEqual(self.web[key], 0.0)
            self.assertLessEqual(self.web[key], 1.0)
            self.assertAlmostEqual(self.web[key], self.ckpt["metrics"][key], places=12)
        for s in self.web["scores"]:
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 1.0)

        # Metrics are recomputable from the stored untouched-test scores.
        scores = self.ckpt["test_scores"].numpy()
        labels = self.ckpt["test_labels"].numpy()
        self.assertEqual(len(scores), T.N_TEST)
        self.assertEqual(len(labels), T.N_TEST)
        self.assertEqual(int(labels.sum()), T.N_TEST // 2)
        recomputed = T.classification_metrics(scores, labels)
        for key in ("accuracy", "recall", "falsePositive"):
            self.assertAlmostEqual(self.web[key], recomputed[key], places=12)
        # Benchmark baselines live in the same saved report.
        for key in (
            "peakBaseline",
            "mlpBaselineAccuracy",
            "mlpBaselineRecall",
            "mlpBaselineFalsePositive",
        ):
            self.assertGreaterEqual(self.ckpt["metrics"][key], 0.0)
            self.assertLessEqual(self.ckpt["metrics"][key], 1.0)

    def test_demo_scores_match_experiment_order(self):
        scores = T.demo_scores(self.model, self.mean, self.std)
        self.assertEqual(len(scores), len(T.DEMO_CASES))
        for got, want in zip(scores, self.web["scores"]):
            self.assertAlmostEqual(got, want, places=6)
        stored = self.ckpt["demo_scores"].numpy()
        self.assertTrue(np.allclose(scores, stored, atol=1e-9))
        # First case is the strong injected orbit; last is a pure null.
        self.assertGreater(scores[0], 0.9)
        self.assertLess(scores[3], 0.5)

    def test_first_12_scans_are_excluded(self):
        data = simulate(np.random.default_rng(123), 0.8, 770, 0.6, 0.12)
        period, _ = T.search_period(data)
        before = T.sequence(data, period)
        perturbed = data.copy()
        perturbed[3, :12] += 100.0  # corrupt only the first 12 scans
        period2, _ = T.search_period(perturbed)
        after = T.sequence(perturbed, period2)
        self.assertEqual(period, period2)
        np.testing.assert_array_equal(before, after)

    def test_sequence_shape_finite_and_nuisance_removed(self):
        data = simulate(np.random.default_rng(123), 0.8, 770, 0.6, 0.12)
        period = 770.0
        seq = T.sequence(data, period)
        self.assertEqual(seq.shape, (96 - 12, 12))
        self.assertEqual(seq.shape[1], len(T.FEATURES))
        self.assertTrue(np.all(np.isfinite(seq)))
        self.assertGreaterEqual(seq[:, 9].min(), -T.CLIP_Z)
        self.assertLessEqual(seq[:, 9].max(), T.CLIP_Z)

        # Channels 9/10 are the weighted residuals (in units of err) after
        # projecting out the 5 linear nuisance terms, and then also the 4
        # orbital terms at the supplied period; recompute independently.
        later = data[:, 12:]
        t, th, pf, y, err = later
        Q = np.linalg.qr(design(t, th, pf) / err[:, None])[0]
        z = y / err
        z_null = z - Q @ (Q.T @ z)  # linear nuisance removed
        np.testing.assert_allclose(seq[:, 9], np.clip(z_null, -T.CLIP_Z, T.CLIP_Z), atol=1e-5)
        phi = 2 * np.pi * t / period
        s, c = np.sin(th), np.cos(th)
        B = (
            np.column_stack([np.cos(phi) * s, np.cos(phi) * c, np.sin(phi) * s, np.sin(phi) * c])
            / err[:, None]
        )
        B = B - Q @ (Q.T @ B)
        z_orb = z_null - B @ np.linalg.lstsq(B, z_null, rcond=None)[0]
        np.testing.assert_allclose(seq[:, 10], np.clip(z_orb, -T.CLIP_Z, T.CLIP_Z), atol=1e-5)
        # Without clipping, the nuisance-only residual is orthogonal to the
        # linear basis in weighted space: (A0 / err)^T z_null == 0.
        unclipped = np.abs(z_null) < T.CLIP_Z
        self.assertGreater(int(unclipped.sum()), len(t) // 2)
        A0 = design(t, th, pf) / err[:, None]
        self.assertLess(float(np.max(np.abs(A0.T @ z_null))), 1e-8)

    def test_model_scores_are_probabilities_and_batch_consistent(self):
        data = simulate(np.random.default_rng(123), 0.8, 770, 0.6, 0.12)
        seq = T.sequence_for_data(data)
        single = T.score_sequences(self.model, self.mean, self.std, [seq])
        pair = T.score_sequences(self.model, self.mean, self.std, [seq, seq])
        self.assertEqual(single.shape, (1,))
        self.assertGreater(single[0], 0.0)
        self.assertLess(single[0], 1.0)
        np.testing.assert_allclose(pair, [single[0], single[0]], rtol=0, atol=1e-6)
        # eval mode: no parameter updates and deterministic output
        before = [p.detach().clone() for p in self.model.parameters()]
        self.assertEqual(T.score_data(self.model, self.mean, self.std, data), float(single[0]))
        for b, p in zip(before, self.model.parameters()):
            self.assertTrue(torch.equal(b, p))


if __name__ == "__main__":
    unittest.main()
