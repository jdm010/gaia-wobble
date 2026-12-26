"""Tests for physics-based circular-orbit posterior clouds."""

import json
import unittest
from pathlib import Path

import numpy as np

from gaia_wobble import uncertainty
from gaia_wobble.experiment import simulate
from gaia_wobble.physics import design, fit


class MarginalisationTests(unittest.TestCase):
    def setUp(self):
        # A strong circular signal leaves no ambiguity about the period.
        self.data = simulate(np.random.default_rng(7), 1.0, 520.0, 0.4, 0.1)
        self.later = self.data[:, 12:]
        self.period = 520.0

    def test_conditional_posterior_matches_direct_gaussian(self):
        t, theta, pf, y, sigma = self.later
        A = design(t, theta, pf, period=self.period)
        base = A[:, :5]
        C = A[:, 5:]
        w = 1.0 / sigma
        Q = np.linalg.qr(base * w[:, None])[0]
        Cp = C * w[:, None]
        Cp = Cp - Q @ (Q.T @ Cp)
        r = y * w - Q @ (Q.T @ (y * w))

        prior_sigma = uncertainty.ORBIT_PRIOR_SIGMA
        precision = Cp.T @ Cp + np.eye(4) / prior_sigma**2
        expected_cov = np.linalg.inv(precision)
        expected_mean = expected_cov @ (Cp.T @ r)

        mean, cov = uncertainty.conditional_posterior(self.later, self.period)
        np.testing.assert_allclose(mean, expected_mean, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(cov, expected_cov, rtol=1e-10, atol=1e-10)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0.0))

    def test_log_marginal_matches_projected_gaussian(self):
        t, theta, pf, y, sigma = self.later
        A = design(t, theta, pf, period=self.period)
        w = 1.0 / sigma
        Q = np.linalg.qr(A[:, :5] * w[:, None])[0]
        Cp = A[:, 5:] * w[:, None]
        Cp = Cp - Q @ (Q.T @ Cp)
        r = y * w - Q @ (Q.T @ (y * w))
        prior_sigma = uncertainty.ORBIT_PRIOR_SIGMA
        M = Cp.T @ Cp + np.eye(4) / prior_sigma**2
        expected = -0.5 * (r @ r - r @ Cp @ np.linalg.solve(M, Cp.T @ r) + np.linalg.slogdet(M)[1])
        got = uncertainty.log_marginal_likelihood(self.later, self.period)
        self.assertAlmostEqual(float(got), float(expected), places=9)

    def test_log_marginal_scalar_and_array_shapes(self):
        one = uncertainty.log_marginal_likelihood(self.later, 520.0)
        many = uncertainty.log_marginal_likelihood(self.later, [400.0, 520.0, 700.0])
        self.assertIsInstance(one, float)
        self.assertEqual(many.shape, (3,))
        self.assertTrue(np.isfinite(many).all())
        self.assertAlmostEqual(one, float(many[1]), places=10)

    def test_proper_prior_is_used(self):
        weak = uncertainty.log_marginal_likelihood(self.later, self.period, prior_sigma=100.0)
        strong = uncertainty.log_marginal_likelihood(self.later, self.period, prior_sigma=0.1)
        self.assertNotAlmostEqual(weak, strong, places=4)
        # Strong prior shrinks conditional coefficients toward zero.
        strong_mean, _ = uncertainty.conditional_posterior(self.later, self.period, prior_sigma=0.1)
        weak_mean, _ = uncertainty.conditional_posterior(self.later, self.period, prior_sigma=100.0)
        self.assertLess(np.linalg.norm(strong_mean), np.linalg.norm(weak_mean))

    def test_rejects_invalid_inputs(self):
        bad = self.later.copy()
        bad[4, 0] = 0.0
        with self.assertRaises(ValueError):
            uncertainty.log_marginal_likelihood(bad, 520.0)
        with self.assertRaises(ValueError):
            uncertainty.log_marginal_likelihood(self.later, -1.0)
        with self.assertRaises(ValueError):
            uncertainty.sample_posterior(self.later, n=0)


class PosteriorSamplingTests(unittest.TestCase):
    def setUp(self):
        self.data = simulate(np.random.default_rng(7), 1.0, 520.0, 0.4, 0.1)
        self.later = self.data[:, 12:]

    def test_period_posterior_is_normalised_and_log_stable(self):
        grid = np.geomspace(300.0, 900.0, 121)
        post = uncertainty.period_posterior(self.later, periods=grid)
        self.assertEqual(post["weights"].shape, grid.shape)
        self.assertTrue(np.isfinite(post["log_marginal"]).all())
        self.assertTrue(np.isfinite(post["log_evidence"]))
        self.assertAlmostEqual(float(post["weights"].sum()), 1.0, places=12)
        np.testing.assert_allclose(post["cdf"][-1], 1.0)
        self.assertTrue(np.all(np.diff(post["cdf"]) >= -1e-15))
        q5, q95 = uncertainty.period_quantiles(post)
        self.assertLess(q5, q95)
        self.assertLess(
            abs(np.median(post["periods"][post["weights"].argmax()]) / 520.0 - 1.0), 0.02
        )

    def test_samples_shape_bounds_and_coverage(self):
        draws = uncertainty.sample_posterior(self.later, n=80, seed=11)
        self.assertEqual(draws.shape, (80, 5))
        self.assertTrue(np.isfinite(draws).all())
        self.assertTrue(np.all(draws[:, 0] >= uncertainty.PERIOD_MIN))
        self.assertTrue(np.all(draws[:, 0] <= uncertainty.PERIOD_MAX))
        median_period = np.median(draws[:, 0])
        self.assertLess(abs(median_period / 520.0 - 1.0), 0.03)

        # Best-fit orbit at a sampled period should resemble the conditional
        # posterior mean; sample scatter should have the posterior scale.
        period = float(draws[40, 0])
        mean, cov = uncertainty.conditional_posterior(self.later, period)
        t, theta, pf, y, sigma = self.later
        coeff, _ = fit(design(t, theta, pf, period=period), y, sigma)
        np.testing.assert_allclose(mean, coeff[5:], atol=0.2)
        self.assertTrue(np.all(np.isfinite(np.sqrt(np.diag(cov)))))

    def test_cloud_reports_central_90_percent(self):
        result = uncertainty.cloud(self.later, n=80, seed=5)
        self.assertEqual(set(result), {"lo", "hi", "samples"})
        arr = np.asarray(result["samples"])
        self.assertEqual(arr.shape, (80, 5))
        q5, q95 = np.percentile(arr[:, 0], [5.0, 95.0])
        self.assertAlmostEqual(result["lo"], q5, places=12)
        self.assertAlmostEqual(result["hi"], q95, places=12)
        self.assertLess(result["lo"], result["hi"])
        # Stratified draws track the continuous posterior quantiles closely.
        post = uncertainty.period_posterior(self.later, periods=uncertainty.period_grid())
        exact = uncertainty.period_quantiles(post)
        self.assertLess(abs(result["lo"] / exact[0] - 1.0), 0.01)
        self.assertLess(abs(result["hi"] / exact[1] - 1.0), 0.01)


class HoldoutIsolationTests(unittest.TestCase):
    def test_held_scans_never_reach_the_fit(self):
        full = simulate(np.random.default_rng(123), 0.8, 770.0, 0.6, 0.12)
        poisoned = full.copy()
        poisoned[:3, :12] = 1e9
        poisoned[3, :12] = np.nan
        poisoned[4, :12] = 1e-12
        np.testing.assert_array_equal(
            uncertainty.later_scans(full, 12),
            uncertainty.later_scans(poisoned, 12),
        )
        altered = full.copy()
        altered[3, :12] += 1000.0
        a = uncertainty.sample_posterior(
            uncertainty.later_scans(full, 12),
            n=12,
            seed=3,
            periods=np.geomspace(400.0, 1200.0, 201),
        )
        b = uncertainty.sample_posterior(
            uncertainty.later_scans(altered, 12),
            n=12,
            seed=3,
            periods=np.geomspace(400.0, 1200.0, 201),
        )
        np.testing.assert_array_equal(a, b)

    def test_demo_cases_reproduce_experiment_simulation_after_holdout(self):
        for config in uncertainty.DEMO_CONFIGS:
            seed, amplitude, period, tilt, noise = config
            expected = simulate(np.random.default_rng(seed), amplitude, period, tilt, noise)[:, 12:]
            np.testing.assert_array_equal(uncertainty.demo_later(config), expected)

    @unittest.skipUnless(
        Path("data/hd81040.raw").exists() or Path("survey/hd.npy").exists(), "HD cache not present"
    )
    def test_hd_case_uses_actual_later_gaia_visits(self):
        data = uncertainty.hd_later()
        self.assertEqual(data.shape, (5, 60))
        self.assertTrue(np.all(data[0] > uncertainty.HD_HELD_DAY))
        self.assertAlmostEqual(float(data[0].min()), 140.518605, places=5)
        self.assertAlmostEqual(float(data[0].max()), 1964.659617, places=5)
        # A tight cloud around the ~1009 d report period, not a prior-wide one.
        post = uncertainty.period_posterior(data)
        q5, q50, q95 = uncertainty.period_quantiles(post, (0.05, 0.5, 0.95))
        self.assertTrue(950.0 < q5 < q50 < q95 < 1080.0)


class ExportTests(unittest.TestCase):
    def test_clouds_file_format_and_content(self):
        path = Path(__file__).resolve().parents[1] / "web" / "clouds.js"
        self.assertTrue(path.exists(), "run uncertainty.py to create web/clouds.js")
        text = path.read_text().strip()
        self.assertTrue(text.startswith("const clouds = "))
        self.assertTrue(text.endswith(";"))
        payload = json.loads(text[len("const clouds = ") : -1])
        self.assertIsInstance(payload, list)
        self.assertEqual(len(payload), 5)
        for item in payload:
            self.assertEqual(list(item), ["lo", "hi", "samples"])
            self.assertIsInstance(item["lo"], float)
            self.assertIsInstance(item["hi"], float)
            self.assertLess(item["lo"], item["hi"])
            self.assertGreaterEqual(item["lo"], uncertainty.PERIOD_MIN)
            self.assertLessEqual(item["hi"], uncertainty.PERIOD_MAX)
            samples = np.asarray(item["samples"], dtype=float)
            self.assertEqual(samples.shape, (80, 5))
            self.assertTrue(np.isfinite(samples).all())
            self.assertTrue(np.all(samples[:, 0] >= uncertainty.PERIOD_MIN))
            self.assertTrue(np.all(samples[:, 0] <= uncertainty.PERIOD_MAX))
            q5, q95 = np.percentile(samples[:, 0], [5.0, 95.0])
            self.assertAlmostEqual(item["lo"], q5, places=8)
            self.assertAlmostEqual(item["hi"], q95, places=8)
        # Order is HD 81040 first, then the four demos.
        medians = [np.median(np.asarray(c["samples"])[:, 0]) for c in payload]
        self.assertTrue(950.0 < medians[0] < 1080.0)
        self.assertTrue(600.0 < medians[1] < 720.0)


if __name__ == "__main__":
    unittest.main()
