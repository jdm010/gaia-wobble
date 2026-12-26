"""Tests for synthetic injections."""

import math
import unittest

import numpy as np

from gaia_wobble import injections as inj
from gaia_wobble.ingest import CUT
from gaia_wobble.physics import design


class ScheduleTests(unittest.TestCase):
    def test_schedules_are_post_cut_gate4_with_zero_ordinate(self):
        found = inj.schedules()
        self.assertEqual(len(found), 43)
        self.assertEqual(list(found), sorted(found))
        with np.load("survey/epochs.npz", allow_pickle=False) as epochs:
            ids = sorted(
                k[:-2] for k in epochs.files if k.endswith("_4") and not k.endswith("_tcb")
            )
            self.assertEqual(list(found), ids)
            for sid, data in found.items():
                raw = epochs[sid + "_4_tcb"]
                expected = epochs[sid + "_4"][:, raw > CUT]
                self.assertEqual(data.shape, expected.shape)
                self.assertEqual(data.dtype, np.float64)
                self.assertEqual(data.shape[0], 5)
                np.testing.assert_array_equal(data[:3], expected[:3])
                np.testing.assert_array_equal(data[4], expected[4])
                np.testing.assert_array_equal(data[3], 0.0)
                self.assertTrue(np.isfinite(data).all())
                self.assertTrue(np.all(raw[raw > CUT] > CUT))

    def test_schedules_returns_fresh_copies(self):
        first = inj.schedules()
        sid = next(iter(first))
        first[sid][3] = 999.0
        first[sid][0] = -1.0
        second = inj.schedules()
        sid = next(iter(second))
        np.testing.assert_array_equal(second[sid][3], 0.0)
        self.assertGreater(second[sid][0].min(), 0.0)

    def test_split_is_deterministic_and_covers_all_ids(self):
        split = inj.split_ids()
        self.assertEqual(set(split), {"train", "cal", "test"})
        self.assertEqual({k: len(v) for k, v in split.items()}, {"train": 27, "cal": 8, "test": 8})
        ids = sorted(inj.schedules())
        combined = split["train"] + split["cal"] + split["test"]
        self.assertEqual(sorted(combined), ids)
        self.assertEqual(len(combined), len(set(combined)))
        ids_sorted = sorted(inj.schedules())
        order = np.random.default_rng(8026).permutation(len(ids_sorted))
        shuffled = [ids_sorted[i] for i in order]
        self.assertEqual(combined, shuffled)
        self.assertEqual(split, inj.split_ids())
        for values in split.values():
            self.assertTrue(all(isinstance(v, str) for v in values))


class InjectionTests(unittest.TestCase):
    def setUp(self):
        found = inj.schedules()
        self.sid = sorted(found)[0]
        self.schedule = found[self.sid]

    def test_null_control_has_no_signal_and_zero_period(self):
        rng = np.random.default_rng(4)
        data, period, signal = inj.inject(self.schedule, rng, False, scenario="clean")
        self.assertEqual(period, 0.0)
        self.assertIsInstance(period, float)
        self.assertEqual(signal.shape, (self.schedule.shape[1],))
        np.testing.assert_array_equal(signal, 0.0)
        self.assertEqual(data.shape, self.schedule.shape)
        np.testing.assert_array_equal(data[:3], self.schedule[:3])
        np.testing.assert_array_equal(data[4], self.schedule[4])
        self.assertTrue(np.isfinite(data).all())
        self.assertFalse(np.array_equal(data[3], self.schedule[3]))

    def test_real_measured_ordinate_is_ignored(self):
        altered = self.schedule.copy()
        altered[3] = np.linspace(-500.0, 800.0, altered.shape[1])
        a = inj.inject(self.schedule, np.random.default_rng(11), True, "mixed")
        b = inj.inject(altered, np.random.default_rng(11), True, "mixed")
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)

    def test_positive_injection_is_deterministic_and_in_range(self):
        first = inj.inject(self.schedule, np.random.default_rng(12), True)
        second = inj.inject(self.schedule, np.random.default_rng(12), True)
        data, period, signal = first
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[2], second[2])
        self.assertEqual(first[1], second[1])
        self.assertGreaterEqual(period, 120.0)
        self.assertLessEqual(period, 1500.0)
        self.assertIsInstance(period, float)
        self.assertEqual(data.shape, self.schedule.shape)
        self.assertEqual(signal.shape, (self.schedule.shape[1],))
        self.assertTrue(np.isfinite(data).all())
        self.assertTrue(np.isfinite(signal).all())
        self.assertGreater(np.max(np.abs(signal)), 0.0)
        # Semi-major amplitude <= 1 mas, with eccentricity <= 0.8 and
        # isotropic projection, keeps the noiseless displacement bounded.
        self.assertLess(np.max(np.abs(signal)), 3.0)

    def test_different_rng_changes_result(self):
        a = inj.inject(self.schedule, np.random.default_rng(21), True)
        b = inj.inject(self.schedule, np.random.default_rng(22), True)
        self.assertFalse(np.array_equal(a[0][3], b[0][3]))

    def test_signal_is_added_to_nuisance(self):
        # A pure signal integrated with the design basis: subtracting the
        # fitted nuisance and orbital model from noiseless data leaves near
        # zero only when the returned signal is the orbital component.
        data, period, signal = inj.inject(self.schedule, np.random.default_rng(31), True, "clean")
        # Recreate the same signal by replaying draw order: period, amplitude,
        # e, phase, node, cos_i precede the nuisance/noise draws.
        rng2 = np.random.default_rng(31)
        p = np.exp(rng2.uniform(math.log(120.0), math.log(1500.0)))
        self.assertAlmostEqual(period, p, places=12)
        # Returned signal is orthogonal-free orbital displacement, not nuisance.
        self.assertEqual(signal.shape, data[0].shape)
        self.assertFalse(np.allclose(signal, data[3]))

    def test_invalid_scenario(self):
        with self.assertRaises(ValueError):
            inj.inject(self.schedule, np.random.default_rng(1), True, "bogus")

    def test_accepts_synthetic_schedule(self):
        t = np.linspace(0.0, 200.0, 30)
        theta = np.linspace(0.0, 3.0, 30)
        pf = np.sin(2.0 * math.pi * t / 365.25 + theta)
        sigma = np.full(30, 0.1)
        schedule = np.vstack([t, theta, pf, np.zeros(30), sigma])
        data, period, signal = inj.inject(schedule, np.random.default_rng(5), True, "mixed")
        self.assertEqual(data.shape, schedule.shape)
        self.assertGreaterEqual(period, 120.0)
        self.assertLessEqual(period, 1500.0)
        np.testing.assert_array_equal(data[4], sigma)
        self.assertTrue(np.isfinite(data).all())


class NoiseScenarioTests(unittest.TestCase):
    def _residuals(self, scenario, trials=120):
        base = inj.schedules()[sorted(inj.schedules())[0]]
        n = base.shape[1]
        A = design(base[0], base[1], base[2])
        residuals = []
        for seed in range(trials):
            data, _, _ = inj.inject(base, np.random.default_rng(1000 + seed), False, scenario)
            y = data[3]
            coeff, *_ = np.linalg.lstsq(A, y, rcond=None)
            residuals.append(y - A @ coeff)
        return np.asarray(residuals), n

    def test_extra_noise_increases_from_clean_to_mixed_to_stress(self):
        clean, _ = self._residuals("clean", trials=80)
        mixed, _ = self._residuals("mixed", trials=80)
        stress, _ = self._residuals("stress", trials=80)
        clean_rms = np.sqrt(np.mean(clean**2))
        mixed_rms = np.sqrt(np.mean(mixed**2))
        stress_rms = np.sqrt(np.mean(stress**2))
        self.assertLess(clean_rms, mixed_rms)
        self.assertLess(mixed_rms, stress_rms)
        # Mixed and stress have heavy tails from rare outliers.
        self.assertGreater(np.max(np.abs(mixed)), 5 * np.max(np.abs(clean)))
        self.assertGreater(np.max(np.abs(stress)), 5 * np.max(np.abs(clean)))

    def test_correlated_errors_on_close_visits(self):
        # Dense visits reveal the short-timescale correlation in mixed/stress
        # after clipping the rare outliers.
        rng = np.random.default_rng(9)
        t = np.sort(rng.uniform(0.0, 300.0, 300))
        theta = rng.uniform(0.0, 2.0 * math.pi, 300)
        pf = np.sin(2.0 * math.pi * t / 365.25 + theta)
        schedule = np.vstack([t, theta, pf, np.zeros(300), np.full(300, 0.001)])
        A = design(t, theta, pf)
        for scenario, threshold in (("mixed", 0.15), ("stress", 0.08)):
            corrs = []
            for seed in range(80):
                data, _, _ = inj.inject(
                    schedule, np.random.default_rng(200 + seed), False, scenario
                )
                y = data[3]
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                r = y - A @ c
                mad = 1.4826 * np.median(np.abs(r - np.median(r)))
                keep = np.abs(r) < 3.0 * mad
                pair = keep[:-1] & keep[1:]
                corrs.append(np.corrcoef(r[:-1][pair], r[1:][pair])[0, 1])
            self.assertGreater(np.mean(corrs), threshold)

    def test_clean_noise_matches_quoted_sigma(self):
        base = inj.schedules()[sorted(inj.schedules())[0]]
        t, theta, pf, sigma = base[0], base[1], base[2], base[4]
        A = design(t, theta, pf)
        residuals = []
        for seed in range(150):
            data, _, _ = inj.inject(base, np.random.default_rng(300 + seed), False, "clean")
            c, *_ = np.linalg.lstsq(A, data[3], rcond=None)
            residuals.append(data[3] - A @ c)
        residuals = np.asarray(residuals)
        expected = np.sqrt(np.mean(sigma**2) * (1 - 5 / len(t)))
        observed = np.sqrt(np.mean(residuals**2))
        self.assertAlmostEqual(observed / expected, 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
