"""Tests for impostor signals."""

import math
import unittest
from unittest import mock

import numpy as np

from gaia_wobble import impostors as imp
from gaia_wobble import injections as inj


def make_schedule(n=120, seed=7):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 2000.0, n))
    theta = rng.uniform(0.0, 2.0 * math.pi, n)
    pf = np.sin(2.0 * math.pi * t / 365.25 + theta)
    sigma = rng.uniform(0.05, 0.2, n)
    return np.vstack([t, theta, pf, np.zeros(n), sigma])


def at_constant_time(theta, time=123.0):
    n = theta.size
    return np.vstack([np.full(n, time), theta, np.zeros(n), np.zeros(n), np.ones(n)])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.schedule = make_schedule()

    def test_quiet_is_exact_zero_and_fresh(self):
        schedule = self.schedule.copy()
        schedule[3] = np.nan  # y must not be read, even for quiet.
        out = imp.mimic(schedule, np.random.default_rng(1), "quiet")
        self.assertEqual(out.shape, (schedule.shape[1],))
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_array_equal(out, 0.0)
        out[:] = 5.0
        second = imp.mimic(schedule, np.random.default_rng(1), "quiet")
        np.testing.assert_array_equal(second, 0.0)

    def test_shapes_dtype_finiteness_and_overlap_range(self):
        for kind in imp.KINDS:
            with self.subTest(kind=kind):
                out = imp.mimic(self.schedule, np.random.default_rng(12), kind)
                self.assertEqual(out.shape, (self.schedule.shape[1],))
                self.assertEqual(out.dtype, np.float64)
                self.assertTrue(np.isfinite(out).all())
                rms = float(np.sqrt(np.mean(out**2)))
                if kind == "quiet":
                    self.assertEqual(rms, 0.0)
                else:
                    self.assertGreaterEqual(rms, imp.AMPLITUDE_RANGE[0] - 1e-12)
                    self.assertLessEqual(rms, imp.AMPLITUDE_RANGE[1] + 1e-12)

    def test_determinism_y_independence_and_no_mutation(self):
        original = self.schedule.copy()
        altered = self.schedule.copy()
        altered[3] = np.linspace(-900.0, 600.0, altered.shape[1])
        changed_with_nan = self.schedule.copy()
        changed_with_nan[3] = np.nan
        for kind in imp.KINDS:
            with self.subTest(kind=kind):
                first = imp.mimic(original, np.random.default_rng(31), kind)
                second = imp.mimic(altered, np.random.default_rng(31), kind)
                third = imp.mimic(changed_with_nan, np.random.default_rng(31), kind)
                np.testing.assert_array_equal(first, second)
                np.testing.assert_array_equal(first, third)
                different = imp.mimic(self.schedule, np.random.default_rng(32), kind)
                if kind == "quiet":
                    np.testing.assert_array_equal(first, different)
                else:
                    self.assertFalse(np.array_equal(first, different))
        np.testing.assert_array_equal(self.schedule, original)

    def test_validation(self):
        good = self.schedule
        for bad in (
            np.zeros((4, good.shape[1])),
            np.zeros((5, 0)),
            np.zeros((good.shape[0], good.shape[1], 1)),
        ):
            with self.assertRaises(ValueError):
                imp.mimic(bad, np.random.default_rng(1), "activity")
        for row in (0, 1, 2, 4):
            broken = good.copy()
            broken[row, 3] = np.nan
            with self.assertRaises(ValueError):
                imp.mimic(broken, np.random.default_rng(1), "instrument")
        with self.assertRaises(ValueError):
            imp.mimic(good, np.random.default_rng(1), "planet")
        with self.assertRaises(ValueError):
            imp.mimic(good, np.random.default_rng(1), None)


class ModelTests(unittest.TestCase):
    def test_activity_projection_and_time_evolution(self):
        theta = np.linspace(0.0, 2.0 * math.pi, 64)
        first = imp.mimic(at_constant_time(theta), np.random.default_rng(3), "activity")
        # At one epoch a sky vector projected along scan is purely first
        # harmonic in scan angle.
        harmonics = np.column_stack([np.sin(theta), np.cos(theta)])
        coeff, *_ = np.linalg.lstsq(harmonics, first, rcond=None)
        np.testing.assert_allclose(first, harmonics @ coeff, rtol=0.0, atol=1e-12)
        later = imp.mimic(at_constant_time(theta, time=130.0), np.random.default_rng(3), "activity")
        self.assertFalse(np.allclose(first, later))

    def test_activity_is_quasi_periodic_in_rotation_band(self):
        t = np.arange(0.0, 400.0, 0.5)
        theta = np.zeros_like(t)  # North component only.
        powers = []
        for seed in range(10):
            schedule = np.vstack([t, theta, np.zeros_like(t), np.zeros_like(t), np.ones_like(t)])
            out = imp.mimic(schedule, np.random.default_rng(seed), "activity")
            centred = out - out.mean()
            freq = np.fft.rfftfreq(out.size, 0.5)
            power = np.abs(np.fft.rfft(centred)) ** 2
            in_band = (freq >= 1.0 / 300.0) & (freq <= 1.0 / 5.0)
            self.assertGreater(power[in_band].sum() / power.sum(), 0.9)
            powers.append(freq[np.argmax(power[1:]) + 1])
        for peak in powers:
            self.assertTrue(1.0 / 300.0 <= peak <= 1.0 / 5.0)

    def test_instrument_scan_harmonics_and_calibration_jumps(self):
        theta = np.linspace(0.0, 2.0 * math.pi, 48)
        no_jumps = imp.mimic(at_constant_time(theta), np.random.default_rng(4), "instrument")
        harmonics = np.column_stack([fn(m * theta) for m in (1, 2, 3) for fn in (np.sin, np.cos)])
        coeff, *_ = np.linalg.lstsq(harmonics, no_jumps, rcond=None)
        np.testing.assert_allclose(no_jumps, harmonics @ coeff, rtol=0.0, atol=1e-12)

        t = np.arange(10.0, 90.0, 10.0)
        schedule = np.vstack(
            [t, np.full(t.size, 0.7), np.zeros(t.size), np.zeros(t.size), np.ones(t.size)]
        )
        stepped = imp.mimic(schedule, np.random.default_rng(4), "instrument")
        # Same scan angle, so any variation must be a temporal calibration step.
        self.assertGreater(np.ptp(stepped), 1e-6)

    def test_binary_uses_long_period_physics_design(self):
        schedule = make_schedule()
        seen = {}
        original = imp.design

        def spy(t, theta, pf, period, e, phase):
            seen.update(period=period, e=e, phase=phase)
            return original(t, theta, pf, period, e, phase)

        with mock.patch.object(imp, "design", new=spy):
            out = imp.mimic(schedule, np.random.default_rng(8), "binary")
        self.assertTrue(3000.0 <= seen["period"] <= 20000.0)
        self.assertTrue(0.0 <= seen["e"] <= 0.8)
        self.assertTrue(0.0 <= seen["phase"] < 2.0 * math.pi)
        basis = original(
            schedule[0], schedule[1], schedule[2], seen["period"], seen["e"], seen["phase"]
        )[:, 5:]
        coeff, *_ = np.linalg.lstsq(basis, out, rcond=None)
        np.testing.assert_allclose(out, basis @ coeff, rtol=0.0, atol=1e-12)
        self.assertGreater(np.ptp(out), 0.0)

    def test_compatible_with_injected_data(self):
        base = inj.schedules()[sorted(inj.schedules())[0]]
        data, _, _ = inj.inject(base, np.random.default_rng(5), True, scenario="mixed")
        for kind in imp.KINDS:
            with self.subTest(kind=kind):
                signal = imp.mimic(data, np.random.default_rng(9), kind)
                self.assertEqual(signal.shape, (data.shape[1],))
                self.assertTrue(np.isfinite(data[3] + signal).all())


if __name__ == "__main__":
    unittest.main()
