"""Tests for the schedule calibration-transfer audit."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gaia_wobble import schedule_audit as audit
from gaia_wobble.calibrate import calibrated_probability, load_frozen
from gaia_wobble.experiment import search, simulate
from gaia_wobble.transformer import sequence as transformer_sequence


class WilsonTests(unittest.TestCase):
    def test_known_wilson_intervals(self):
        rate, low, high = audit.wilson_interval(58, 1400)
        self.assertAlmostEqual(rate, 58 / 1400, places=15)
        z = audit.WILSON_Z
        p = 58 / 1400
        denom = 1 + z * z / 1400
        centre = (p + z * z / (2 * 1400)) / denom
        margin = z * math.sqrt(p * (1 - p) / 1400 + z * z / (4 * 1400**2)) / denom
        self.assertAlmostEqual(low, centre - margin, places=15)
        self.assertAlmostEqual(high, centre + margin, places=15)
        self.assertTrue(low <= p <= high)

    def test_wilson_boundaries(self):
        rate, low, high = audit.wilson_interval(0, 200)
        self.assertEqual(rate, 0.0)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertLess(high, 0.03)
        self.assertEqual(audit.wilson_ci(0, 200), (0.0, high))
        rate, low, high = audit.wilson_interval(200, 200)
        self.assertEqual(rate, 1.0)
        self.assertEqual(high, 1.0)
        self.assertLess(low, 1.0)
        self.assertGreater(low, 0.97)
        self.assertEqual(audit.wilson_ci(200, 200), (low, 1.0))

    def test_wilson_rejects_invalid_counts(self):
        with self.assertRaises(ValueError):
            audit.wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            audit.wilson_interval(-1, 10)
        with self.assertRaises(ValueError):
            audit.wilson_interval(11, 10)


class ScheduleTests(unittest.TestCase):
    def test_filter_drops_early_visits_and_preserves_columns(self):
        times = np.array([0.0, 127.0, 127.98147, 127.98148, 200.0, 300.0, 400.0, 500.0, 600.0])
        data = np.vstack(
            [
                times,
                np.arange(times.size, dtype=float),
                np.arange(times.size, dtype=float) + 0.1,
                np.arange(times.size, dtype=float) * 10.0,
                np.full(times.size, 0.1),
            ]
        )
        filtered = audit.filter_schedule(data)
        np.testing.assert_array_equal(filtered[0], [127.98148, 200.0, 300.0, 400.0, 500.0, 600.0])
        self.assertEqual(filtered.shape, (5, 6))
        np.testing.assert_array_equal(filtered, data[:, 3:])

    def test_filter_rejects_bad_shape_and_short_schedule(self):
        with self.assertRaises(ValueError):
            audit.filter_schedule(np.zeros((4, 20)))
        with self.assertRaises(ValueError):
            audit.filter_schedule(np.ones((5, 8)))
        with self.assertRaises(ValueError):
            audit.filter_schedule(np.full((5, 20), np.nan))

    def test_frozen_schedules_have_expected_ids_and_lengths(self):
        schedules = audit.load_schedules()
        self.assertEqual(
            list(schedules),
            [
                "hd",
                "1383243940514768384",
                "1900935899395486720",
                "4256418216486227456",
                "4474211708784623232",
                "6030105019628252800",
                "6565037664341741440",
            ],
        )
        self.assertEqual(
            {name: data.shape[1] for name, data in schedules.items()},
            {
                "hd": 60,
                "1383243940514768384": 82,
                "1900935899395486720": 95,
                "4256418216486227456": 67,
                "4474211708784623232": 65,
                "6030105019628252800": 90,
                "6565037664341741440": 67,
            },
        )
        for data in schedules.values():
            self.assertEqual(data.shape[0], 5)
            self.assertTrue(np.isfinite(data).all())
            self.assertGreaterEqual(data[0].min(), audit.CUTOFF_DAYS)
            self.assertTrue(np.all(np.diff(data[0]) >= 0))

    def test_constants(self):
        self.assertEqual(audit.CUTOFF_DAYS, 127.98148)
        self.assertEqual(audit.PEAK_THRESHOLD, 19.119616)
        self.assertEqual(audit.N_NULLS, 200)
        self.assertEqual(audit.MAX_THREADS, 3)


class CalibrationTests(unittest.TestCase):
    def test_load_calibration_matches_exported_rule(self):
        payload = audit.load_calibration()
        text = audit.CALIBRATION_JS.read_text()
        raw = json.loads(text.split("=", 1)[1].strip().rstrip(";"))
        for key in ("slope", "intercept", "threshold"):
            self.assertAlmostEqual(payload[key], raw[key], places=15)
        self.assertGreater(payload["slope"], 0)
        self.assertGreater(payload["threshold"], 0)
        self.assertLess(payload["threshold"], 1)

    def test_calibrated_alarm_uses_calibrate_probability(self):
        cal = audit.load_calibration()
        raw = np.array([0.0, 0.01, 0.5, 0.99, 1.0])
        prob = calibrated_probability(raw, cal["slope"], cal["intercept"])
        self.assertTrue(np.isfinite(prob).all())
        self.assertTrue(np.all(np.diff(prob) > 0))
        boundary = calibrated_probability(np.array([1e-6]), cal["slope"], cal["intercept"])[0]
        self.assertLess(boundary, cal["threshold"])

    def test_schedule_sequence_matches_transformer_without_held_drop(self):
        data = simulate(np.random.default_rng(12), 0.4, 500.0, 0.3, 0.2)
        period = 500.0
        trimmed = data[:, 12:]
        ours = audit.sequence(trimmed, period)
        reference = transformer_sequence(data, period)
        self.assertEqual(ours.shape, (84, 12))
        np.testing.assert_allclose(ours, reference, rtol=0, atol=0)
        # Variable lengths are preserved, not sliced to HELD or padded to 84.
        for length in (12, 25, 60, 95):
            short = simulate(np.random.default_rng(length), 0.0, 500.0, 0.0, 0.2)[:, :length]
            seq = audit.sequence(short, period)
            self.assertEqual(seq.shape, (length, 12))
            self.assertEqual(seq.dtype, np.float32)
            self.assertTrue(np.isfinite(seq).all())


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.schedule = audit.filter_schedule(np.load(audit.HD_PATH, allow_pickle=False))

    def test_simulate_null_is_deterministic_and_no_signal_shape(self):
        first = audit.simulate_null(self.schedule, np.random.default_rng(99))
        second = audit.simulate_null(self.schedule, np.random.default_rng(99))
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, self.schedule.shape)
        np.testing.assert_array_equal(first[0], self.schedule[0])
        np.testing.assert_array_equal(first[1], self.schedule[1])
        np.testing.assert_array_equal(first[2], self.schedule[2])
        # Sigma values are resampled from the schedule's empirical errors.
        self.assertTrue(np.isin(first[4], self.schedule[4]).all())
        self.assertTrue(np.isfinite(first).all())

    def test_simulated_schedule_reference_preserves_length_and_shape(self):
        rng = np.random.default_rng(101)
        data = audit.simulate_null(self.schedule, rng, simulated_schedule=True)
        self.assertEqual(data.shape, self.schedule.shape)
        n = self.schedule.shape[1]
        self.assertEqual(len(np.unique(data[0])), n)
        self.assertTrue(np.all(np.diff(data[0]) >= 0))
        self.assertGreaterEqual(data[0].min(), 0.0)
        self.assertLessEqual(data[0].max(), audit.TIME_SPAN_DAYS)
        expected_pf = np.sin(2 * np.pi * data[0] / audit.YEAR_DAYS + data[1])
        np.testing.assert_allclose(data[2], expected_pf, rtol=0, atol=1e-12)
        self.assertTrue(np.isin(data[4], self.schedule[4]).all())

    def test_jitter_adds_independent_gaussian_term(self):
        clean = audit.simulate_null(self.schedule, np.random.default_rng(5), jitter=0.0)
        jitter = audit.simulate_null(self.schedule, np.random.default_rng(5), jitter=1.0)
        np.testing.assert_array_equal(clean[:3], jitter[:3])
        np.testing.assert_array_equal(clean[4], jitter[4])
        self.assertFalse(np.allclose(clean[3], jitter[3]))
        # Same base noise plus one further Gaussian draw.
        rng = np.random.default_rng(5)
        base_clean = audit.simulate_null(self.schedule, rng, jitter=0.0)
        expected = base_clean.copy()
        expected[3] += rng.normal(size=self.schedule.shape[1]) * expected[4]
        np.testing.assert_allclose(jitter[3], expected[3], atol=1e-12)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit.configure_torch()
        cls.cal = audit.load_calibration()
        cls.model, cls.mean, cls.std = load_frozen(audit.CHECKPOINT)

    def test_variable_length_batch_scoring_and_thresholds(self):
        rng = np.random.default_rng(7)
        schedules = audit.load_schedules()
        hd = schedules["hd"]
        short = schedules["4474211708784623232"]
        datasets = [
            audit.simulate_null(hd, rng),
            audit.simulate_null(short, rng),
        ]
        self.assertNotEqual(datasets[0].shape[1], datasets[1].shape[1])
        result = audit.score_datasets(self.model, self.mean, self.std, datasets, self.cal)
        for key in ("raw", "calibrated", "peak"):
            self.assertEqual(result[key].shape, (2,))
            self.assertTrue(np.isfinite(result[key]).all())
        self.assertTrue(((result["raw"] >= 0) & (result["raw"] <= 1)).all())
        np.testing.assert_allclose(
            result["calibrated"],
            calibrated_probability(result["raw"], self.cal["slope"], self.cal["intercept"]),
        )
        np.testing.assert_array_equal(
            result["calibrated_alarm"], result["calibrated"] >= self.cal["threshold"]
        )
        np.testing.assert_array_equal(result["peak_alarm"], result["peak"] >= audit.PEAK_THRESHOLD)
        _, features = search(datasets[0])
        self.assertAlmostEqual(result["peak"][0], float(features[1]), places=12)

    def test_cpu_thread_limit_is_enforced(self):
        audit.configure_torch()
        self.assertLessEqual(torch.get_num_threads(), 3)


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = audit.EXPORT
        with cls.path.open() as handle:
            cls.rows = list(csv.DictReader(handle))
        cls.by_key = {(row["scenario"], row["schedule"], row["detector"]): row for row in cls.rows}

    def test_export_schema_and_counts(self):
        self.assertTrue(self.path.exists())
        with self.path.open() as handle:
            header = next(csv.reader(handle))
        self.assertEqual(tuple(header), audit.CSV_COLUMNS)
        scenarios = {row["scenario"] for row in self.rows}
        self.assertEqual(scenarios, {name for name, _ in audit.SCENARIOS})
        schedules = {row["schedule"] for row in self.rows}
        self.assertEqual(len(schedules), 8)
        self.assertIn("ALL", schedules)
        for scenario in scenarios:
            for detector in audit.DETECTORS:
                for row in self.rows:
                    if row["scenario"] != scenario or row["detector"] != detector:
                        continue
                    n = int(row["n"])
                    alarms = int(row["false_alarms"])
                    self.assertEqual(n, 1400 if row["schedule"] == "ALL" else 200)
                    self.assertGreaterEqual(alarms, 0)
                    self.assertLessEqual(alarms, n)
                    self.assertAlmostEqual(float(row["rate"]), alarms / n, places=12)
                    low = float(row["wilson_low"])
                    high = float(row["wilson_high"])
                    self.assertTrue(0.0 <= low <= float(row["rate"]) <= high <= 1.0)
                    exp_rate, exp_low, exp_high = audit.wilson_interval(alarms, n)
                    self.assertAlmostEqual(float(row["rate"]), exp_rate, places=12)
                    self.assertAlmostEqual(low, exp_low, places=12)
                    self.assertAlmostEqual(high, exp_high, places=12)

    def test_export_pooled_rows_sum_schedule_rows(self):
        scenarios = [name for name, _ in audit.SCENARIOS]
        for scenario in scenarios:
            for detector in audit.DETECTORS:
                schedule_rows = [
                    row
                    for row in self.rows
                    if row["scenario"] == scenario
                    and row["detector"] == detector
                    and row["schedule"] != "ALL"
                ]
                self.assertEqual(len(schedule_rows), 7)
                pooled = self.by_key[(scenario, "ALL", detector)]
                self.assertEqual(
                    int(pooled["false_alarms"]),
                    sum(int(row["false_alarms"]) for row in schedule_rows),
                )
                self.assertEqual(int(pooled["n"]), sum(int(row["n"]) for row in schedule_rows))

    def test_export_shows_transfer_failure_and_jitter(self):
        clean = float(self.by_key[("gaia_schedule", "ALL", "calibrated")]["rate"])
        clean_peak = float(self.by_key[("gaia_schedule", "ALL", "peak")]["rate"])
        reference = float(self.by_key[("simulated_schedule", "ALL", "calibrated")]["rate"])
        jitter = float(self.by_key[("gaia_schedule_jitter_1x", "ALL", "calibrated")]["rate"])
        peak_jitter = float(self.by_key[("gaia_schedule_jitter_1x", "ALL", "peak")]["rate"])
        self.assertGreater(clean, 0.02)
        self.assertGreater(clean, reference)
        self.assertLess(clean_peak, 0.05)
        self.assertGreater(jitter, 0.15)
        self.assertGreater(peak_jitter, 0.15)
        for row in self.rows:
            self.assertTrue(math.isfinite(float(row["rate"])))

    def test_small_run_writes_complete_csv_and_bounds_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.csv"
            rows = audit.run(n_nulls=2, export=path, verbose=False)
            self.assertEqual(len(rows), len(audit.SCENARIOS) * len(audit.DETECTORS) * 8)
            self.assertTrue(path.exists())
            self.assertLessEqual(torch.get_num_threads(), 3)
            with path.open() as handle:
                written = list(csv.DictReader(handle))
            self.assertEqual(len(written), len(rows))
            pooled = [row for row in written if row["schedule"] == "ALL"]
            self.assertEqual(len(pooled), 6)
            self.assertTrue(all(int(row["n"]) == 14 for row in pooled))


if __name__ == "__main__":
    unittest.main()
