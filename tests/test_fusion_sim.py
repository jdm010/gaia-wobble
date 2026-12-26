"""Tests for the physically coupled Gaia + spectroscopy simulator."""

import math
import unittest

import numpy as np

from gaia_wobble import fusion_sim as fs
from gaia_wobble import injections
from gaia_wobble.physics import orbit

YEAR = 365.25
AU_DAY_TO_MS = 1731456.837
META_KEYS = (
    "period",
    "eccentricity",
    "planet_mass_mjup",
    "total_mass_msun",
    "distance_pc",
    "amplitude_mas",
    "cos_i",
    "k_ms",
    "light_fraction",
    "separation_kms_max",
)
ARRAY_KEYS = (
    "y",
    "mag",
    "mag_err",
    "rv_t",
    "rv",
    "rv_err",
    "width",
    "width_err",
    "signal",
    "rv_signal",
)


def _seasonal_arc_length(times, season=200.0, year=YEAR):
    """Length of the shortest yearly arc containing all time residues."""
    residues = np.sort(np.mod(times, year))
    gaps = np.diff(np.concatenate([residues, residues[:1] + year]))
    return float(year - np.max(gaps))


class SchemaAndContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        found = injections.schedules()
        cls.ids = sorted(found)
        cls.schedules = [found[sid] for sid in cls.ids]
        cls.schedule = cls.schedules[0]

    def _check_schema(self, out, schedule):
        self.assertEqual(set(out), set(ARRAY_KEYS) | {"meta"})
        n = schedule.shape[1]
        shapes = {
            "y": (3, n),
            "mag": (n,),
            "mag_err": (n,),
            "rv_t": (24,),
            "rv": (3, 24),
            "rv_err": (24,),
            "width": (3, 24),
            "width_err": (24,),
            "signal": (3, n),
            "rv_signal": (3, 24),
        }
        for key, shape in shapes.items():
            arr = out[key]
            self.assertIsInstance(arr, np.ndarray, key)
            self.assertEqual(arr.dtype, np.float64, key)
            self.assertEqual(arr.shape, shape, key)
            self.assertTrue(np.isfinite(arr).all(), key)

        meta = out["meta"]
        self.assertIsInstance(meta, dict)
        self.assertEqual(set(meta), set(META_KEYS))
        for key, value in meta.items():
            self.assertIs(type(value), float, key)
            self.assertTrue(math.isfinite(value), key)

        self.assertGreaterEqual(meta["period"], 120.0)
        self.assertLessEqual(meta["period"], 1500.0)
        self.assertGreaterEqual(meta["eccentricity"], 0.0)
        self.assertLessEqual(meta["eccentricity"], 0.8)
        self.assertGreaterEqual(meta["planet_mass_mjup"], 1.0)
        self.assertLessEqual(meta["planet_mass_mjup"], 13.0)
        self.assertGreaterEqual(meta["total_mass_msun"], 0.7)
        self.assertLessEqual(meta["total_mass_msun"], 1.3)
        self.assertGreaterEqual(meta["distance_pc"], 10.0)
        self.assertLessEqual(meta["distance_pc"], 60.0)
        self.assertGreaterEqual(meta["cos_i"], -1.0)
        self.assertLessEqual(meta["cos_i"], 1.0)
        self.assertGreater(meta["amplitude_mas"], 0.0)
        self.assertGreater(meta["k_ms"], 0.0)
        self.assertGreater(meta["light_fraction"], 0.0)
        self.assertLess(meta["light_fraction"], 0.5)
        self.assertGreater(meta["separation_kms_max"], 0.0)

        np.testing.assert_array_equal(out["signal"][0], 0.0)
        np.testing.assert_array_equal(out["rv_signal"][0], 0.0)

        tmin, tmax = float(schedule[0].min()), float(schedule[0].max())
        rv_t = out["rv_t"]
        self.assertTrue(np.all(np.diff(rv_t) >= 0.0))
        self.assertTrue(np.all(rv_t >= tmin - 1e-9))
        self.assertTrue(np.all(rv_t <= tmax + 1e-9))
        self.assertLessEqual(_seasonal_arc_length(rv_t), 200.0 + 1e-7)

    def test_constants(self):
        self.assertEqual(fs.BACKGROUNDS, ("quiet", "activity", "instrument"))
        self.assertEqual(fs.SYSTEMS, ("none", "planet", "twin"))

    def test_shapes_finiteness_dtypes_all_backgrounds_and_schedules(self):
        for i, schedule in enumerate(self.schedules):
            bg = fs.BACKGROUNDS[i % len(fs.BACKGROUNDS)]
            out = fs.simulate(schedule, np.random.default_rng(100 + i), bg)
            self._check_schema(out, schedule)
        for bg in fs.BACKGROUNDS:
            out = fs.simulate(self.schedule, np.random.default_rng(9), bg)
            self._check_schema(out, self.schedule)

    def test_determinism_and_rng_sensitivity(self):
        for bg in fs.BACKGROUNDS:
            a = fs.simulate(self.schedule, np.random.default_rng(41), bg)
            b = fs.simulate(self.schedule, np.random.default_rng(41), bg)
            for key in ARRAY_KEYS:
                np.testing.assert_array_equal(a[key], b[key])
            self.assertEqual(a["meta"], b["meta"])
            c = fs.simulate(self.schedule, np.random.default_rng(42), bg)
            self.assertFalse(np.array_equal(a["y"], c["y"]))
            self.assertFalse(np.array_equal(a["rv"], c["rv"]))
            self.assertFalse(a["meta"] == c["meta"])

    def test_input_not_mutated_and_y_row_ignored(self):
        altered = self.schedule.copy()
        altered[3] = np.linspace(-500.0, 800.0, altered.shape[1])
        saved = altered.copy()
        baseline = fs.simulate(self.schedule, np.random.default_rng(51), "activity")
        changed = fs.simulate(altered, np.random.default_rng(51), "activity")
        np.testing.assert_array_equal(altered, saved)
        for key in ARRAY_KEYS:
            np.testing.assert_array_equal(baseline[key], changed[key])
        self.assertEqual(baseline["meta"], changed["meta"])

        nan_y = self.schedule.copy()
        nan_y[3] = np.nan
        nan_saved = nan_y.copy()
        out = fs.simulate(nan_y, np.random.default_rng(52), "instrument")
        np.testing.assert_array_equal(nan_y[[0, 1, 2, 4]], nan_saved[[0, 1, 2, 4]])
        self.assertTrue(np.isnan(nan_y[3]).all())
        self.assertTrue(np.isfinite(out["y"]).all())

    def test_validation_errors(self):
        rng = np.random.default_rng(1)
        for bad_background in ("bogus", "quiet ", None, 3):
            with self.assertRaises(ValueError):
                fs.simulate(self.schedule, rng, bad_background)
        bad_schedules = [
            self.schedule[:4],
            self.schedule[0],
            np.zeros((5, 0)),
            np.zeros((2, 3, 5)),
        ]
        for bad in bad_schedules:
            with self.assertRaises(ValueError):
                fs.simulate(bad, rng, "quiet")
        for row in (0, 1, 2, 4):
            for value in (np.nan, np.inf, -np.inf):
                bad = self.schedule.copy()
                bad[row, 0] = value
                with self.assertRaises(ValueError):
                    fs.simulate(bad, rng, "quiet")
        non_numeric = np.array([["a"] * self.schedule.shape[1]] * 5)
        with self.assertRaises(ValueError):
            fs.simulate(non_numeric, rng, "quiet")

    def test_meta_ranges_over_many_draws(self):
        for seed in range(60):
            out = fs.simulate(
                self.schedule,
                np.random.default_rng(700 + seed),
                fs.BACKGROUNDS[seed % 3],
            )
            self._check_schema(out, self.schedule)


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = injections.schedules()[sorted(injections.schedules())[0]]

    def test_planet_and_twin_agree_and_share_noise_all_backgrounds(self):
        saw_large_width_difference = False
        for bg in fs.BACKGROUNDS:
            for seed in range(8):
                out = fs.simulate(self.schedule, np.random.default_rng(1000 + 17 * seed), bg)
                signal = out["signal"]
                rv_signal = out["rv_signal"]
                y = out["y"]
                rv = out["rv"]
                width = out["width"]

                self.assertLessEqual(float(np.max(np.abs(signal[1] - signal[2]))), 1e-10)
                self.assertLessEqual(float(np.max(np.abs(rv_signal[1] - rv_signal[2]))), 1e-5)
                self.assertLessEqual(float(np.max(np.abs(y[1] - y[2]))), 1e-9)
                self.assertLessEqual(float(np.max(np.abs(rv[1] - rv[2]))), 1e-5)

                # One shared realization: subtracting the null row leaves the
                # noiseless orbital signal with the same nuisance/background.
                np.testing.assert_allclose(y[1] - y[0], signal[1], rtol=0.0, atol=1e-9)
                np.testing.assert_allclose(y[2] - y[0], signal[2], rtol=0.0, atol=1e-9)
                np.testing.assert_allclose(rv[1] - rv[0], rv_signal[1], rtol=0.0, atol=1e-5)
                np.testing.assert_allclose(rv[2] - rv[0], rv_signal[2], rtol=0.0, atol=1e-5)

                # None and planet have identical intrinsic and observed width;
                # the blended binary is broader in every season.
                np.testing.assert_array_equal(width[0], width[1])
                width_difference = width[2] - width[1]
                self.assertGreaterEqual(float(np.min(width_difference)), -1e-6)
                self.assertTrue(np.any(np.abs(width_difference) > 1e-9))
                if float(np.max(np.abs(width_difference))) > 100.0:
                    saw_large_width_difference = True
        self.assertTrue(saw_large_width_difference)

    def test_analytic_rv_is_derivative_of_radial_position(self):
        for seed in range(10):
            orb = fs._draw_orbit(np.random.default_rng(2000 + seed))
            for eccentricity in (orb["eccentricity"], 0.0, 0.79):
                test_orb = dict(orb)
                test_orb["eccentricity"] = float(eccentricity)
                test_orb["a_rel_au"] = (orb["total_mass_msun"] * (orb["period"] / YEAR) ** 2) ** (
                    1.0 / 3.0
                )
                test_orb["f_m"] = orb["planet_mass_mjup"] / (1047.57 * orb["total_mass_msun"])
                test_orb["light_fraction"] = 0.5 - test_orb["f_m"]

                period = test_orb["period"]
                t = np.linspace(0.0, period, 500, endpoint=False)
                dt = 1.0e-3  # days

                def radial(times):
                    X, Y = orbit(
                        times,
                        period,
                        test_orb["eccentricity"],
                        test_orb["phase"],
                    )
                    return (
                        test_orb["a_rel_au"]
                        * test_orb["sin_i"]
                        * (math.sin(test_orb["omega"]) * X + math.cos(test_orb["omega"]) * Y)
                    )

                v_fd = ((radial(t + dt) - radial(t - dt)) / (2.0 * dt)) * AU_DAY_TO_MS
                _, rv_signal, v_rel = fs._orbit_signals(t, np.zeros_like(t), t, test_orb)
                np.testing.assert_allclose(v_rel, v_fd, rtol=1e-6, atol=1e-3)
                np.testing.assert_allclose(
                    rv_signal[1],
                    -test_orb["f_m"] * v_fd,
                    rtol=1e-6,
                    atol=1e-5,
                )
                l = test_orb["light_fraction"]
                rv_twin = (1.0 - l) * (-0.5 * v_rel) + l * (0.5 * v_rel)
                np.testing.assert_allclose(rv_signal[2], rv_twin, rtol=0.0, atol=1e-9)

    def test_k_formula_on_dense_grid_within_half_percent(self):
        for seed in range(25):
            orb = fs._draw_orbit(np.random.default_rng(3000 + seed))
            period = orb["period"]
            t = np.linspace(0.0, period, 4001)
            _, rv_signal, _ = fs._orbit_signals(t, np.zeros_like(t), t, orb)
            k_formula = (
                28.4329
                * orb["planet_mass_mjup"]
                * orb["sin_i"]
                * orb["total_mass_msun"] ** (-2.0 / 3.0)
                * (period / YEAR) ** (-1.0 / 3.0)
                / math.sqrt(1.0 - orb["eccentricity"] ** 2)
            )
            self.assertLess(abs(orb["k_ms"] / k_formula - 1.0), 1e-12)
            for row in (1, 2):
                k_half = 0.5 * (float(np.max(rv_signal[row])) - float(np.min(rv_signal[row])))
                self.assertLess(abs(k_half / k_formula - 1.0), 0.005)

    def test_amplitude_formula_and_dense_astrometric_check(self):
        for seed in range(16):
            orb = fs._draw_orbit(np.random.default_rng(4000 + seed))
            meta = fs._meta_from_orbit(orb)
            f_m = meta["planet_mass_mjup"] / (1047.57 * meta["total_mass_msun"])
            a_rel = (meta["total_mass_msun"] * (meta["period"] / YEAR) ** 2) ** (1.0 / 3.0)
            expected = f_m * a_rel / meta["distance_pc"] * 1000.0
            self.assertAlmostEqual(meta["amplitude_mas"] / expected, 1.0, places=12)
            self.assertAlmostEqual(meta["light_fraction"], 0.5 - f_m, places=15)
            self.assertAlmostEqual(
                meta["separation_kms_max"],
                orb["separation_kms_max"],
                places=12,
            )

            period = meta["period"]
            t = np.linspace(0.0, period, 1201)
            s_north, _, _ = fs._orbit_signals(t, np.zeros_like(t), t, orb)
            s_east, _, _ = fs._orbit_signals(t, np.full_like(t, 0.5 * math.pi), t, orb)
            radius = np.hypot(s_north[1], s_east[1])
            bound = meta["amplitude_mas"] * (1.0 + meta["eccentricity"])
            self.assertLessEqual(float(np.max(radius)), bound * (1.0 + 1e-9))
            self.assertGreater(float(np.max(radius)), 0.0)
            self.assertLessEqual(float(np.max(np.abs(s_north[1] - s_north[2]))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs(s_east[1] - s_east[2]))), 1e-10)

            # A circular face-on orbit has projected half-range exactly equal
            # to the photocentre angular semimajor axis.
            circular = dict(orb)
            circular.update(
                eccentricity=0.0,
                cos_i=1.0,
                sin_i=0.0,
                node=0.0,
                omega=0.0,
                phase=0.0,
            )
            s_circ, _, _ = fs._orbit_signals(t, np.zeros_like(t), t, circular)
            half_range = 0.5 * (float(np.max(s_circ[1])) - float(np.min(s_circ[1])))
            self.assertLess(abs(half_range / meta["amplitude_mas"] - 1.0), 1e-10)


class BackgroundAndNoiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = injections.schedules()[sorted(injections.schedules())[0]]

    def test_instrument_background_only_affects_astrometry(self):
        for seed in range(4):
            quiet = fs.simulate(self.schedule, np.random.default_rng(5000 + seed), "quiet")
            instrument = fs.simulate(
                self.schedule, np.random.default_rng(5000 + seed), "instrument"
            )
            for key in ARRAY_KEYS:
                if key == "y":
                    continue
                np.testing.assert_array_equal(quiet[key], instrument[key])
            self.assertEqual(quiet["meta"], instrument["meta"])

            difference = instrument["y"] - quiet["y"]
            self.assertGreater(float(np.max(np.abs(difference))), 1e-3)
            # The same instrumental signal is added to all three systems.
            np.testing.assert_allclose(
                difference,
                np.broadcast_to(difference[0], difference.shape),
                rtol=0.0,
                atol=1e-9,
            )

    def test_activity_is_shared_and_scaled_to_stated_ranges(self):
        for seed in range(12):
            quiet = fs.simulate(self.schedule, np.random.default_rng(6000 + seed), "quiet")
            activity = fs.simulate(self.schedule, np.random.default_rng(6000 + seed), "activity")
            self.assertEqual(quiet["meta"], activity["meta"])
            for key in (
                "signal",
                "rv_signal",
                "rv_t",
                "mag_err",
                "rv_err",
                "width_err",
            ):
                np.testing.assert_array_equal(quiet[key], activity[key])

            dy = activity["y"] - quiet["y"]
            dm = activity["mag"] - quiet["mag"]
            drv = activity["rv"] - quiet["rv"]
            dw = activity["width"] - quiet["width"]

            for diff, atol in ((dy, 1e-9), (drv, 1e-8), (dw, 1e-8)):
                np.testing.assert_allclose(
                    diff,
                    np.broadcast_to(diff[0], diff.shape),
                    rtol=0.0,
                    atol=atol,
                )

            pc_rms = np.sqrt(np.mean(dy * dy, axis=1))
            rv_rms = np.sqrt(np.mean(drv * drv, axis=1))
            width_rms = np.sqrt(np.mean(dw * dw, axis=1))
            mag_ptp = float(np.ptp(dm))
            for value in pc_rms:
                self.assertGreaterEqual(value, 0.03 - 1e-6)
                self.assertLessEqual(value, 0.3 + 1e-6)
            self.assertGreaterEqual(mag_ptp, 3.0 - 1e-6)
            self.assertLessEqual(mag_ptp, 40.0 + 1e-6)
            for value in rv_rms:
                self.assertGreaterEqual(value, 3.0 - 1e-6)
                self.assertLessEqual(value, 60.0 + 1e-6)
            for value in width_rms:
                self.assertGreaterEqual(value, 10.0 - 1e-6)
                self.assertLessEqual(value, 150.0 + 1e-6)

            # Brightness dip positive means fainter.
            self.assertGreaterEqual(float(np.min(dm)), -1e-9)
            self.assertGreater(float(np.max(dm)), 0.0)
            self.assertGreater(float(np.max(np.abs(dy))), 0.0)
            self.assertGreater(float(np.max(np.abs(drv))), 0.0)
            self.assertGreater(float(np.max(np.abs(dw))), 0.0)

    def test_error_ranges_small_mag_scatter_and_unreported_rv_jitter(self):
        any_mag_scatter = False
        rv_squared = []
        rv_err_squared = []
        for seed in range(150):
            rng = np.random.default_rng(7000 + seed)
            out = fs.simulate(self.schedule, rng, "quiet")
            mag_err = out["mag_err"]
            rv_err = out["rv_err"]
            width_err = out["width_err"]

            self.assertTrue(np.all(mag_err >= 0.5 - 1e-12))
            self.assertTrue(np.all(mag_err <= 3.0 + 1e-12))
            self.assertTrue(np.all(rv_err >= 3.0 - 1e-12))
            self.assertTrue(np.all(rv_err <= 30.0 + 1e-12))
            self.assertTrue(np.all(width_err >= 50.0 - 1e-12))
            self.assertTrue(np.all(width_err <= 3000.0 + 1e-12))
            self.assertTrue(np.all(rv_err > 0.0))
            self.assertTrue(np.all(width_err > 0.0))

            relative_scatter = float(np.std(mag_err) / np.mean(mag_err))
            self.assertLess(relative_scatter, 0.2)
            if float(np.ptp(mag_err)) > 0.0:
                any_mag_scatter = True

            # The null row has no orbital RV, so it isolates the shared RV
            # white noise, whose variance includes the unreported jitter.
            rv_squared.append(float(np.mean(out["rv"][0] ** 2)))
            rv_err_squared.append(float(np.mean(rv_err**2)))
        self.assertTrue(any_mag_scatter)
        ratio = float(np.mean(rv_squared) / np.mean(rv_err_squared))
        self.assertGreater(ratio, 1.02)

    def test_spectral_times_are_24_sorted_seasonal_epochs(self):
        for i, schedule in enumerate(injections.schedules().values()):
            out = fs.simulate(
                schedule,
                np.random.default_rng(8000 + i),
                fs.BACKGROUNDS[i % 3],
            )
            rv_t = out["rv_t"]
            self.assertEqual(rv_t.shape, (24,))
            self.assertTrue(np.all(np.isfinite(rv_t)))
            self.assertTrue(np.all(np.diff(rv_t) > 0.0))
            tmin, tmax = float(schedule[0].min()), float(schedule[0].max())
            self.assertTrue(np.all(rv_t >= tmin - 1e-9))
            self.assertTrue(np.all(rv_t <= tmax + 1e-9))
            self.assertLessEqual(_seasonal_arc_length(rv_t), 200.0 + 1e-7)

        # A short synthetic schedule still produces 24 finite sorted epochs.
        t = np.linspace(0.0, 50.0, 12)
        theta = np.linspace(0.0, 3.0, 12)
        pf = np.sin(2.0 * math.pi * t / YEAR)
        short = np.vstack([t, theta, pf, np.zeros(12), np.full(12, 0.1)])
        out = fs.simulate(short, np.random.default_rng(99), "activity")
        rv_t = out["rv_t"]
        self.assertEqual(rv_t.shape, (24,))
        self.assertTrue(np.isfinite(rv_t).all())
        self.assertTrue(np.all(np.diff(rv_t) >= 0.0))
        self.assertGreaterEqual(float(rv_t.min()), -1e-9)
        self.assertLessEqual(float(rv_t.max()), 50.0 + 1e-9)


if __name__ == "__main__":
    unittest.main()
