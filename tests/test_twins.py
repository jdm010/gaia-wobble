"""Tests for twins.py: dark-planet / luminous-binary astrometric twins."""

import json
import math
import unittest

import numpy as np

from gaia_wobble import injections
from gaia_wobble import twins as tw

TIGHT = 1e-13


def _expected_projection(meta):
    """Independent sky projection matrix from metadata angles."""
    inc = meta["inclination_rad"]
    omega = meta["omega_rad"]
    node = meta["node_rad"]
    ci, cn, cw = math.cos(inc), math.cos(node), math.cos(omega)
    sn, sw = math.sin(node), math.sin(omega)
    node_rot = np.array([[cn, -sn], [sn, cn]], dtype=np.float64)
    inc_mat = np.array([[1.0, 0.0], [0.0, ci]], dtype=np.float64)
    omega_rot = np.array([[cw, -sw], [sw, cw]], dtype=np.float64)
    return node_rot @ inc_mat @ omega_rot


def _expected_signal(meta, key, schedule, design_fn):
    """Compute one twin's signal independently from its metadata record."""
    p = meta[key]
    A = design_fn(
        schedule[0],
        schedule[1],
        schedule[2],
        period=p["period_days"],
        e=p["eccentricity"],
        phase=p["phase_rad"],
    )
    projection = _expected_projection(p)
    coeff = (
        p["photocentre_signed_fraction"]
        * p["relative_angular_semimajor_axis_mas"]
        * projection.T.reshape(-1)
    )
    return A, coeff


class TwinsContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedules = injections.schedules()
        cls.ids = sorted(cls.schedules)
        cls.sid = cls.ids[0]
        cls.schedule = cls.schedules[cls.sid]
        cls.dark, cls.luminous, cls.meta = tw.twins(cls.schedule)

    def test_two_5xN_float64_arrays_and_metadata_dict(self):
        for data in (self.dark, self.luminous):
            self.assertIsInstance(data, np.ndarray)
            self.assertEqual(data.shape, self.schedule.shape)
            self.assertEqual(data.dtype, np.float64)
            self.assertTrue(np.isfinite(data).all())
            np.testing.assert_array_equal(data[:3], self.schedule[:3])
            np.testing.assert_array_equal(data[4], self.schedule[4])
        self.assertIsInstance(self.meta, dict)
        self.assertEqual(self.meta["n_visits"], self.schedule.shape[1])
        self.assertTrue(np.any(np.abs(self.dark[3]) > 0.1))

    def test_twins_match_to_tight_floating_point_tolerance(self):
        np.testing.assert_allclose(self.dark, self.luminous, rtol=0.0, atol=TIGHT)
        max_diff = float(np.max(np.abs(self.dark - self.luminous)))
        self.assertLess(max_diff, 1e-13)
        # Effectively identical orbit, not a 180-degree-flipped path.
        corr = float(np.corrcoef(self.dark[3], self.luminous[3])[0, 1])
        self.assertGreater(corr, 1.0 - 1e-12)

    def test_twins_are_separate_arrays_and_input_untouched(self):
        original = self.schedule.copy()
        first_dark, first_luminous, _ = tw.twins(self.schedule)
        np.testing.assert_array_equal(self.schedule, original)
        self.assertIsNot(first_dark, first_luminous)
        self.assertFalse(np.shares_memory(first_dark, first_luminous))
        first_dark[3, 0] = 1.0e6
        self.assertNotEqual(first_luminous[3, 0], 1.0e6)
        second_dark, second_luminous, _ = tw.twins(self.schedule)
        np.testing.assert_array_equal(second_dark, self.dark)
        np.testing.assert_array_equal(second_luminous, self.luminous)
        np.testing.assert_allclose(second_dark, second_luminous, rtol=0.0, atol=TIGHT)

    def test_input_ordinate_is_ignored(self):
        altered = self.schedule.copy()
        altered[3] = np.linspace(-500.0, 800.0, altered.shape[1])
        dark, luminous, meta = tw.twins(altered)
        np.testing.assert_array_equal(dark, self.dark)
        np.testing.assert_array_equal(luminous, self.luminous)
        self.assertEqual(meta, self.meta)

    def test_all_real_schedules_produce_identical_twins(self):
        for sid in self.ids:
            schedule = self.schedules[sid]
            dark, luminous, meta = tw.twins(schedule)
            self.assertEqual(dark.shape, schedule.shape)
            self.assertEqual(luminous.shape, schedule.shape)
            self.assertEqual(dark.dtype, np.float64)
            self.assertEqual(luminous.dtype, np.float64)
            np.testing.assert_allclose(dark, luminous, rtol=0.0, atol=TIGHT)
            np.testing.assert_array_equal(dark[:3], schedule[:3])
            np.testing.assert_array_equal(dark[4], schedule[4])
            np.testing.assert_array_equal(luminous[:3], schedule[:3])
            np.testing.assert_array_equal(luminous[4], schedule[4])
            self.assertEqual(meta["n_visits"], schedule.shape[1])
            self.assertTrue(np.isfinite(meta["photocentre_angular_semimajor_axis_mas"]))

    def test_invalid_schedules_raise_value_error(self):
        with self.assertRaises(ValueError):
            tw.twins(np.zeros((4, 10)))
        with self.assertRaises(ValueError):
            tw.twins(np.zeros((5, 0)))
        bad = np.zeros((5, 4))
        bad[0, 2] = np.nan
        with self.assertRaises(ValueError):
            tw.twins(bad)
        bad[0, 2] = np.inf
        with self.assertRaises(ValueError):
            tw.twins(bad)
        with self.assertRaises(ValueError):
            tw.twins([["a"] * 5] * 5)


class TwinsMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedules = injections.schedules()
        cls.sid = sorted(cls.schedules)[0]
        cls.schedule = cls.schedules[cls.sid]
        cls.dark, cls.luminous, cls.meta = tw.twins(cls.schedule)

    def _assert_json_native(self, value, path="metadata"):
        allowed = (dict, list, str, int, float, bool, type(None))
        self.assertIn(type(value), allowed, msg=f"non-JSON type at {path}: {type(value)}")
        if isinstance(value, dict):
            for k, v in value.items():
                self.assertIs(type(k), str, msg=f"non-string key at {path}")
                self._assert_json_native(v, f"{path}.{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                self._assert_json_native(v, f"{path}[{i}]")
        elif type(value) is float:
            self.assertTrue(math.isfinite(value), msg=f"non-finite float at {path}")

    def test_metadata_is_strict_json_native(self):
        self._assert_json_native(self.meta)
        encoded = json.dumps(self.meta, allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(encoded), self.meta)

    def test_physical_example_and_flux_cancellation(self):
        meta = self.meta
        dark = meta["dark_planet"]
        luminous = meta["luminous_stellar_companion"]

        # Same period, distance and total mass -> same relative orbit.
        self.assertEqual(meta["period_days"], 900.0)
        self.assertEqual(meta["distance_pc"], 20.0)
        self.assertEqual(dark["period_days"], luminous["period_days"])
        self.assertEqual(dark["distance_pc"], luminous["distance_pc"])
        self.assertEqual(dark["total_mass_msun"], luminous["total_mass_msun"])
        self.assertEqual(dark["total_mass_msun"], 1.0)
        self.assertEqual(dark["primary_mass_msun"], 0.997)
        self.assertEqual(dark["companion_mass_msun"], 0.003)
        self.assertEqual(luminous["primary_mass_msun"], 0.5)
        self.assertEqual(luminous["companion_mass_msun"], 0.5)

        # Dark planet is non-luminous; stellar companion is luminous.
        self.assertEqual(dark["companion_flux_fraction"], 0.0)
        self.assertEqual(dark["primary_flux_fraction"], 1.0)
        self.assertEqual(luminous["companion_flux_fraction"], 0.497)
        self.assertEqual(luminous["primary_flux_fraction"], 0.503)
        self.assertAlmostEqual(dark["companion_mass_fraction"], 0.003, places=15)
        self.assertAlmostEqual(luminous["companion_mass_fraction"], 0.5, places=15)
        self.assertGreater(dark["companion_mass_mjup"], 3.1)
        self.assertLess(dark["companion_mass_mjup"], 3.2)

        # Photocentre coefficients match; 99.4% of the stellar mass fraction
        # is cancelled by its flux fraction.
        self.assertAlmostEqual(dark["photocentre_signed_fraction"], -0.003, places=15)
        self.assertAlmostEqual(luminous["photocentre_signed_fraction"], -0.003, places=15)
        self.assertLess(
            abs(dark["photocentre_signed_fraction"] - luminous["photocentre_signed_fraction"]),
            1e-15,
        )
        cancelled = meta["degeneracy"]["cancelled_fraction_of_stellar_mass_fraction"]
        self.assertAlmostEqual(cancelled, 0.994, places=12)
        self.assertGreater(cancelled, 0.99)

        # Total photocentre angular semimajor axis is identical.
        self.assertLess(
            abs(
                dark["photocentre_angular_semimajor_axis_mas"]
                - luminous["photocentre_angular_semimajor_axis_mas"]
            ),
            1e-13,
        )
        self.assertLess(
            abs(
                meta["photocentre_angular_semimajor_axis_mas"]
                - dark["photocentre_angular_semimajor_axis_mas"]
            ),
            1e-13,
        )
        self.assertLess(
            abs(
                dark["apparent_projected_semimajor_axis_mas"]
                - luminous["apparent_projected_semimajor_axis_mas"]
            ),
            1e-13,
        )
        self.assertTrue(meta["degeneracy"]["same_period"])
        self.assertTrue(meta["degeneracy"]["same_distance"])

        # But the physical reflex orbits are vastly different.
        self.assertAlmostEqual(
            luminous["primary_reflex_semimajor_axis_au"] / dark["primary_reflex_semimajor_axis_au"],
            0.5 / 0.003,
            places=9,
        )
        self.assertGreater(
            luminous["primary_reflex_semimajor_axis_au"],
            150.0 * dark["primary_reflex_semimajor_axis_au"],
        )

    def test_metadata_matches_kepler_third_law_independently(self):
        meta = self.meta
        G = 6.67430e-11
        M_sun = 1.98847e30
        AU = 1.495978707e11
        day = 86400.0
        a_m = (G * 1.0 * M_sun * (900.0 * day) ** 2 / (4.0 * math.pi**2)) ** (1.0 / 3.0)
        a_au = a_m / AU
        alpha_rel_mas = a_au / 20.0 * 1000.0
        alpha_phot_mas = 0.003 * alpha_rel_mas
        self.assertLess(abs(meta["relative_semimajor_axis_au"] - a_au), 1e-12)
        self.assertLess(abs(meta["relative_angular_semimajor_axis_mas"] - alpha_rel_mas), 1e-11)
        self.assertLess(abs(meta["photocentre_angular_semimajor_axis_mas"] - alpha_phot_mas), 1e-11)
        # The quoted physical numeric example: ~0.274 mas photocentre orbit.
        self.assertAlmostEqual(
            meta["photocentre_angular_semimajor_axis_mas"], 0.273647630311, places=9
        )
        self.assertAlmostEqual(meta["relative_semimajor_axis_au"], 1.824317535409, places=9)
        for key in ("dark_planet", "luminous_stellar_companion"):
            p = meta[key]
            self.assertLess(
                abs(
                    p["photocentre_semimajor_axis_au"]
                    - abs(p["photocentre_signed_fraction"]) * a_au
                ),
                1e-14,
            )
            self.assertLess(
                abs(
                    p["photocentre_angular_semimajor_axis_mas"]
                    - abs(p["photocentre_signed_fraction"]) * alpha_rel_mas
                ),
                1e-11,
            )


class TwinsPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedules = injections.schedules()
        cls.ids = sorted(cls.schedules)
        cls.schedule = cls.schedules[cls.ids[0]]
        cls.dark, cls.luminous, cls.meta = tw.twins(cls.schedule)

    def test_common_zero_nuisance_and_independent_design_reconstruction(self):
        from gaia_wobble.physics import design, fit

        meta = self.meta
        self.assertEqual(meta["nuisance_coefficients"], [0.0, 0.0, 0.0, 0.0, 0.0])
        for data, key in (
            (self.dark, "dark_planet"),
            (self.luminous, "luminous_stellar_companion"),
        ):
            p = meta[key]
            A = design(
                self.schedule[0],
                self.schedule[1],
                self.schedule[2],
                period=p["period_days"],
                e=p["eccentricity"],
                phase=p["phase_rad"],
            )
            projection = _expected_projection(p)
            expected_orbital_coeff = (
                p["photocentre_signed_fraction"]
                * p["relative_angular_semimajor_axis_mas"]
                * projection.T.reshape(-1)
            )
            expected_y = A[:, 5:] @ expected_orbital_coeff
            np.testing.assert_allclose(data[3], expected_y, rtol=0.0, atol=TIGHT)

            # The zero nuisance is recovered and the full 9-column design
            # fits the data exactly.
            coeff, chi2 = fit(A, data[3], data[4])
            self.assertLess(float(np.max(np.abs(coeff[:5]))), 1e-12)
            np.testing.assert_allclose(coeff[5:], expected_orbital_coeff, rtol=0.0, atol=1e-12)
            self.assertLess(chi2, 1e-20)

            # Apparent projected semimajor axis from the recovered orbit
            # ellipse matches the metadata value.  design column order is
            # [m00, m10, m01, m11], i.e. M.T flattened, so reshape then T.
            sky_coeff = coeff[5:].reshape(2, 2).T
            shape = np.diag([1.0, 1.0 - p["eccentricity"] ** 2])
            ellipse = sky_coeff @ shape @ sky_coeff.T
            projected_mas = math.sqrt(float(np.max(np.linalg.eigvalsh(ellipse))))
            self.assertLess(
                abs(projected_mas - p["apparent_projected_semimajor_axis_mas"]),
                1e-11,
            )

    def test_both_twins_fit_the_same_orbit_to_tight_tolerance(self):
        from gaia_wobble.physics import design, fit

        A = design(
            self.schedule[0],
            self.schedule[1],
            self.schedule[2],
            period=self.meta["period_days"],
            e=self.meta["eccentricity"],
            phase=self.meta["phase_rad"],
        )
        dark_coeff, dark_chi2 = fit(A, self.dark[3], self.dark[4])
        lum_coeff, lum_chi2 = fit(A, self.luminous[3], self.luminous[4])
        np.testing.assert_allclose(dark_coeff, lum_coeff, rtol=0.0, atol=1e-12)
        self.assertLess(abs(dark_chi2 - lum_chi2), 1e-20)
        self.assertLess(dark_chi2, 1e-20)
        self.assertLess(lum_chi2, 1e-20)

    def test_independent_reconstruction_on_every_real_schedule(self):
        from gaia_wobble.physics import design

        for sid in self.ids:
            schedule = self.schedules[sid]
            dark, luminous, meta = tw.twins(schedule)
            for data, key in ((dark, "dark_planet"), (luminous, "luminous_stellar_companion")):
                A, coeff = _expected_signal(meta, key, schedule, design)
                np.testing.assert_allclose(data[3], A[:, 5:] @ coeff, rtol=0.0, atol=TIGHT)
                # Zero nuisance means full design reconstruction equals data.
                full = np.concatenate([np.zeros(5), coeff])
                np.testing.assert_allclose(data[3], A @ full, rtol=0.0, atol=TIGHT)


if __name__ == "__main__":
    unittest.main()
