import json
import unittest

import numpy as np

from gaia_wobble import rvs_feasibility as rf


class RvsFeasibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stars = json.loads(rf.TARGETS.read_text())
        cls.spec = rf.Spectra()
        cls.bank = cls.spec.fit_bank()

    def test_circular_edge_on_separation_amplitude(self):
        # Two solar masses, 1,000 days: 29.785 * (2 / 2.738) ** (1/3) km/s.
        t = np.linspace(0, 1000, 2001)
        dv = rf.separation(t, (1000.0, 0.0, 0.0, 90.0, 0.0), 2.0)
        self.assertAlmostEqual(np.abs(dv).max(), 26.82, places=1)

    def test_true_anomaly_satisfies_kepler(self):
        mean, ecc = np.linspace(-3, 3, 50), 0.87
        nu = rf.true_anomaly(mean, ecc)
        ea = 2 * np.arctan(np.sqrt((1 - ecc) / (1 + ecc)) * np.tan(nu / 2))
        np.testing.assert_allclose(ea - ecc * np.sin(ea), mean, atol=1e-9)

    def test_keck_separations_agree_with_catalogue_orbits(self):
        rng = np.random.default_rng(1)
        inside = 0
        binaries = [s for s in self.stars if s["keck_sb2"]]
        for star in binaries:
            t = np.array([2461374.5 + star["keck_day"] - 2457936.875])
            draws = [
                abs(rf.separation(t, rf.draw_orbit(star["orbit"], rng), 2 * star["m1"])[0])
                for _ in range(400)
            ]
            lo, hi = np.percentile(draws, [5, 95])
            inside += lo - 2 <= abs(star["keck_dv"]) <= hi + 2
        self.assertGreaterEqual(inside, 13)

    def test_transit_times_fall_inside_the_dr4_observing_period(self):
        days = np.array([t[0] for s in self.stars for t in s["transits"]]) - rf.EPOCH
        years = 2017.5 + days / 365.25
        self.assertGreater(years.min(), 2014.5)
        self.assertLess(years.max(), 2020.1)

    def test_extreme_eccentricity_does_not_block_orbit_draws(self):
        orbit = {**self.stars[0]["orbit"], "eccentricity": 0.98, "eccentricity_error": 0.001}
        self.assertEqual(rf.draw_orbit(orbit, np.random.default_rng(0))[1], 0.95)

    def test_zero_separation_cannot_reveal_a_second_star(self):
        rng = np.random.default_rng(2)
        star = self.stars[0]
        t, data, w = rf.simulate(star, self.spec, rf.SCENARIOS["clean"], 0.9, rng)
        self.assertEqual(rf.statistic(data, w, np.zeros((3, len(t))), self.bank), 0.0)

    def test_twin_scores_above_single_star(self):
        star = next(s for s in self.stars if s["label"] == "C24")
        score = {}
        for flux in (None, 0.9):
            rng = np.random.default_rng(3)
            t, data, w = rf.simulate(star, self.spec, rf.SCENARIOS["clean"], flux, rng)
            seps = rf.trial_separations(star, t, rng)
            score[flux] = rf.statistic(data, w, seps, self.bank)
        self.assertGreater(score[0.9], score[None] + 25)


if __name__ == "__main__":
    unittest.main()
