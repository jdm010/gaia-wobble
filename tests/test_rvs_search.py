import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from gaia_wobble import rvs_completeness as rc
from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_period as rp
from gaia_wobble import rvs_search as rs


class RvsSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = rf.Spectra()
        cls.bank = rs.build_bank(cls.spec)
        cls.star = json.loads(rf.TARGETS.read_text())[1]

    def spectra(self, velocity, n=30, snr=20, seed=0):
        rng = np.random.default_rng(seed)
        profile = self.spec.profile("T03500_p00", rf.SIGMA_LSF)
        flux = 1 + self.spec.sample(profile, np.full(n, velocity))
        return flux + rng.normal(size=flux.shape) / snr, np.full(flux.shape, 1 / snr)

    def test_systemic_velocity_covers_fast_stars(self):
        for v in (-280, -40, 0, 158, 300):
            _, data, w = rs.reduce(*self.spectra(v))
            self.assertAlmostEqual(rs.systemic(data, w, self.bank), v, delta=2)

    def test_flag_must_survive_the_loss_of_any_transit(self):
        t = np.arange(10.0)
        data = np.zeros((10, 1))
        data[3] = 50
        star = {"label": "S1"}

        def total(star, t, data, weights, bank, rng):
            return float(data.sum())

        with mock.patch.object(rs, "score", total):
            self.assertEqual(rs.decide(star, 6, t, data, data, None), (50, 0))
            self.assertEqual(rs.decide(star, 6, t, data + 1, data, None), (60, 9))
            self.assertEqual(rs.decide(star, 6, t[:7], data[:7], data, None), (0, 0))

    def test_period_is_found_without_the_astrometric_orbit(self):
        rng = np.random.default_rng(4)
        t = np.sort(rng.uniform(-900, 900, 30))
        true = np.abs(rf.separation(t, (120.0, 0.2, 10.0, 70.0, 40.0), 1.2))
        curves = (rp.SEPS[None] - true[:, None]) ** 2 / 9
        freqs, best = rp.scan(t, curves)
        self.assertAlmostEqual(1 / freqs[np.argmin(best)], 120, delta=3)

    def test_separation_curves_find_two_stars(self):
        profile = self.spec.profile("T03500_p00", rf.SIGMA_LSF)
        one = self.spec.sample(profile, np.array([0.0]))[0]
        pair = self.spec.sample(profile, np.array([-20.0, 20.0])).mean(axis=0)
        curves = rp.separation_curves(np.array([one, pair]), np.ones(2) * 1e4, one)
        found = rp.SEPS[curves.argmin(axis=1)]
        self.assertLess(found[0], 5)
        self.assertAlmostEqual(found[1], 40, delta=4)

    def test_twin_mass_ratio_gives_the_observed_photocentre(self):
        for m1, m2 in ((0.55, 6.0), (1.0, 13.0), (0.3, 20.0)):
            q = rc.twin_mass_ratio(m1, m2)
            dark = m2 * rc.JUPITER
            size = dark / (m1 + dark) * ((m1 + dark) / (2 * m1)) ** (1 / 3)
            self.assertAlmostEqual(q / (1 + q) - q**4 / (1 + q**4), size, delta=2e-4)
            self.assertGreater(q, 0.9)

    def test_split_keeps_the_noise_and_moves_the_lines(self):
        profile = self.spec.profile("T03500_p00", rf.SIGMA_LSF)
        one = self.spec.sample(profile, np.zeros(3))
        same = rc.split(one, np.ones(3), np.zeros(3), 1.0)
        np.testing.assert_allclose(same, one, atol=1e-9)
        wide = rc.split(one, np.ones(3), np.array([0.0, 0.0, 40.0]), 1.0)
        pair = self.spec.sample(profile, np.array([-20.0, 20.0])).mean(axis=0)
        self.assertLess(np.abs(wide[2] - pair)[60:-60].max(), 0.02)

    def test_reduce_drops_empty_transits_and_masks_spikes(self):
        flux, error = self.spectra(0)
        flux[3] = np.nan
        flux[5, 100] = 50
        usable, data, w = rs.reduce(flux, error)
        self.assertEqual((usable.sum(), len(data), len(w)), (29, 29, 29))
        self.assertFalse(usable[3])
        self.assertLess(np.abs(data).max(), 1)

    def test_injected_binary_scores_above_its_control(self):
        rng = np.random.default_rng(4)
        _, data, w = rs.reduce(*self.spectra(0))
        t, data, w = rs.pair(rs.target_times(self.star), data, w, rng)
        seps = rf.separation(t, rf.nominal(self.star["orbit"]), 2 * self.star["m1"])
        mixed = rs.inject(data, w, seps, 0.9, self.spec, rng)
        null = rs.score(self.star, t, data, w, self.bank, rng)
        self.assertGreater(rs.score(self.star, t, mixed, w, self.bank, rng), null + 25)

    def test_transit_id_gives_time_and_telescope(self):
        # Transit of Gaia DR4 451800567787263872 with a published CCD time.
        day, telescope, row = rs.visit("39410766572737571")
        self.assertAlmostEqual(
            (day + rf.EPOCH) * 86400e9, 61579393334908924, delta=120e9
        )  # the spectrograph is crossed about 70 s after the first detector
        self.assertIn(telescope, (0, 1))
        self.assertIn(row, (4, 5, 6, 7))

    def test_width_changes_recover_added_variance(self):
        profile = self.spec.profile("T03500_p00", rf.SIGMA_LSF)
        broad = self.spec.profile("T03500_p00", np.hypot(rf.SIGMA_LSF, 5))
        data = rs.flatten(
            np.concatenate([self.spec.sample(p, np.zeros(10)) for p in (profile, broad)])
        )
        change, _ = rs.width_changes(data, np.ones(20))
        self.assertAlmostEqual(change[10:].mean() - change[:10].mean(), 25, delta=5)

    def test_read_zip_uses_the_released_layout(self):
        text = io.StringIO()
        text.write("source_id,transit_id,wavelength,flux,flux_error\n")
        for k in range(961):
            value = "" if k < 60 else "1.0"
            text.write(f"1,77,{846 + k * 0.025:.3f},{value},{value and '0.1'}\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("a.csv", text.getvalue())
            ids, flux, _ = rs.read_zip(path)
        self.assertEqual(ids, ["77"])
        self.assertEqual(flux.shape, (1, len(rs.WAVE)))
        self.assertTrue(np.isnan(flux[0, 0]))
        self.assertEqual(flux[0, -1], 1.0)


if __name__ == "__main__":
    unittest.main()
