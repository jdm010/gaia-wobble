import json
import unittest

import numpy as np

from gaia_wobble.eccentric import reconstruct_eccentric
from gaia_wobble.physics import design


def simulate_eccentric(seed, amplitude, period, tilt, noise, e=0.0, phase=0.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 2009, 96))
    theta = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t / 365.25 + theta)
    sigma = noise * rng.uniform(0.8, 1.2, len(t))
    node = rng.uniform(-0.45, 0.45)
    c, s = np.cos(node), np.sin(node)
    coeff = np.r_[rng.normal(size=4) * 8, 50.0, amplitude * np.array([c, s, -tilt * s, tilt * c])]
    A = design(t, theta, pf, period, e, phase)
    y = A @ coeff + rng.normal(size=len(t)) * sigma
    return np.array([t, theta, pf, y, sigma])


class EccentricTests(unittest.TestCase):
    def setUp(self):
        self.data = simulate_eccentric(1, 0.8, 770, 0.6, 0.12, e=0.6, phase=1.2)

    def test_eccentric_recovery(self):
        result = reconstruct_eccentric(self.data, 12)
        self.assertLess(abs(result["period"] / 770 - 1), 0.03)
        self.assertLess(abs(result["ecc"] - 0.6), 0.15)
        dphase = abs((result["phase"] - 1.2 + np.pi) % (2 * np.pi) - np.pi)
        self.assertLess(dphase, 0.25)
        self.assertGreater(result["deltaBic"], 10)
        self.assertGreater(result["chi2"], 0)
        self.assertLess(result["rms"], result["nullRms"])
        self.assertEqual(len(result["scans"]), 96)
        self.assertEqual(len(result["coeff"]), 4)
        self.assertTrue(110 <= result["period"] <= 1600)
        self.assertTrue(0 <= result["ecc"] <= 0.85)
        self.assertTrue(0 <= result["phase"] < 2 * np.pi)
        self.assertIsNone(result["score"])
        self.assertIsNone(result["truth"])
        json.dumps(result, allow_nan=False)

    def test_held_out_prediction_matches_scans(self):
        result = reconstruct_eccentric(self.data, 12)
        held = np.array(result["scans"][:12])
        rms = np.mean((held[:, 2] - held[:, 3]) ** 2) ** 0.5
        self.assertAlmostEqual(result["rms"], rms, places=4)
        from gaia_wobble.experiment import reconstruct

        null_rms = reconstruct(self.data, None, held=12)["nullRms"]
        self.assertAlmostEqual(result["nullRms"], null_rms, places=4)

    def test_early_scans_never_used_for_fit(self):
        before = reconstruct_eccentric(self.data, 12)
        self.data[3, :12] += 100
        after = reconstruct_eccentric(self.data, 12)
        for key in (
            "period",
            "coeff",
            "ecc",
            "phase",
            "chi2",
            "deltaBic",
            "score",
            "truth",
            "held",
        ):
            self.assertEqual(before[key], after[key])
        self.assertGreater(after["rms"], 90)
        self.assertGreater(after["nullRms"], 90)
        self.assertNotEqual(before["scans"][0], after["scans"][0])
        self.assertEqual(before["scans"][12], after["scans"][12])

    def test_circular_signal_not_favoured_as_eccentric(self):
        data = simulate_eccentric(12, 0.6, 300, 0.4, 0.15, e=0.0, phase=0.0)
        result = reconstruct_eccentric(data, 12)
        self.assertLess(result["deltaBic"], 0)


if __name__ == "__main__":
    unittest.main()
