import json
import unittest
from pathlib import Path

import numpy as np

from gaia_wobble.experiment import reconstruct, search, simulate


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.data = simulate(np.random.default_rng(123), 0.8, 770, 0.6, 0.12)

    def test_period_recovery(self):
        period, features = search(self.data[:, 12:])
        self.assertLess(abs(period / 770 - 1), 0.05)
        self.assertTrue(np.isfinite(features).all())

    def test_early_scans_never_used_for_fit(self):
        model = json.loads(Path("models/weights.json").read_text())
        before = reconstruct(self.data, model)
        self.data[3, :12] += 100
        after = reconstruct(self.data, model)
        for key in ("score", "period", "coeff"):
            self.assertEqual(before[key], after[key])
        self.assertGreater(after["rms"], 90)
        self.assertGreater(after["nullRms"], 90)

    def test_fit_prediction_matches_export(self):
        model = json.loads(Path("models/weights.json").read_text())
        result = reconstruct(self.data, model)
        held = np.array(result["scans"][:12])
        rms = np.mean((held[:, 2] - held[:, 3]) ** 2) ** 0.5
        self.assertAlmostEqual(result["rms"], rms, places=5)
