"""Check the standalone survey without relying on archive access."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from gaia_wobble.experiment import reconstruct, simulate
from gaia_wobble.recovery import inject


class SurveyTests(unittest.TestCase):
    def test_no_holdout(self):
        data = simulate(np.random.default_rng(2), 0.6, 420, 0.4, 0.15)
        case = reconstruct(data, None, held=0)
        self.assertIsNone(case["rms"])
        self.assertIsNone(case["nullRms"])
        json.dumps(case, allow_nan=False)

    def test_injection_repeatable(self):
        with open("survey/published.csv") as f:
            row = next(csv.DictReader(f))
        rng = np.random.default_rng(41)
        with open("survey/recovery.csv") as f:
            expected = next(csv.DictReader(f))
        self.assertEqual(row["source_id"], expected["source_id"])
        self.assertEqual(
            sum(inject(row, rng) for _ in range(10)), int(expected["within_5_percent_of_10"])
        )

    def test_bundled_rows(self):
        text = Path("web/catalogue.js").read_text()
        rows = json.loads(text.split("=", 1)[1].strip().rstrip(";"))
        self.assertGreaterEqual(len(rows), 400)
        with np.load("survey/visits.npz", allow_pickle=False) as snapshots:
            self.assertTrue(
                set(snapshots.files).issubset({r["id"] for r in rows if not r.get("summary")})
            )
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for r in rows:
            self.assertTrue(r["id"].isdigit())
            self.assertTrue(np.isfinite(r["coeff"]).all())
            if r.get("summary"):
                self.assertEqual(r["scans"], [])
                self.assertTrue(0 <= r["hits"] <= 10)
            else:
                self.assertEqual(r["held"], sum(s[0] < 127 for s in r["scans"]))
                self.assertGreaterEqual(len(r["scans"]) - r["held"], 20)
                if r["held"]:
                    data = np.array(r["scans"][: r["held"]])
                    self.assertAlmostEqual(
                        r["rms"], np.mean((data[:, 2] - data[:, 3]) ** 2) ** 0.5, places=5
                    )
