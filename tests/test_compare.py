"""Cross-stage checks for exports and the benchmark."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np


class ComparisonTests(unittest.TestCase):
    def test_predictions_consistent(self):
        def read(name):
            return json.loads(Path("web", name + ".js").read_text().split("=", 1)[1].rstrip(";\n"))

        cases = read("fits")
        baselines = [read("real"), *read("data")["cases"], cases["stress"]]
        for index, baseline in enumerate(baselines):
            case = cases[str(index)]
            self.assertAlmostEqual(case["nullRms"], baseline["nullRms"], places=7)
            t, th, m, p, sigma = np.array(case["scans"]).T
            from gaia_wobble.physics import design

            orbit = (
                design(t, th, 0, case["period"], case["ecc"], case["phase"])[:, 5:] @ case["coeff"]
            )
            np.testing.assert_allclose(orbit, p, atol=1e-5)
            self.assertAlmostEqual(
                np.mean((m - p)[: case["held"]] ** 2) ** 0.5, case["rms"], places=5
            )

    def test_benchmark_coverage(self):
        with open("survey/published.csv") as f:
            ids = [r["source_id"] for r in csv.DictReader(f)]
        with open("survey/comparison.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(ids, [r["source_id"] for r in rows])
        self.assertTrue(np.isfinite([[float(v) for v in r.values()] for r in rows]).all())


class PlannerAudit(unittest.TestCase):
    def test_joint_information_by_direct_log_determinant(self):
        clouds = json.loads(Path("web/clouds.js").read_text().split("=", 1)[1].rstrip(";\n"))
        with open("survey/plans.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 100)
        for row in rows:
            samples = np.asarray(clouds[int(row["case"])]["samples"])
            p, a, b, f, g = samples.T
            noise = float(row["noise_mas"])

            def gain(offsets):
                axes = []
                for offset in offsets:
                    phase = 2 * np.pi * (2009 + offset) / p
                    axes.extend(
                        [
                            a * np.cos(phase) + f * np.sin(phase),
                            b * np.cos(phase) + g * np.sin(phase),
                        ]
                    )
                sign, logdet = np.linalg.slogdet(np.eye(len(axes)) + np.cov(axes) / noise**2)
                self.assertEqual(sign, 1)
                return logdet / (2 * np.log(2))

            n = int(row["visit_count"])
            dates = list(map(int, row["offset_days"].split()))
            self.assertEqual(len(dates), n)
            self.assertTrue(np.all(np.diff(sorted(dates)) >= 28))
            self.assertAlmostEqual(gain(dates), float(row["planned_bits"]), places=8)
            uniform = [368.5] if n == 1 else np.linspace(7, 730, n)
            self.assertAlmostEqual(gain(uniform), float(row["uniform_bits"]), places=8)
