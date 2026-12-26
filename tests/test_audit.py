import csv
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from gaia_wobble.audit import audit, split
from gaia_wobble.ingest import CUT, DAY, START, reduce_visit


class VisitTests(unittest.TestCase):
    def row(self):
        return dict(
            blended="false",
            g_class="0",
            g_mag="8",
            parallax_factor_al="0.12",
            obs_time_bary_corr="0",
            obs_time_tcb=",".join([str(CUT)] * 10),
            scan_pos_angle="0,179,-179,179,-179,179,-179,179,-179,0",
            centroid_pos_al="123,1,1,1,1,1,1,1,1,999",
            centroid_pos_error_al=",".join(["1"] * 10),
            ccd_proc_flags=",".join(["0"] * 9 + ["528"]),
            gates=",".join(["0"] * 10),
        )

    def test_angle_and_flag(self):
        time, (_, theta, _, y, sigma) = reduce_visit(self.row(), Counter())
        self.assertEqual(time, CUT)
        self.assertAlmostEqual(abs(theta), np.pi)
        self.assertAlmostEqual(y, 1)
        self.assertAlmostEqual(sigma, 1 / np.sqrt(8))

    def test_gate(self):
        row = self.row()
        row.update(
            ccd_proc_flags="0,9040,832,832,832,832,832,832,832,528", gates=",".join(["4"] * 10)
        )
        self.assertIsNone(reduce_visit(row, Counter(), 0))
        self.assertIsNotNone(reduce_visit(row, Counter(), 4))
        row["blended"] = "true"
        self.assertIsNone(reduce_visit(row, Counter(), 4))

    def test_exact_time(self):
        raw = np.array([CUT - 1, CUT, CUT + 1])
        test, train = split(raw, "early")
        self.assertEqual(test.tolist(), [True, True, False])
        self.assertFalse(np.any(train & test))

    def test_temporal_gap(self):
        boundary = (START + 1644) * DAY
        raw = np.array([CUT, boundary - 4 * DAY, boundary - 2 * DAY, boundary])
        test, train = split(raw, "final")
        self.assertEqual(train.tolist(), [False, True, False, False])
        self.assertEqual(test.tolist(), [False, False, False, True])

    def test_no_leakage(self):
        with np.load("survey/epochs.npz") as source:
            data = source["637329067477530368_4"]
            raw = source["637329067477530368_4_tcb"]
        for mode in ("early", "final"):
            test, _ = split(raw, mode)
            changed = data.copy()
            changed[3, test] += 100
            before = audit(data, raw, mode)
            after = audit(changed, raw, mode)
            for kind in ("single", "acceleration", "orbit"):
                for k in ("jitter", "period"):
                    self.assertEqual(before[kind][k], after[kind][k])
                self.assertGreater(after[kind]["rmse"], 90)
                self.assertGreater(after[kind]["nll"], before[kind]["nll"])

    def test_export(self):
        with Path("survey/audit.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4 * len(set(r["id"] for r in rows)))
        for r in rows:
            self.assertLessEqual(int(r["training"]) + int(r["held"]), int(r["visits"]))
            self.assertEqual(bool(r["orbit_nll"]), r["status"] == "Scored")
