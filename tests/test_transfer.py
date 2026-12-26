import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from gaia_wobble.transfer import Projection, TransferNet


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.schedule = np.load("survey/hd.npy")
        self.p = Projection(self.schedule)
        self.y = np.random.default_rng(42).normal(size=(len(self.p.times), 4))

    def test_projection_invariance_and_target_isolation(self):
        a, _, score = self.p.encode(self.y, self.y)
        b, target, other = self.p.encode(self.y + self.p.base @ np.ones((5, 4)), self.y * 0)
        torch.testing.assert_close(a, b)
        self.assertEqual(target.abs().sum(), 0)
        np.testing.assert_allclose(score, other)

    def test_batch_independence(self):
        a, target, peak = self.p.encode(self.y, self.y)
        b, t, q = self.p.encode(self.y[:, 2:3], self.y[:, 2:3])
        torch.testing.assert_close(a[2], b[0])
        torch.testing.assert_close(target[2], t[0])
        np.testing.assert_allclose(peak[2], q[0])

    def test_orbit_recovery(self):
        y = self.p.xy[79, :, 0:1] * self.p.base[:, 0:1]
        x, _, _ = self.p.encode(y, y)
        np.testing.assert_allclose(x[0, :, 4:6], self.p.xy[79], atol=1e-6)

    def test_frozen_mixed_scores(self):
        from gaia_wobble.injections import schedules, split_ids
        from gaia_wobble.transfer import SEED, simulations

        checkpoint = torch.load("models/transfer.pt", map_location="cpu", weights_only=True)
        sid = split_ids()["test"][0]
        x, _, y, peak, _ = simulations(
            schedules()[sid], 200, np.random.default_rng(SEED + 2), "mixed"
        )
        with open("survey/transfer.csv") as f:
            rows = [r for r in csv.DictReader(f) if r["source"] == sid and r["scenario"] == "mixed"]
        self.assertEqual([int(r["label"]) for r in rows], y.tolist())
        np.testing.assert_allclose([float(r["peak"]) for r in rows], peak, rtol=1e-5)
        for name, key in [("transformer", "weights"), ("plain", "plain")]:
            net = TransferNet().eval()
            net.load_state_dict(checkpoint[key])
            with torch.no_grad():
                result = torch.cat([net(b)[0] for b in x.split(40)]).numpy()
            np.testing.assert_allclose(result, [float(r[name]) for r in rows], atol=2e-5)

    def test_export(self):
        from gaia_wobble.injections import split_ids
        from gaia_wobble.transfer_metrics import metrics, threshold

        report = json.loads(
            Path("web/transfer_data.js").read_text().split("=", 1)[1].strip().rstrip(";")
        )
        checkpoint = torch.load("models/transfer.pt", map_location="cpu", weights_only=True)
        TransferNet().load_state_dict(checkpoint["weights"])
        self.assertEqual(report["splits"], checkpoint["splits"])
        self.assertEqual(split_ids(), report["splits"])
        with open("survey/transfer.csv") as f:
            rows = list(csv.DictReader(f))
        cal = [r for r in rows if r["scenario"] == "cal"]
        self.assertTrue(all(r["label"] == "0" for r in cal))
        self.assertEqual({r["source"] for r in cal}, set(report["splits"]["cal"]))
        for name, cut in report["thresholds"].items():
            self.assertEqual(cut, threshold([float(r[name]) for r in cal]))
            for case, results in report["results"].items():
                test = [r for r in rows if r["scenario"] == case]
                self.assertEqual({r["source"] for r in test}, set(report["splits"]["test"]))
                m = metrics([int(r["label"]) for r in test], [float(r[name]) for r in test], cut)
                self.assertEqual(json.loads(json.dumps(m)), results[name])
