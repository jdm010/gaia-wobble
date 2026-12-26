import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from gaia_wobble.challenge import KEYS, KINDS, SEED, TransferNet, features, sample, score
from gaia_wobble.injections import schedules, split_ids
from gaia_wobble.transfer_metrics import metrics, threshold


class ChallengeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedules = schedules()
        cls.groups = split_ids()
        cls.sid = cls.groups["test"][0]
        cls.schedule = cls.schedules[cls.sid]

    def test_angle_bias_and_acceleration(self):
        t, a = self.schedule[:2]
        y = np.random.default_rng(80).normal(size=(len(t), 2))
        x, base, adj = features(self.schedule, y)
        bias = np.sin(2 * a) + (t / 365.25) ** 2 * np.cos(a)
        x2, base2, adj2 = features(self.schedule, y + bias[:, None])
        torch.testing.assert_close(x[:, :, 13:], x2[:, :, 13:])
        np.testing.assert_allclose(adj, adj2)
        self.assertFalse(np.allclose(base, base2))

    def test_paired(self):
        x, y, kinds, p, q = sample(self.schedule, np.random.default_rng(7), 3)
        self.assertEqual(x.shape, (24, len(self.schedule[0]), 21))
        self.assertEqual(y.tolist(), [0, 1] * 12)
        for kind in KINDS:
            self.assertEqual(kinds.count(kind), 6)
        self.assertTrue(torch.isfinite(x).all())

    def test_export(self):
        report = json.loads(
            Path("web/mimic_data.js").read_text().split("=", 1)[1].strip().rstrip(";")
        )
        self.assertEqual(self.groups, report["splits"])
        twins = report["twins"]
        self.assertEqual([c["source"] for c in twins["checks"]], self.groups["test"])
        for c in twins["checks"]:
            self.assertLess(c["maxError"], 1e-12)
            self.assertAlmostEqual(*c["logits"], places=5)
        np.testing.assert_allclose(twins["planet"], twins["binary"], atol=1e-12)
        with open("survey/transfer.csv") as f:
            old = threshold(
                [float(r["transformer"]) for r in csv.DictReader(f) if r["scenario"] == "cal"]
            )
        self.assertEqual(old, report["frozenThreshold"])
        with open("survey/challenge.csv") as stream:
            rows = list(csv.DictReader(stream))
        for split in ("cal", "test"):
            selected = [r for r in rows if r["split"] == split]
            self.assertEqual({r["source"] for r in selected}, set(self.groups[split]))
            labels = [0] if split == "cal" else [0, 1]
            self.assertEqual([int(r["label"]) for r in selected], labels * 2048)
        for k in KEYS:
            cut = threshold([float(r[k]) for r in rows if r["split"] == "cal"])
            self.assertEqual(cut, report["thresholds"][k])
            for kind in ("all", *KINDS):
                test = [r for r in rows if r["split"] == "test" and kind in ("all", r["kind"])]
                m = metrics([int(r["label"]) for r in test], [float(r[k]) for r in test], cut)
                self.assertEqual(m, report["results"][kind][k])
        x, _, _, peak, adjusted = sample(self.schedule, np.random.default_rng(SEED + 2), 64)
        nets = []
        for file, width in [("models/challenge.pt", 21), ("models/transfer.pt", 13)]:
            net = TransferNet(width).eval()
            ckpt = torch.load(file, map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["splits"], self.groups)
            net.load_state_dict(ckpt["weights"])
            nets.append(net)
        for key, values in zip(KEYS, (*score(*nets, x), peak, adjusted)):
            np.testing.assert_allclose(
                values, [float(r[key]) for r in rows if r["source"] == self.sid], atol=2e-5
            )
