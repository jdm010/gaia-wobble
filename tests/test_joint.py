"""Offline unit tests for joint.py (HD 81040 astrometry + RV cross-check)."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from gaia_wobble import joint
from gaia_wobble.physics import design, orbit

ROOT = Path(__file__).resolve().parents[1]


class TestClock(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(joint.START, 1666)
        self.assertEqual(joint.JD_J2010, 2455197.5)
        self.assertAlmostEqual(joint.JD0, 2456863.5, places=9)
        self.assertAlmostEqual(joint.JD_J2010 + joint.START, joint.JD0, places=9)

    def test_ast_clock(self):
        day = joint.DAY_NS
        self.assertAlmostEqual(joint.ast_clock(0, 0), -1666.0, places=9)
        self.assertAlmostEqual(joint.ast_clock(1666 * day, 0), 0.0, places=9)
        self.assertAlmostEqual(joint.ast_clock(0, 10 * day), -1656.0, places=9)
        self.assertAlmostEqual(joint.ast_clock(2000 * day, 0.5 * day), 334.5, places=9)

    def test_rv_clock(self):
        self.assertAlmostEqual(joint.rv_clock(2456863.5), 0.0, places=9)
        self.assertAlmostEqual(joint.rv_clock(2457031.56592), 168.06592, places=6)
        self.assertAlmostEqual(joint.rv_clock(2452308.63310), -4554.8669, places=6)

    def test_ast_clock_matches_saved_epochs(self):
        """A raw Gaia visit converted with ast_clock matches epochs.npz."""
        raw_path = ROOT / "data" / "hd81040.raw"
        if not raw_path.exists():
            self.skipTest("raw Gaia CSV not present")
        ast = joint.load_astrometry()
        rows = list(csv.DictReader(raw_path.open()))
        best = None
        for r in rows:
            if not r["parallax_factor_al"] or not r["obs_time_bary_corr"]:
                continue
            tccd = np.array([int(x) for x in r["obs_time_tcb"].strip("()").split(",")])
            t = joint.ast_clock(tccd.mean(), float(r["obs_time_bary_corr"]))
            diff = float(np.min(np.abs(ast["t"] - t)))
            if best is None or diff < best[0]:
                best = (diff, t)
        self.assertIsNotNone(best)
        self.assertLess(best[0], 1e-3)  # < ~90 s; CCD mean vs error-weighted mean


class TestPhysics(unittest.TestCase):
    def test_ti_campbell_roundtrip(self):
        rng = np.random.default_rng(7)
        for _ in range(50):
            a0 = rng.uniform(0.05, 2.0)
            inc = rng.uniform(0.05, np.pi - 0.05)
            w = rng.uniform(0.0, 2.0 * np.pi)
            node = rng.uniform(0.0, 2.0 * np.pi)
            A, B, F, G = joint.ti_constants(a0, inc, w, node)
            a0b, incb, wb, nodeb = joint.campbell_from_ti(A, B, F, G)
            self.assertAlmostEqual(a0b, a0, places=9)
            self.assertAlmostEqual(incb, inc, places=8)
            dw = abs((wb - w + np.pi / 2) % np.pi - np.pi / 2)
            # Reducing w by pi must turn the node by pi as well.
            node = node + np.pi * (w >= np.pi)
            dn = abs((nodeb - node + np.pi) % (2 * np.pi) - np.pi)
            self.assertLess(dw, 1e-7)
            self.assertLess(dn, 1e-7)

    def test_ambiguity_flips_rv_sign(self):
        a0, inc, w, node = 0.4, 1.0, 0.7, 0.3
        A1, B1, F1, G1 = joint.ti_constants(a0, inc, w, node)
        A2, B2, F2, G2 = joint.ti_constants(a0, inc, w + np.pi, node + np.pi)
        for x, y in zip((A1, B1, F1, G1), (A2, B2, F2, G2)):
            self.assertAlmostEqual(x, y, places=12)
        t = np.linspace(-3000, 300, 50)
        g1 = joint.rv_shape(t, 1000.0, 0.5, 1.9, w)
        g2 = joint.rv_shape(t, 1000.0, 0.5, 1.9, w + np.pi)
        np.testing.assert_allclose(g1, -g2, atol=1e-12)

    def test_rv_k_and_mass_consistent_with_literature(self):
        # Sozzetti et al. 2006: P=1001.7 d, e=0.526, K=168 m/s, m sin i=6.86 MJup.
        P, e, K, plx = 1001.7, 0.526, 168.0, 29.063
        m_sini = joint.mass_from_rv(K, P, e, m_star=0.96, inc=np.pi / 2.0)
        self.assertAlmostEqual(m_sini, 6.86, delta=0.15)
        # Build the same orbit astrometrically (edge-on) and check K and mass.
        a0 = K * P * joint.DAY_S * np.sqrt(1.0 - e * e) / (2.0 * np.pi * joint.AU_M) * plx
        self.assertAlmostEqual(joint.rv_k(a0, plx, P, e, np.pi / 2.0), K, places=6)
        m_ast = joint.companion_mass_mjup(a0, plx, P, m_star=0.96)
        self.assertAlmostEqual(m_ast, m_sini, delta=0.05)
        # Inclined orbit: true mass = m sin i / sin i.
        inc = np.radians(60.0)
        m_true = joint.companion_mass_mjup(a0, plx, P, m_star=0.96)
        self.assertAlmostEqual(
            joint.mass_from_rv(K, P, e, 0.96, inc), m_true / np.sin(inc), delta=0.1
        )

    def test_rv_shape_periodic_and_zero_mean(self):
        t = np.linspace(0.0, 1000.0, 2001)
        g = joint.rv_shape(t, 1000.0, 0.5, 1.2, 0.8)
        self.assertAlmostEqual(float(np.mean(g)), 0.0, delta=0.02)
        np.testing.assert_allclose(g[0], g[-1], atol=1e-10)


class TestDataIntegrity(unittest.TestCase):
    def test_rv_csv(self):
        path = ROOT / "survey" / "hd81040_rv.csv"
        with path.open() as f:
            reader = csv.DictReader(f)
            self.assertEqual(
                reader.fieldnames, ["time_bjd", "rv_ms", "err_ms", "instrument", "reference"]
            )
            rows = list(reader)
        self.assertEqual(len(rows), 34)
        pub = [r for r in rows if "Sozzetti et al. 2006" in r["reference"]]
        self.assertEqual(len(pub), 26)
        self.assertEqual(sum(r["instrument"] == "HIRES" for r in pub), 3)
        self.assertEqual(sum(r["instrument"] == "ELODIE" for r in pub), 23)
        self.assertEqual(sum(r["instrument"] == "SOPHIE" for r in rows), 8)
        for r in rows:
            t, v, e = float(r["time_bjd"]), float(r["rv_ms"]), float(r["err_ms"])
            self.assertTrue(np.isfinite(t) and np.isfinite(v) and np.isfinite(e))
            self.assertGreater(e, 0.0)
            self.assertGreater(t, 2450000.0)
            self.assertLess(t, 2458000.0)
            self.assertGreater(v, 48000.0)
            self.assertLess(v, 50000.0)
        # Spot-check rows against Table 1 of Sozzetti et al. 2006 (arXiv).
        by_key = {(r["instrument"], round(float(r["time_bjd"]), 5)): r for r in rows}
        checks = [
            ("HIRES", 2451291.36542, 49319.0, 12.0),
            ("HIRES", 2451293.37376, 49312.0, 14.0),
            ("HIRES", 2451545.63921, 49088.0, 9.0),
            ("ELODIE", 2452308.63310, 49399.0, 12.0),
            ("ELODIE", 2453518.35250, 49234.0, 13.0),
            ("SOPHIE", 2456998.66134, 49312.5, 4.05),
            ("SOPHIE", 2457035.53822, 49326.25, 1.71),
        ]
        for inst, t, v, e in checks:
            r = by_key[(inst, round(t, 5))]
            self.assertAlmostEqual(float(r["rv_ms"]), v, places=3)
            self.assertAlmostEqual(float(r["err_ms"]), e, places=3)

    def test_photometry_csv(self):
        path = ROOT / "survey" / "hd81040_photometry.csv"
        with path.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            self.assertIn("g_obs_time", reader.fieldnames)
            self.assertIn("g_flux", reader.fieldnames)
            self.assertIn("source_id", reader.fieldnames)
        self.assertEqual(len(rows), 73)
        self.assertTrue(all(r["source_id"] == joint.SOURCE for r in rows))
        self.assertTrue(all(float(r["g_obs_time"]) > 0 for r in rows))

    def test_epochs_npz(self):
        ast = joint.load_astrometry()
        self.assertEqual(ast["n"], 58)
        self.assertEqual(ast["t"].shape, (58,))
        self.assertTrue(np.all(np.isfinite(ast["y"])))
        self.assertTrue(np.all(ast["err"] > 0))
        self.assertGreater(ast["t"].min(), 100.0)
        self.assertLess(ast["t"].max(), 2000.0)
        self.assertTrue(np.all(np.abs(ast["pf"]) <= 1.0))

    def test_report_file(self):
        path = ROOT / "web" / "joint_data.js"
        if not path.exists():
            self.skipTest("web/joint_data.js not generated yet")
        text = path.read_text().strip()
        self.assertTrue(text.startswith("const jointReport = "))
        self.assertTrue(text.endswith(";"))
        report = json.loads(text[len("const jointReport = ") : -1])
        for key in (
            "rv",
            "astrometry",
            "rv_fit",
            "joint",
            "curve_joint",
            "curve_astrometry",
            "rms",
            "notes",
            "sources",
        ):
            self.assertIn(key, report)
        self.assertEqual(len(report["rv"]), 34)
        self.assertEqual(len(report["curve_joint"]), 300)
        self.assertEqual(len(report["curve_astrometry"]), 300)
        for key in ("period", "ecc", "K", "inclination", "mass_mjup", "mass_lo", "mass_hi"):
            self.assertIn(key, report["joint"])
        self.assertLessEqual(report["joint"]["mass_lo"], report["joint"]["mass_mjup"])
        self.assertGreaterEqual(report["joint"]["mass_hi"], report["joint"]["mass_mjup"])
        self.assertTrue(all("url" in s and "name" in s for s in report["sources"]))


class TestSyntheticRecovery(unittest.TestCase):
    """Recover a known companion from simulated astrometry + RV."""

    @classmethod
    def setUpClass(cls):
        ast = joint.load_astrometry()
        rv = joint.load_rv()
        rng = np.random.default_rng(12345)
        cls.truth = dict(
            period=980.0,
            ecc=0.45,
            phase=1.8,
            a0_mas=0.42,
            inc=np.radians(65.0),
            omega=np.radians(75.0),
            node=np.radians(40.0),
            plx=29.0,
            jitter_rv=8.0,
        )
        tr = cls.truth
        A, B, F, G = joint.ti_constants(tr["a0_mas"], tr["inc"], tr["omega"], tr["node"])
        X, Y = orbit(ast["t"], tr["period"], tr["ecc"], tr["phase"])
        orb = X * (B * np.sin(ast["theta"]) + A * np.cos(ast["theta"])) + Y * (
            G * np.sin(ast["theta"]) + F * np.cos(ast["theta"])
        )
        c5 = np.array([300.0, -100.0, -150.0, 35.0, tr["plx"]])
        y = design(ast["t"], ast["theta"], ast["pf"]) @ c5 + orb + rng.normal(0.0, ast["err"])
        cls.ast_s = dict(ast)
        cls.ast_s["y"] = y
        tr["K"] = joint.rv_k(tr["a0_mas"], tr["plx"], tr["period"], tr["ecc"], tr["inc"])
        tr["mass"] = joint.companion_mass_mjup(tr["a0_mas"], tr["plx"], tr["period"], m_star=0.96)
        offs = {"ELODIE": 0.0, "HIRES": -55.0, "SOPHIE": 70.0}
        v = (
            np.array([offs[i] for i in rv["inst"]])
            + tr["K"] * joint.rv_shape(rv["t"], tr["period"], tr["ecc"], tr["phase"], tr["omega"])
            + rng.normal(0.0, np.hypot(rv["err"], tr["jitter_rv"]))
            + 49300.0
        )
        cls.rv_s = dict(rv)
        cls.rv_s["v"] = v
        cls.ast_fit = joint.fit_astrometry(cls.ast_s, n_seeds=8)
        cls.rv_fit = joint.fit_rv(cls.rv_s, n_seeds=6)
        cls.joint_fit = joint.fit_joint(
            cls.ast_s, cls.rv_s, ast_fit=cls.ast_fit, rv_fit=cls.rv_fit, coarse_grid=False
        )

    def test_astrometry_only_recovers_orbit(self):
        tr, af = self.truth, self.ast_fit
        self.assertLess(abs(af["period"] - tr["period"]) / tr["period"], 0.03)
        self.assertLess(abs(af["ecc"] - tr["ecc"]), 0.12)
        self.assertLess(abs(af["K_pred_ms"] - tr["K"]) / tr["K"], 0.35)
        self.assertLess(af["rms_mas"], af["null_rms_mas"])

    def test_rv_only_recovers_K(self):
        tr, rf = self.truth, self.rv_fit
        self.assertLess(abs(rf["period"] - tr["period"]) / tr["period"], 0.02)
        self.assertLess(abs(rf["ecc"] - tr["ecc"]), 0.08)
        self.assertLess(abs(rf["K_ms"] - tr["K"]) / tr["K"], 0.08)

    def test_joint_recovers_mass_inclination_K(self):
        tr, jf = self.truth, self.joint_fit
        self.assertLess(abs(jf["mass_mjup"] - tr["mass"]) / tr["mass"], 0.10)
        self.assertLess(abs(np.degrees(jf["inclination_rad"] - tr["inc"])), 5.0)
        self.assertLess(abs(jf["K_ms"] - tr["K"]) / tr["K"], 0.05)
        self.assertLess(abs(jf["period"] - tr["period"]) / tr["period"], 0.02)
        self.assertLess(abs(jf["ecc"] - tr["ecc"]), 0.08)

    def test_astrometry_prediction_beats_constant(self):
        # Phase drifts over a 15-year extrapolation, so the fitted orbit is only
        # guaranteed to match in shape. The true orbit must match outright.
        pred = joint.rv_prediction_test(self.ast_fit, self.rv_s)
        self.assertLess(pred["rms_phasefree"], 0.6 * pred["rms_constant"])
        tr = self.truth
        exact = dict(
            self.ast_fit,
            period=tr["period"],
            ecc=tr["ecc"],
            phase=tr["phase"],
            omega_rad=tr["omega"],
            K_pred_ms=tr["K"],
        )
        self.assertLess(joint.rv_prediction_test(exact, self.rv_s)["rms"], 25.0)


if __name__ == "__main__":
    unittest.main()
