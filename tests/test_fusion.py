"""Tests for the sensor-fusion experiment."""

import inspect
import math
import os
import unittest

# Keep this review suite within the two-thread budget even if the caller did
# not export thread limits (BLAS libraries read these at import time).
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "2"

import numpy as np
import torch

torch.set_num_threads(2)

from gaia_wobble import fusion, fusion_sim, injections
from gaia_wobble import fusion_metrics as fm
from gaia_wobble import transfer_metrics as tm

SUBSETS = fusion.SUBSETS
NO_W = tuple(s for s in SUBSETS if "W" not in s)
WITH_W = tuple(s for s in SUBSETS if "W" in s)
SENSORS = "PVW"


def _perturb(trials, sensor, seed=3):
    """Return deep-copied trials with one sensor's measurements corrupted."""
    rng = np.random.default_rng(seed)
    out = []
    for d in trials:
        e = {}
        for k, v in d.items():
            e[k] = (
                v.copy() if isinstance(v, np.ndarray) else (dict(v) if isinstance(v, dict) else v)
            )
        if sensor == "P":
            e["mag"] = e["mag"] + rng.normal(0.0, 50.0, len(e["mag"]))
            e["mag_err"] = e["mag_err"] * 3.0 + 1.0
        elif sensor == "V":
            e["rv"] = e["rv"] + rng.normal(0.0, 500.0, e["rv"].shape)
            e["rv_err"] = e["rv_err"] * 2.0 + 10.0
            e["rv_t"] = e["rv_t"] + rng.uniform(-5.0, 5.0, e["rv_t"].shape)
        elif sensor == "W":
            e["width"] = e["width"] + rng.normal(0.0, 3000.0, e["width"].shape)
            e["width_err"] = e["width_err"] * 2.0 + 50.0
        else:
            raise ValueError(sensor)
        out.append(e)
    return out


class _Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        found = injections.schedules()
        cls.schedules = found
        cls.ids = sorted(found)
        cls.schedule = found[cls.ids[0]]
        cls.encoder = fusion.Encoder(cls.schedule)
        rng = np.random.default_rng(7)
        cls.trials = [
            fusion_sim.simulate(cls.schedule, rng, kind)
            for kind in fusion_sim.BACKGROUNDS
            for _ in range(2)
        ]
        cls.plain = cls.encoder.encode(cls.trials, False)
        cls.joint = cls.encoder.encode(cls.trials, True)


class SensorMaskTests(_Fixture):
    def test_mask_zeroes_every_hidden_channel_and_sets_flags(self):
        for subset in SUBSETS:
            block = self.joint if "V" in subset else self.plain
            ast, rv, glob = fusion.mask(*block, subset)
            flags = glob[:, fusion.GLOBAL :]
            expect = torch.tensor([[float(s in subset) for s in "PVW"]]).expand(len(glob), 3)
            self.assertTrue(torch.equal(flags, expect), subset)
            summary = glob[:, : fusion.GLOBAL]
            # Every column excluded by columns() must be exactly zero.
            keep = set(fusion.columns(subset))
            for j in sorted(set(range(fusion.GLOBAL)) - keep):
                self.assertTrue(torch.all(summary[:, j] == 0), (subset, j))
            if "P" not in subset:
                self.assertTrue(torch.all(ast[..., 16:] == 0), subset)
            if "W" not in subset:
                self.assertTrue(torch.all(rv[..., 8:] == 0), subset)
            if "V" not in subset:
                self.assertTrue(torch.all(rv == 0), subset)
        expected_columns = {
            "A": [0, 1, 2, 3],
            "AP": [0, 1, 2, 3, 4, 5, 6, 7],
            "AV": [0, 1, 2, 3, 8, 9, 10],
            "APV": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "AVW": [0, 1, 2, 3, 8, 9, 10, 11, 12],
            "APVW": list(range(13)),
        }
        for subset, cols in expected_columns.items():
            self.assertEqual(fusion.columns(subset), cols, subset)

    def test_perturbing_hidden_sensor_never_changes_masked_inputs(self):
        # Prove the perturbations are real and change the unmasked encoding.
        enc = fusion.Encoder(self.schedule)
        raw_p = enc.encode(_perturb(self.trials, "P"), False)
        raw_v = enc.encode(_perturb(self.trials, "V"), True)
        raw_w = enc.encode(_perturb(self.trials, "W"), True)
        self.assertFalse(torch.equal(raw_p[0], self.plain[0]))
        self.assertFalse(torch.equal(raw_v[1], self.joint[1]))
        self.assertFalse(torch.equal(raw_w[1], self.joint[1]))

        checks = 0
        for subset in SUBSETS:
            hidden = [s for s in SENSORS if s not in subset]
            base = self.joint if "V" in subset else self.plain
            for sensor in hidden:
                perturbed = enc.encode(_perturb(self.trials, sensor), "V" in subset)
                masked_base = fusion.mask(*base, subset)
                masked_new = fusion.mask(*perturbed, subset)
                for name, a, b in zip(("ast", "rv", "glob"), masked_base, masked_new):
                    self.assertTrue(
                        torch.equal(a, b), f"{subset}: hidden {sensor} leaked into {name}"
                    )
                checks += 1
        self.assertEqual(checks, 9)  # 3+2+2+1+1+0 hidden sensors across six subsets


class NetworkContractTests(_Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch.manual_seed(0)
        cls.net = fusion.FusionNet().eval()

    def test_output_invariant_to_batch_splitting_and_row_order(self):
        rng = np.random.default_rng(11)
        with torch.no_grad():
            for subset in SUBSETS:
                block = self.joint if "V" in subset else self.plain
                tokens = fusion.mask(*block, subset)
                full = self.net(*tokens)
                for cuts in ([1, 2, 5, 10], [3, 6, 9], [2, 2, 2, 2, 2, 2, 2, 2, 2]):
                    parts = []
                    start = 0
                    for size in cuts:
                        if start >= len(full):
                            break
                        sl = slice(start, min(start + size, len(full)))
                        parts.append(self.net(*[x[sl] for x in tokens]))
                        start += size
                    if start < len(full):
                        parts.append(self.net(*[x[start:] for x in tokens]))
                    got = torch.cat(parts)
                    self.assertTrue(
                        torch.allclose(full, got, atol=1e-5, rtol=0),
                        f"{subset} batch splitting changed output",
                    )
                perm = torch.tensor(rng.permutation(len(full)))
                shuffled = self.net(*[x[perm] for x in tokens])
                self.assertTrue(
                    torch.allclose(shuffled, full[perm], atol=1e-5, rtol=0),
                    f"{subset} row order changed output",
                )
            # No batch-dependent layers exist in the model.
            for module in self.net.modules():
                self.assertNotIn(type(module).__name__, ("BatchNorm1d", "BatchNorm2d"))

    def test_planet_and_twin_indistinguishable_without_width(self):
        # Simulator-level identities: identical astrometry and centroid RV.
        for d in self.trials:
            self.assertLessEqual(float(np.max(np.abs(d["signal"][1] - d["signal"][2]))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs(d["rv_signal"][1] - d["rv_signal"][2]))), 1e-5)
            self.assertGreaterEqual(float(np.min(d["width"][2] - d["width"][1])), -1e-6)
            self.assertGreater(float(np.max(d["width"][2] - d["width"][1])), 0.0)
        with torch.no_grad():
            for subset in NO_W:
                block = self.joint if "V" in subset else self.plain
                tokens = fusion.mask(*block, subset)
                for name, x in zip(("ast", "rv", "glob"), tokens):
                    x = x.numpy()
                    for t in range(len(self.trials)):
                        self.assertLessEqual(
                            float(np.max(np.abs(x[3 * t + 1] - x[3 * t + 2]))),
                            1e-6,
                            f"{subset}: {name} differs between planet/twin",
                        )
                out = self.net(*tokens)
                for t in range(len(self.trials)):
                    diff = float(torch.max(torch.abs(out[3 * t + 1] - out[3 * t + 2])))
                    self.assertLessEqual(diff, 1e-3, f"{subset}: planet/twin score differs")
            # Width does separate the twin, in inputs and scores.
            for subset in WITH_W:
                tokens = fusion.mask(*self.joint, subset)
                out = self.net(*tokens)
                diffs = [
                    float(torch.max(torch.abs(out[3 * t + 1] - out[3 * t + 2])))
                    for t in range(len(self.trials))
                ]
                self.assertGreater(max(diffs), 1e-3, subset)

    def test_encoder_row_alignment_and_clean_period_recovery(self):
        # Row order in encode: triplet-major, rows none/planet/twin.
        glob = self.joint[2].numpy()
        for t in range(len(self.trials)):
            self.assertAlmostEqual(float(glob[3 * t, 11]), float(glob[3 * t + 1, 11]), places=5)
            self.assertGreater(float(glob[3 * t + 2, 11]), float(glob[3 * t + 1, 11]) + 0.5)
            self.assertGreater(float(glob[3 * t + 2, 12]), float(glob[3 * t + 1, 12]))
            d = self.trials[t]
            for s in range(3):
                rv_rows = self.joint[1][3 * t + s].numpy()
                np.testing.assert_allclose(rv_rows[:, 0], d["rv_t"] / 2009.0, rtol=0, atol=1e-5)

        # Injected circular orbit in clean (noiseless) data, period from Encoder(velocity=True).
        rng = np.random.default_rng(1)
        t_spec = fusion_sim._seasonal_times(rng, self.schedule[0])
        period = 500.0
        a_rel = (1.0 * (period / 365.25) ** 2) ** (1.0 / 3.0)
        cos_i = 0.4
        orb = dict(
            period=period,
            eccentricity=0.0,
            phase=0.4,
            omega=0.7,
            node=0.3,
            cos_i=cos_i,
            sin_i=math.sqrt(1.0 - cos_i * cos_i),
            f_m=0.004,
            light_fraction=0.496,
            a_rel_au=a_rel,
            distance_pc=20.0,
        )
        signal, rv_signal, _ = fusion_sim._orbit_signals(
            self.schedule[0], self.schedule[1], t_spec, orb
        )
        n = self.schedule.shape[1]
        trial = dict(
            y=signal.copy(),
            mag=rng.normal(0.0, 2.0, n),
            mag_err=np.full(n, 2.0),
            rv_t=t_spec,
            rv=rv_signal.copy(),
            rv_err=np.full(24, 5.0),
            width=4500.0 + rng.normal(0.0, 100.0, (3, 24)),
            width_err=np.full(24, 100.0),
        )
        _, _, tglob = fusion.Encoder(self.schedule).encode([trial], True)
        logged = float(tglob[1, 2])
        recovered = float(
            fusion.PERIODS[np.argmin(np.abs(np.log(fusion.PERIODS / 500.0) - logged))]
        )
        self.assertLess(abs(recovered - period) / period, 0.01)

    def test_brightness_period_removal_reduces_activity_power(self):
        enc = self.encoder
        n = len(enc.t)
        orbits = enc.views[0].orbits

        def peak_gain(z):
            coef = np.einsum("pnk,nb->pkb", orbits, z, optimize=True)
            return fusion.gain((coef * coef).sum(1), n).max(0)

        results = {}
        for bg in ("activity", "quiet"):
            rng = np.random.default_rng(1)
            trials = [fusion_sim.simulate(self.schedule, rng, bg) for _ in range(25)]
            # Keep only the null row (repeated) so astrometric power is background only.
            y = np.concatenate([np.tile(d["y"][:1], (3, 1)) for d in trials]).T
            z = enc.clean(enc.views[0], y)
            mags = np.stack([d["mag"] for d in trials])
            errs = np.stack([d["mag_err"] for d in trials])
            cleaned, _, _, spin, _ = enc.rotation(z, mags, errs)
            idx = np.arange(0, 3 * len(trials), 3)
            before, after = peak_gain(z)[idx], peak_gain(cleaned)[idx]
            results[bg] = (
                before.mean(),
                after.mean(),
                spin[idx].mean(),
                float(np.mean(after < before)),
            )
        b_act, a_act, spin_act, frac = results["activity"]
        _, _, spin_quiet, _ = results["quiet"]
        self.assertLess(a_act, 0.9 * b_act)
        self.assertGreater(frac, 0.6)
        self.assertGreater(spin_act, 3.0 * spin_quiet)


class SplitThresholdAndExampleTests(_Fixture):
    def test_splits_are_disjoint_complete_and_deterministic(self):
        groups = injections.split_ids()
        again = injections.split_ids()
        self.assertEqual(groups, again)
        sets = {k: set(v) for k, v in groups.items()}
        self.assertTrue(sets["train"].isdisjoint(sets["cal"]))
        self.assertTrue(sets["train"].isdisjoint(sets["test"]))
        self.assertTrue(sets["cal"].isdisjoint(sets["test"]))
        self.assertEqual(sets["train"] | sets["cal"] | sets["test"], set(self.schedules))
        self.assertEqual({k: len(v) for k, v in groups.items()}, {"train": 27, "cal": 8, "test": 8})

    def test_thresholds_depend_only_on_calibration_rows(self):
        def row(split, source, triplet, system, detect, dark):
            return dict(
                split=split,
                source=source,
                background="quiet",
                triplet=triplet,
                system=system,
                subset="A",
                model="network",
                detect=detect,
                dark=dark,
            )

        rows = []
        rng = np.random.default_rng(4)
        cal_none, cal_twin = [], []
        for t in range(60):
            src = f"cal{t:02d}"
            for system in fusion_sim.SYSTEMS:
                detect = float(rng.normal(0.0, 1.0))
                dark = float(rng.normal(0.0, 1.0))
                if system == "none":
                    cal_none.append(detect)
                if system == "twin":
                    cal_twin.append(dark)
                rows.append(row("cal", src, t, system, detect, dark))
        test_rows = []
        for t in range(12):
            src = f"test{t:02d}"
            for system in fusion_sim.SYSTEMS:
                r = row(
                    "test", src, t, system, float(rng.normal(0.0, 1.0)), float(rng.normal(0.0, 1.0))
                )
                test_rows.append(r)
        out = fm.summarize(rows + test_rows)
        cell = out["cells"][0]
        self.assertAlmostEqual(cell["detect_cut"], tm.threshold(cal_none, 0.02))
        # Dark threshold is from calibration twins, not calibration nulls.
        self.assertAlmostEqual(cell["dark_cut"], tm.threshold(cal_twin, 0.05))
        changed = [dict(r) for r in test_rows]
        for r in changed:
            r["detect"] += 100.0
            r["dark"] += 100.0
        out2 = fm.summarize(rows + changed)
        self.assertEqual(out["cells"][0]["detect_cut"], out2["cells"][0]["detect_cut"])
        self.assertEqual(out["cells"][0]["dark_cut"], out2["cells"][0]["dark_cut"])

    def test_example_selection_uses_amplitude_not_scores(self):
        params = set(inspect.signature(fusion.example).parameters)
        self.assertEqual(params, {"block", "kind", "name", "schedule"})
        rng = np.random.default_rng(21)
        trials = [fusion_sim.simulate(self.schedule, rng, "quiet") for _ in range(11)]
        block = {
            "trials": trials,
            "kinds": ["quiet"] * len(trials),
            "scores": {"quiet": [100.0] * len(trials)},
        }
        for i, d in enumerate(trials):
            d["score"] = 1e6 - i
            d["detect"] = 1e6 - i
        order = np.argsort([d["meta"]["amplitude_mas"] for d in trials])
        expected = trials[order[int(0.9 * len(order))]]["meta"]
        first = fusion.example(block, "quiet", "Quiet star", self.schedule)
        self.assertEqual(first["background"], "quiet")
        for key in ("period", "planet_mass_mjup", "distance_pc", "light_fraction"):
            self.assertEqual(first["meta"][key], expected[key])
        block["scores"]["quiet"] = [-5.0] * len(trials)
        for d in trials:
            d["score"] = -d["score"]
        second = fusion.example(block, "quiet", "Quiet star", self.schedule)
        self.assertEqual(first, second)
        self.assertFalse({"detect", "dark", "score", "scores"} & set(first))

    def test_scores_maps_triplet_system_background_and_rounds(self):
        n = 4
        count = 6  # two triplets
        vals = torch.tensor([0.11111, 0.22222, 0.33333, 0.44444, 0.55555, 0.66666])
        ast = torch.zeros(count, n, fusion.AST)
        rv = torch.zeros(count, 24, fusion.RV)
        glob = torch.zeros(count, fusion.GLOBAL)
        glob[:, 0] = vals
        block = {
            "source": "s",
            "kinds": ["quiet", "activity"],
            "trials": [{"width_err": [100.0]}, {"width_err": [200.0]}],
            "plain": (ast, rv, glob),
            "joint": (ast, rv, glob),
        }

        class DummyNet:
            def __call__(self, ast, rv, glob):
                return torch.stack([glob[:, 0], glob[:, 0] * 0.5], 1)

        rows = fusion.scores([block], "test", net=DummyNet())
        subset_rows = [r for r in rows if r["subset"] == "A"]
        self.assertEqual(len(subset_rows), 6)
        for i, r in enumerate(subset_rows):
            self.assertEqual(r["triplet"], i // 3)
            self.assertEqual(r["background"], ["quiet", "activity"][i // 3])
            self.assertEqual(r["system"], fusion_sim.SYSTEMS[i % 3])
            self.assertAlmostEqual(r["detect"], float(np.round(float(vals[i]), 4)), places=7)
            self.assertAlmostEqual(r["dark"], float(np.round(0.5 * float(vals[i]), 4)), places=7)

    def test_gain_formula_matches_profiled_gaussian_likelihood(self):
        n = 60
        for power in (0.0, 0.25 * n, 0.75 * n, 0.99 * n):
            direct = -0.5 * n * math.log(1.0 - power / n)
            self.assertAlmostEqual(fusion.gain(power, n), direct, places=10)
        rss0, rss1 = 2.5, 1.0
        power = n * (1.0 - rss1 / rss0)
        self.assertAlmostEqual(fusion.gain(power, n), -0.5 * n * math.log(rss1 / rss0), places=10)

        # Encoder's normalized residuals have power <= n and use the same gain.
        rng = np.random.default_rng(2)
        y = rng.normal(0.0, 1.0, (len(self.schedule[0]), 5))
        view = self.encoder.views[0]
        z = fusion.Encoder.clean(view, y)
        np.testing.assert_allclose(np.sqrt((z * z).mean(0)), 1.0, rtol=0, atol=1e-8)
        coef = np.einsum("pnk,nb->pkb", view.orbits, z)
        p = (coef * coef).sum(1)
        self.assertTrue(np.all(p <= len(z) + 1e-6))
        np.testing.assert_allclose(
            fusion.gain(p, len(z)),
            -0.5 * len(z) * np.log(np.clip(1.0 - p / len(z), 1e-6, 1.0)),
            rtol=0,
            atol=1e-10,
        )


class SimulatorShortcutTests(_Fixture):
    def test_twin_broadening_spans_easy_and_hard_cases(self):
        """The first draft made twin width tens of sigma for nearly every star."""
        rng = np.random.default_rng(123)
        t, theta = self.schedule[0], self.schedule[1]
        ratios, face = [], []
        for _ in range(400):
            orb = fusion_sim._draw_orbit(rng)
            t_spec = fusion_sim._seasonal_times(rng, t)
            _, _, v_rel = fusion_sim._orbit_signals(t, theta, t_spec, orb)
            light = orb["light_fraction"]
            b_vel = math.sqrt(light * (1.0 - light)) * np.abs(v_rel)
            sigma0 = float(rng.uniform(*fusion_sim.SIGMA0_RANGE))
            width_err = fusion_sim._loguniform(rng, *fusion_sim.WIDTH_ERR_RANGE)
            broadening = np.sqrt(sigma0 * sigma0 + b_vel * b_vel) - sigma0
            ratio = float(np.median(broadening)) / width_err
            ratios.append(ratio)
            if abs(orb["cos_i"]) > 0.9:
                face.append(ratio)
        ratios = np.asarray(ratios)
        # Precision spans easy to hard cases, so width is not a guaranteed giveaway.
        self.assertGreater(float(np.mean(ratios > 5.0)), 0.2)
        self.assertGreater(float(np.mean(ratios < 1.0)), 0.05)
        self.assertLess(float(np.median(face)), float(np.median(ratios)))


class StatisticalOverclaimTests(_Fixture):
    def test_paired_bootstrap_resamples_whole_sources(self):
        """Whole-source resampling must expose scatter between stars."""

        def row(split, source, system, model, detect, dark):
            return dict(
                split=split,
                source=source,
                background="quiet",
                triplet=0,
                system=system,
                subset="AP",
                model=model,
                detect=detect,
                dark=dark,
            )

        rows = []
        for model in ("network", "classical"):
            for i in range(50):
                src = f"C{i:02d}"
                for system in fusion_sim.SYSTEMS:
                    rows.append(row("cal", src, system, model, 0.0, 0.0))
            # Test effect is entirely source-specific: S1 detected only by network.
            for src, net_detect, cls_detect in (("S1", 10.0, -10.0), ("S2", -10.0, -10.0)):
                rows.append(row("test", src, "none", model, -10.0, 0.0))
                rows.append(
                    row(
                        "test",
                        src,
                        "planet",
                        model,
                        net_detect if model == "network" else cls_detect,
                        1.0,
                    )
                )
                rows.append(row("test", src, "twin", model, -10.0, -1.0))
        result = fm.paired_bootstrap(
            rows, "network", "AP", "classical", "AP", metric="detect_tpr_planet", n=200, seed=0
        )
        self.assertEqual(result["difference"], 0.5)
        # Resampling the two whole sources would give a non-degenerate CI.
        self.assertGreater(result["ci"][1] - result["ci"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
