"""One network, any set of sensors: which evidence separates a planet from a mimic?

Simulated stars on real Gaia schedules are seen through astrometry (A),
brightness (P), radial velocity (V) and spectral line width (W). A single
transformer is trained with random sensor dropout, then scored on every valid
sensor subset. A logistic regression on the same summary statistics is the
classical comparator. CPU only.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gaia_wobble.fusion_metrics import LogisticBaseline, paired_bootstrap, summarize
from gaia_wobble.fusion_sim import BACKGROUNDS, SYSTEMS, simulate
from gaia_wobble.injections import schedules, split_ids
from gaia_wobble.transfer import PERIODS, Projection
from gaia_wobble.transfer_metrics import _auc

SEED = 10026
SEEDS = (SEED, SEED + 10, SEED + 20)
SUBSETS = ("A", "AP", "AV", "APV", "AVW", "APVW")
ROTATION = 1 / np.linspace(1 / 100, 1 / 5, 1200)
AST, RV, GLOBAL = 18, 11, 13


def gain(power, n):
    """Log-likelihood gain after profiling a common noise scale."""
    return -0.5 * n * np.log(np.clip(1 - power / n, 1e-6, 1))


class Encoder:
    """Physics features for many trials that share one Gaia schedule."""

    def __init__(self, schedule):
        t, a = schedule[:2]
        u = (t - t.mean()) / 365.25
        extra = np.column_stack(
            [
                u * u * np.sin(a),
                u * u * np.cos(a),
                np.sin(2 * a),
                np.cos(2 * a),
                np.sin(3 * a),
                np.cos(3 * a),
            ]
        )
        self.t = t
        self.views = [Projection(schedule), Projection(schedule, extra)]
        phase = 2 * np.pi * t[None] / ROTATION[:, None]
        waves = np.stack([np.cos(phase), np.sin(phase)], -1)
        self.waves = waves
        self.spin = np.linalg.qr(waves - waves.mean(1, keepdims=True))[0]

    @staticmethod
    def clean(view, y):
        r = view.residual(y)
        limit = np.maximum(1e-8, 4.5 * 1.4826 * np.median(abs(r), axis=0))
        r = np.clip(r, -limit, limit)
        r -= view.q @ (view.q.T @ r)
        return r / np.maximum(np.sqrt(np.mean(r * r, axis=0)), 1e-8)

    def rotation(self, z, mags, errs):
        """Find each star's photometric period, then remove it from astrometry."""
        n = len(self.t)
        m = mags - mags.mean(1, keepdims=True)
        spread = np.sqrt((m * m).mean(1))
        power = np.einsum("pnk,bn->pbk", self.spin, m / np.maximum(spread, 1e-9)[:, None])
        power = (power**2).sum(-1)
        best = power.argmax(0)
        light = gain(power[best, np.arange(len(best))], n)
        view, out, spin_gain = self.views[0], z.copy(), np.zeros(z.shape[1])
        for i in range(z.shape[1]):
            k = best[i // 3]
            basis = (self.waves[k][:, :, None] * view.base[:, None, :2]).reshape(n, 4) / view.sigma[
                :, None
            ]
            q = np.linalg.qr(basis - view.q @ (view.q.T @ basis))[0]
            c = q.T @ z[:, i]
            spin_gain[i] = gain(c @ c, n)
            out[:, i] -= q @ c
        out /= np.maximum(np.sqrt((out * out).mean(0)), 1e-8)
        level = np.log(spread / np.median(errs, axis=1))
        return (
            out,
            np.repeat(light, 3),
            np.repeat(level, 3),
            spin_gain,
            m / np.maximum(spread, 1e-9)[:, None],
        )

    def encode(self, trials, velocity):
        """Trials are triplets. Returned rows run none, planet, twin per triplet."""
        y = np.concatenate([d["y"] for d in trials]).T
        n, count = y.shape
        zs = [self.clean(v, y) for v in self.views]
        coefs = [
            np.einsum("pnk,nb->pkb", v.orbits, z, optimize=True) for v, z in zip(self.views, zs)
        ]
        gains = [gain((c * c).sum(1), n) for c in coefs]
        cleaned, light, level, spin, mag = self.rotation(
            zs[0], np.stack([d["mag"] for d in trials]), np.stack([d["mag_err"] for d in trials])
        )
        after = gain(
            (np.einsum("pnk,nb->pkb", self.views[0].orbits, cleaned, optimize=True) ** 2).sum(1), n
        )

        rv_gain = np.zeros((len(PERIODS), count))
        rv_state = []
        if velocity:
            for j, d in enumerate(trials):
                w = 1 / np.hypot(d["rv_err"], 5.0)
                one = w / np.linalg.norm(w)
                phase = 2 * np.pi * d["rv_t"][None] / PERIODS[:, None]
                xy = np.stack([np.cos(phase), np.sin(phase)], -1)
                basis = xy * w[None, :, None]
                basis = np.linalg.qr(
                    basis - one[None, :, None] * np.einsum("n,pnk->pk", one, basis)[:, None]
                )[0]
                r = d["rv"] * w
                r = r - np.outer(r @ one, one)
                rms = np.maximum(np.sqrt((r * r).mean(1)), 1e-8)
                r = r / rms[:, None]
                c = np.einsum("pnk,sn->psk", basis, r)
                rv_gain[:, 3 * j : 3 * j + 3] = gain((c * c).sum(-1), r.shape[1])
                rv_state.append((xy, basis, r, c, np.log(rms)))

        pick = np.arange(count)
        best = [(g + rv_gain).argmax(0) for g in gains]
        after_best = (after + rv_gain).max(0)
        view = self.views[0]
        common = np.column_stack([view.base[:, :2], self.t / 2009, np.log(view.sigma / 0.1)])
        blocks = [np.broadcast_to(common, (count, n, 4))]
        for v, z, c, b in zip(self.views, zs, coefs, best):
            f = np.einsum("bnk,bk->bn", v.orbits[b], c[b, :, pick])
            blocks += [v.xy[b], np.stack([z.T, f, z.T * f, f * f], -1)]
        blocks.append(np.stack([np.repeat(mag, 3, axis=0), cleaned.T], -1))
        ast = np.concatenate(blocks, -1)

        rows, summary = [], []
        for i in range(count):
            d, s = trials[i // 3], i % 3
            k = best[1][i]
            if velocity:
                xy, basis, r, c, level_rv = rv_state[i // 3]
                f = basis[k] @ c[k, s]
                width = (d["width"][s] - np.median(d["width"][s])) / d["width_err"]
                size = np.log(max(np.sqrt((width * width).mean()), 1e-8))
                unit = np.clip(width / max(np.sqrt((width * width).mean()), 1e-8), -5, 5)
                # Blended lines broaden with the square of the orbital velocity.
                x = np.column_stack([np.ones(len(f)), f, f * f])
                misfit = unit - x @ np.linalg.lstsq(x, unit, rcond=None)[0]
                total = ((unit - unit.mean()) ** 2).sum()
                shape = gain(len(f) * (1 - (misfit @ misfit) / max(total, 1e-8)), len(f))
                rows.append(
                    np.column_stack(
                        [
                            d["rv_t"] / 2009,
                            xy[k],
                            r[s],
                            f,
                            r[s] * f,
                            f * f,
                            np.log(d["rv_err"] / 10),
                            unit,
                            unit * f * f,
                            unit * r[s],
                        ]
                    )
                )
                speed = level_rv[s]
            else:
                rows.append(np.zeros((24, RV)))
                speed = size = shape = 0.0
            summary.append(
                [
                    gains[0][best[0][i], i] / 10,
                    gains[1][best[1][i], i] / 10,
                    np.log(PERIODS[k] / 500),
                    np.log(n / 80),
                    light[i] / 20,
                    level[i],
                    spin[i] / 10,
                    (after_best[i] - rv_gain[:, i].max()) / 10,
                    rv_gain[k, i] / 10,
                    rv_gain[:, i].max() / 10,
                    speed,
                    size,
                    shape / 10,
                ]
            )
        return tuple(
            torch.tensor(np.asarray(v), dtype=torch.float32)
            for v in (ast, np.stack(rows), np.array(summary))
        )


def mask(ast, rv, glob, subset):
    """Hide every channel derived from sensors that are not in the subset."""
    ast, rv, glob = ast.clone(), rv.clone(), glob.clone()
    if "P" not in subset:
        ast[..., 16:] = 0
        glob[:, 4:8] = 0
    if "W" not in subset:
        rv[..., 8:] = 0
        glob[:, 11:13] = 0
    if "V" not in subset:
        rv[:] = 0
        glob[:, 8:13] = 0
    flags = torch.tensor([[float(s in subset) for s in "PVW"]]).expand(len(glob), 3)
    return ast, rv, torch.cat([glob, flags], 1)


class FusionNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.ast = nn.Linear(AST, width)
        self.rv = nn.Linear(RV, width)
        self.glob = nn.Sequential(nn.Linear(GLOBAL + 3, width), nn.GELU(), nn.Linear(width, width))
        self.kind = nn.Parameter(torch.zeros(3, width))
        layer = nn.TransformerEncoderLayer(
            width, 4, 64, dropout=0.05, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * width), nn.Linear(3 * width, 32), nn.GELU(), nn.Linear(32, 2)
        )

    def forward(self, ast, rv, glob):
        n = ast.shape[1]
        tokens = [self.glob(glob)[:, None] + self.kind[0], self.ast(ast) + self.kind[1]]
        if glob[0, GLOBAL + 1] > 0:  # Velocity present. Batches share one subset.
            tokens.append(self.rv(rv) + self.kind[2])
        h = self.blocks(torch.cat(tokens, 1))
        spectra = h[:, n + 1 :].mean(1) if len(tokens) == 3 else torch.zeros_like(h[:, 0])
        return self.head(torch.cat([h[:, 0], h[:, 1 : n + 1].mean(1), spectra], 1))


def dataset(data, ids, triplets, seed):
    """Encode every trial twice, with and without velocity in the period search."""
    rng = np.random.default_rng(seed)
    result = []
    for sid in ids:
        encoder = Encoder(data[sid])
        trials, kinds = [], []
        for kind in BACKGROUNDS:
            for _ in range(triplets):
                trials.append(simulate(data[sid], rng, kind))
                kinds.append(kind)
        result.append(
            dict(
                source=sid,
                kinds=kinds,
                trials=trials,
                plain=encoder.encode(trials, False),
                joint=encoder.encode(trials, True),
            )
        )
    return result


def view(block, subset):
    return mask(*block["joint" if "V" in subset else "plain"], subset)


def train(blocks, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = FusionNet()
    batches = []
    for b, block in enumerate(blocks):
        # Keep triplets together so the only difference inside one is the companion.
        order = rng.permutation(len(block["trials"]))
        batches += [(b, order[i : i + 16]) for i in range(0, len(order), 16)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=epochs * len(batches))
    for epoch in range(epochs):
        net.train()
        losses = []
        for i in rng.permutation(len(batches)):
            b, picks = batches[i]
            subset = SUBSETS[rng.integers(len(SUBSETS))]
            rows = torch.tensor((picks[:, None] * 3 + np.arange(3)).ravel())
            chosen = blocks[b]["joint" if "V" in subset else "plain"]
            out = net(*mask(*(x[rows] for x in chosen), subset))
            system = rows % 3
            loss = F.binary_cross_entropy_with_logits(out[:, 0], (system > 0).float())
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                out[system > 0, 1], (system[system > 0] == 1).float()
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            losses.append(loss.item())
        print("seed", seed, "epoch", epoch + 1, round(float(np.mean(losses)), 4), flush=True)
    return net.eval()


def columns(subset):
    keep = [0, 1, 2, 3]
    if "P" in subset:
        keep += [4, 5, 6, 7]
    if "V" in subset:
        keep += [8, 9, 10]
    if "W" in subset:
        keep += [11, 12]
    return keep


def baselines(blocks):
    models = {}
    for subset in SUBSETS:
        x = np.concatenate([view(b, subset)[2].numpy() for b in blocks])[:, columns(subset)].astype(
            float
        )
        system = np.arange(len(x)) % 3
        detect, dark = LogisticBaseline(), LogisticBaseline()
        detect.fit(x, (system > 0).astype(int))
        dark.fit(x[system > 0], (system[system > 0] == 1).astype(int))
        models[subset] = detect, dark
    return models


@torch.no_grad()
def scores(blocks, split, net=None, classical=None):
    rows = []
    for block in blocks:
        for subset in SUBSETS:
            tokens = view(block, subset)
            found = {}
            if net is not None:
                found["network"] = torch.cat(
                    [net(*b) for b in zip(*(x.split(192) for x in tokens))]
                ).numpy()
            if classical is not None:
                x = tokens[2].numpy()[:, columns(subset)].astype(float)
                p = np.clip(
                    np.column_stack([m.score(x) for m in classical[subset]]), 1e-12, 1 - 1e-12
                )
                found["classical"] = np.log(p / (1 - p))  # Logits keep saturated scores distinct.
            for model, value in found.items():
                # Four decimals absorbs rounding noise between physically identical twins.
                for i, (a, b) in enumerate(np.round(value.astype(float), 4)):
                    rows.append(
                        dict(
                            split=split,
                            source=block["source"],
                            background=block["kinds"][i // 3],
                            triplet=i // 3,
                            system=SYSTEMS[i % 3],
                            subset=subset,
                            model=model,
                            detect=float(a),
                            dark=float(b),
                            width_err=round(float(block["trials"][i // 3]["width_err"][0]), 1),
                        )
                    )
    return rows


def evaluate(rows):
    """Reshape the audited metric cells for the dashboard."""
    results, cuts = {}, {}
    for cell in summarize(rows)["cells"]:
        model, subset = cell["model"], cell["subset"]
        cuts.setdefault(model, {})[subset] = dict(detect=cell["detect_cut"], dark=cell["dark_cut"])
        table = {}
        for kind, m in cell["test"].items():
            table[kind] = dict(detect=m["detection"], typing_auc=m["typing"]["all"]["auc"])
            for system, e in m["end_to_end"].items():
                table[kind][system + "_called"] = dict(
                    count=e["called_planet"], total=e["total"], rate=e["rate"], ci=e["ci"]
                )
        results.setdefault(model, {})[subset] = table
    return dict(results=results, thresholds=cuts)


def precision(rows):
    """Planet versus twin ranking as the line-width measurement gets worse."""
    out = []
    for low, high in ((50, 150), (150, 400), (400, 1200), (1200, 3000)):
        entry = dict(low=low, high=high)
        for model in ("network", "classical"):
            group = [
                r
                for r in rows
                if r["split"] == "test"
                and r["subset"] == "APVW"
                and r["model"] == model
                and r["system"] != "none"
                and low <= r["width_err"] < high
            ]
            entry["n"] = len(group) // 2
            entry[model] = _auc(
                np.array([int(r["system"] == "planet") for r in group]),
                np.array([r["dark"] for r in group]),
            )
        out.append(entry)
    return out


def example(block, kind, name, schedule):
    """Pick by input signal strength, never by model score."""
    from gaia_wobble.physics import design

    choices = [d for d, k in zip(block["trials"], block["kinds"]) if k == kind]
    order = np.argsort([d["meta"]["amplitude_mas"] for d in choices])
    d = choices[order[int(0.9 * len(order))]]
    base = design(*schedule[:3]) / schedule[4][:, None]
    residual = [
        y - design(*schedule[:3]) @ np.linalg.lstsq(base, y / schedule[4], rcond=None)[0]
        for y in d["y"]
    ]

    def r(v, k):
        return np.round(v, k).tolist()

    return dict(
        name=name,
        background=kind,
        days=r(schedule[0], 2),
        y=r(residual, 4),
        mag=r(d["mag"], 3),
        rv_days=r(d["rv_t"], 2),
        rv=r(d["rv"] - np.median(d["rv"][0]), 2),
        width=r(d["width"] / 1000, 4),
        meta={
            k: d["meta"][k] for k in ("period", "planet_mass_mjup", "distance_pc", "light_fraction")
        },
    )


def main(replay, epochs, triplets):
    torch.set_num_threads(4)
    data, groups = schedules(), split_ids()
    blocks = dataset(data, groups["train"], triplets, SEED)
    print("training features ready", flush=True)
    nets = {}
    if replay:
        saved = torch.load("models/fusion.pt", map_location="cpu", weights_only=True)
        if saved["splits"] != groups or list(saved["nets"]) != list(SEEDS):
            raise ValueError("Checkpoint mismatch")
    for seed in SEEDS:
        if replay:
            nets[seed] = FusionNet().eval()
            nets[seed].load_state_dict(saved["nets"][seed])
        else:
            nets[seed] = train(blocks, seed, epochs)
    if not replay:
        torch.save(
            dict(splits=groups, nets={s: n.state_dict() for s, n in nets.items()}),
            "models/fusion.pt",
        )
    classical = baselines(blocks)
    held = {
        "cal": dataset(data, groups["cal"], 64, SEED + 1),
        "test": dataset(data, groups["test"], 64, SEED + 2),
    }
    rows = [r for split, b in held.items() for r in scores(b, split, nets[SEED], classical)]
    report = evaluate(rows)
    report["precision"] = precision(rows)
    # Repeat training to separate a sensor effect from a lucky initialisation.
    report["seeds"] = {}
    for seed in SEEDS:
        again = (
            rows
            if seed == SEED
            else [r for split, b in held.items() for r in scores(b, split, nets[seed])]
        )
        table = evaluate([r for r in again if r["model"] == "network"])["results"]["network"]
        report["seeds"][str(seed)] = {
            k: {
                "planet_tpr": v["all"]["detect"]["planet"]["tpr"],
                "fpr": v["all"]["detect"]["fpr"],
                "typing_auc": v["all"]["typing_auc"],
                "planet_called": v["all"]["planet_called"]["rate"],
            }
            for k, v in table.items()
        }
    report["differences"] = {
        name: paired_bootstrap(rows, *pair, metric="detect_tpr_planet")
        for name, pair in {
            "velocity adds to position": ("network", "AV", "network", "A"),
            "brightness adds to position": ("network", "AP", "network", "A"),
            "network minus classical, all sensors": ("network", "APVW", "classical", "APVW"),
        }.items()
    }
    first = held["test"][0]
    report["examples"] = [
        example(first, k, n, data[first["source"]])
        for k, n in [
            ("quiet", "Quiet star"),
            ("activity", "Spotted star"),
            ("instrument", "Instrument errors"),
        ]
    ]
    report.update(splits=groups, seed=SEED)
    with open("survey/fusion.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path("web/fusion_data.js").write_text(
        "const fusionReport = " + json.dumps(report, allow_nan=False) + ";\n"
    )
    for model, table in report["results"].items():
        for subset, result in table.items():
            for kind, m in result.items():
                d = m["detect"]
                print(
                    model,
                    subset,
                    kind,
                    "found",
                    d["tp"],
                    d["pos"],
                    "false",
                    d["fp"],
                    d["neg"],
                    "auc",
                    d["auc"],
                    "type",
                    m["typing_auc"],
                    "planet/twin called",
                    m["planet_called"]["count"],
                    m["twin_called"]["count"],
                )
    print(json.dumps(report["precision"]))
    print(json.dumps(report["seeds"], indent=1))
    print(json.dumps(report["differences"], default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="score the saved networks without training"
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument(
        "--triplets", type=int, default=40, help="training triplets per source and background"
    )
    args = parser.parse_args()
    main(args.replay, args.epochs, args.triplets)
