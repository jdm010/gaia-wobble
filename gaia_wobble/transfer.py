"""Source-disjoint injection recovery with a Keplerian denoising objective."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gaia_wobble.calibrate import load_frozen
from gaia_wobble.physics import design
from gaia_wobble.schedule_audit import search_period, sequence
from gaia_wobble.transformer import score_sequences

SEED = 8026
PERIODS = 1 / np.linspace(1 / 1500, 1 / 120, 192)


class Projection:
    """Cache the nuisance and circular subspaces for a single scan geometry."""

    def __init__(self, schedule, extra=None):
        t, angle, pf, _, err = schedule
        self.times = t
        self.sigma = np.hypot(err, 0.08)
        self.base = design(t, angle, pf)
        if extra is not None:
            self.base = np.column_stack((self.base, extra))
        self.q = np.linalg.qr(self.base / self.sigma[:, None])[0]
        phase = 2 * np.pi * t[None, :] / PERIODS[:, None]
        xy = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
        orbital = (xy[:, :, :, None] * self.base[None, :, None, :2]).reshape(
            len(PERIODS), len(t), 4
        )
        b = orbital / self.sigma[None, :, None]
        self.orbits = np.linalg.qr(b - self.q @ (self.q.T @ b))[0]
        self.xy = xy

    def residual(self, y):
        z = y / self.sigma[:, None]
        return z - self.q @ (self.q.T @ z)

    def encode(self, y, signal):
        # Columns are independent simulations. Only measured y enters the features.
        r = self.residual(y)
        limit = np.maximum(1e-8, 4.5 * 1.4826 * np.median(abs(r), axis=0))
        r = np.clip(r, -limit, limit)
        r -= self.q @ (self.q.T @ r)
        scale = np.maximum(np.sqrt(np.mean(r * r, axis=0)), 1e-8)
        z = r / scale
        coef = self.orbits.transpose(0, 2, 1) @ z
        power = (coef**2).sum(axis=1)
        idx = power.argmax(axis=0)
        batch = np.arange(len(idx))
        fitted = np.einsum("bnk,bk->bn", self.orbits[idx], coef[idx, :, batch])
        peak = power[idx, batch]
        # Score improvement relative to the residual variance, accounting for N.
        score = (len(r) - self.base.shape[1] - 4) * peak / np.maximum(len(r) - peak, 1e-8)
        common = np.column_stack([self.base[:, :2], self.times / 2009, np.log(self.sigma / 0.1)])
        features = np.concatenate(
            [
                np.broadcast_to(common, (len(idx), *common.shape)),
                self.xy[idx],
                np.stack([z.T, fitted, z.T * fitted, fitted**2], axis=-1),
                np.broadcast_to(
                    np.column_stack(
                        [
                            np.log1p(score) - 3,
                            peak / len(r),
                            np.log(len(r) / 80) * np.ones_like(score),
                        ]
                    )[:, None, :],
                    (len(idx), len(r), 3),
                ),
            ],
            axis=-1,
        )
        target = self.residual(signal).T / scale[:, None]
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(target, dtype=torch.float32),
            score,
        )


class TransferNet(nn.Module):
    def __init__(self, channels=13):
        super().__init__()
        self.embed = nn.Linear(channels, 24)
        self.block = nn.TransformerEncoderLayer(
            24, 3, 48, dropout=0.05, batch_first=True, norm_first=True
        )
        self.readout = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, 1))
        self.clean = nn.Linear(24, 1)

    def forward(self, x):
        h = self.block(self.embed(x))
        return self.readout(h.mean(1)).flatten(), self.clean(h).squeeze(-1)


def simulations(schedule, n, rng, scenario, null_only=False):
    from gaia_wobble.injections import inject

    labels = np.zeros(n, dtype=int) if null_only else np.arange(n) % 2
    examples = [inject(schedule, rng, bool(y), scenario) for y in labels]
    data, _, signal = zip(*examples)
    x, target, peak = Projection(schedule).encode(np.stack(data)[:, 3].T, np.stack(signal).T)
    return x, target, torch.tensor(labels, dtype=torch.float32), peak, data


def train(schedules, ids, auxiliary=0.4):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = TransferNet()
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    batches = []
    for sid in ids:
        x, target, y, _, _ = simulations(schedules[sid], 160, rng, "mixed")
        batches.extend(zip(x.split(40), target.split(40), y.split(40)))
    for epoch in range(10):
        losses = []
        for i in rng.permutation(len(batches)):
            x, target, y = batches[i]
            logits, recovered = net(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + auxiliary * F.smooth_l1_loss(
                recovered, target
            )
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            losses.append(loss.item())
        print("epoch", epoch + 1, round(np.mean(losses), 4), flush=True)
    return net.eval()


@torch.no_grad()
def evaluate(net, ablation, legacy, schedules, ids, scenario, seed, calibration=False):
    rng = np.random.default_rng(seed)
    rows = []
    for sid in ids:
        x, _, y, peak, data = simulations(schedules[sid], 200, rng, scenario, calibration)
        logits = torch.cat([net(b)[0] for b in x.split(40)]).numpy()
        plain = torch.cat([ablation(b)[0] for b in x.split(40)]).numpy()
        tokens = [sequence(d, search_period(d)[0]) for d in data]
        old = score_sequences(*legacy, tokens, batch=40)
        for i in range(len(y)):
            rows.append(
                dict(
                    source=sid,
                    scenario="cal" if calibration else scenario,
                    label=int(y[i]),
                    transformer=float(logits[i]),
                    plain=float(plain[i]),
                    peak=float(peak[i]),
                    legacy=float(old[i]),
                )
            )
    return rows


def summarize(splits, rows):
    from gaia_wobble.transfer_metrics import metrics, threshold

    keys = ("transformer", "peak", "legacy", "plain")
    cuts = {k: float(threshold([r[k] for r in rows if r["scenario"] == "cal"])) for k in keys}
    results = {}
    for scenario in ("mixed", "clean", "stress"):
        test = [r for r in rows if r["scenario"] == scenario]
        results[scenario] = {
            k: metrics([r["label"] for r in test], [r[k] for r in test], cuts[k]) for k in keys
        }
    with open("survey/transfer_by_source.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "scenario", "detector", "tp", "pos", "fp", "neg", "auc"])
        for sid in splits["test"]:
            for scenario in results:
                group = [r for r in rows if r["scenario"] == scenario and r["source"] == sid]
                for k in keys:
                    m = metrics([r["label"] for r in group], [r[k] for r in group], cuts[k])
                    writer.writerow(
                        [sid, scenario, k, m["tp"], m["pos"], m["fp"], m["neg"], m["auc"]]
                    )
    report = dict(splits=splits, results=results, thresholds=cuts, seed=SEED)
    Path("web/transfer_data.js").write_text(
        "const transferReport = " + json.dumps(report, allow_nan=False) + ";\n"
    )
    for scenario, scores in results.items():
        for key, m in scores.items():
            print(scenario, key, m["fp"], m["tp"], round(m["auc"], 4))


def main(replay=False):
    from gaia_wobble.injections import schedules, split_ids

    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    groups = split_ids()
    data = schedules()
    assert sum(map(len, groups.values())) == len(data) == len(set().union(*groups.values()))
    if replay:
        checkpoint = torch.load("models/transfer.pt", map_location="cpu", weights_only=True)
        if checkpoint["splits"] != groups or checkpoint["seed"] != SEED:
            raise ValueError("Schedule split differs from frozen benchmark")
        net, ablation = TransferNet().eval(), TransferNet().eval()
        net.load_state_dict(checkpoint["weights"])
        ablation.load_state_dict(checkpoint["plain"])
    else:
        net = train(data, groups["train"])
        ablation = train(data, groups["train"], auxiliary=0.0)
        torch.save(
            dict(weights=net.state_dict(), plain=ablation.state_dict(), splits=groups, seed=SEED),
            "models/transfer.pt",
        )
    legacy = load_frozen()
    rows = evaluate(net, ablation, legacy, data, groups["cal"], "mixed", SEED + 1, True)
    for i, scenario in enumerate(("mixed", "clean", "stress")):
        print("testing", scenario, flush=True)
        rows.extend(evaluate(net, ablation, legacy, data, groups["test"], scenario, SEED + 2 + i))
    with open("survey/transfer.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(groups, rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Reproduce the benchmark from transfer.pt without training",
    )
    main(parser.parse_args().replay)
