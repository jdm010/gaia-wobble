"""Paired orbit injections on confounded Gaia schedules. CPU only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gaia_wobble.injections import inject, schedules, split_ids
from gaia_wobble.transfer import Projection, TransferNet
from gaia_wobble.transfer_metrics import metrics, threshold

SEED = 9026
KINDS = ("quiet", "activity", "instrument", "binary")
KEYS = ("newnet", "oldnet", "peak", "adjusted")


def features(schedule, y):
    """Compare the same period search before and after nuisance removal."""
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
    empty = np.zeros_like(y)
    original, _, peak = Projection(schedule).encode(y, empty)
    robust, _, adjusted = Projection(schedule, extra).encode(y, empty)
    # Keep common time, geometry, noise and sequence length channels once.
    return torch.cat((original, robust[:, :, 4:12]), dim=-1), peak, adjusted


def sample(schedule, rng, pairs, calibration=False):
    from gaia_wobble.impostors import mimic

    values, labels, kinds = [], [], []
    for kind in KINDS:
        for _ in range(pairs):
            data, _, _ = inject(schedule, rng, False, "mixed")
            background = data[3] + mimic(schedule, rng, kind)
            values.append(background)
            labels.append(0)
            kinds.append(kind)
            if not calibration:
                _, _, orbit = inject(schedule, rng, True, "mixed")
                values.append(background + orbit)
                labels.append(1)
                kinds.append(kind)
    x, peak, adjusted = features(schedule, np.stack(values, axis=1))
    return x, torch.tensor(labels, dtype=torch.float32), kinds, peak, adjusted


def train(data, ids):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = TransferNet(21)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    batches = []
    for sid in ids:
        x, y, _, _, _ = sample(data[sid], rng, 32)
        idx = rng.permutation(len(y))
        batches.extend(zip(x[idx].split(64), y[idx].split(64)))
    for epoch in range(10):
        losses = []
        for i in rng.permutation(len(batches)):
            x, y = batches[i]
            loss = F.binary_cross_entropy_with_logits(net(x)[0], y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        print("epoch", epoch + 1, round(np.mean(losses), 4), flush=True)
    return net.eval()


@torch.no_grad()
def score(net, old, x):
    def run(model, tokens):
        return torch.cat([model(b)[0] for b in tokens.split(64)]).tolist()

    return run(net, x), run(old, x[:, :, :13])


def benchmark(data, groups, net, old):
    rows = []
    for split, seed in [("cal", SEED + 1), ("test", SEED + 2)]:
        rng = np.random.default_rng(seed)
        for sid in groups[split]:
            x, y, kinds, peak, adjusted = sample(data[sid], rng, 64, split == "cal")
            new, prior = score(net, old, x)
            for i, kind in enumerate(kinds):
                rows.append(
                    dict(
                        split=split,
                        source=sid,
                        kind=kind,
                        pair=(i if split == "cal" else i // 2),
                        label=int(y[i]),
                        newnet=new[i],
                        oldnet=prior[i],
                        peak=float(peak[i]),
                        adjusted=float(adjusted[i]),
                    )
                )
    return rows


def summarize(rows):
    cal = [r for r in rows if r["split"] == "cal"]
    cuts = {k: float(threshold([r[k] for r in cal])) for k in KEYS}
    report = {}
    for kind in ("all", *KINDS):
        test = [r for r in rows if r["split"] == "test" and (kind == "all" or r["kind"] == kind)]
        report[kind] = {
            k: metrics([r["label"] for r in test], [r[k] for r in test], cuts[k]) for k in KEYS
        }
        print(kind, [(k, m["tp"], m["fp"], round(m["auc"], 4)) for k, m in report[kind].items()])
    # A frozen decision rule reveals shift that re-calibration could conceal.
    with open("survey/transfer.csv") as f:
        frozen = threshold(
            [float(r["transformer"]) for r in csv.DictReader(f) if r["scenario"] == "cal"]
        )
    shift = {}
    with open("survey/challenge_sources.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "background", "model", "tp", "pos", "fp", "neg", "auc"])
        ids = sorted({r["source"] for r in rows if r["split"] == "test"})
        for kind in ("all", *KINDS):
            trials = [
                r for r in rows if r["split"] == "test" and (kind == "all" or r["kind"] == kind)
            ]
            shift[kind] = metrics(
                [r["label"] for r in trials], [r["oldnet"] for r in trials], frozen
            )
            for sid in ids:
                source = [r for r in trials if r["source"] == sid]
                for key in KEYS:
                    m = metrics([r["label"] for r in source], [r[key] for r in source], cuts[key])
                    writer.writerow(
                        [sid, kind, key, m["tp"], m["pos"], m["fp"], m["neg"], m["auc"]]
                    )
    return dict(thresholds=cuts, results=report, frozenThreshold=float(frozen), frozen=shift)


def twin_control(data, ids, net, old):
    from gaia_wobble.twins import twins

    examples = []
    for sid in ids:
        a, b, meta = twins(data[sid])
        x, _, _ = features(data[sid], np.stack([a[3], b[3]], axis=1))
        scores, _ = score(net, old, x)
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
        np.testing.assert_allclose(scores[0], scores[1], atol=1e-5)
        examples.append(dict(source=sid, maxError=float(abs(a[3] - b[3]).max()), logits=scores))
    return dict(
        checks=examples, meta=meta, days=a[0].tolist(), planet=a[3].tolist(), binary=b[3].tolist()
    )


def main(replay):
    torch.set_num_threads(3)
    data, groups = schedules(), split_ids()
    baseline = torch.load("models/transfer.pt", map_location="cpu", weights_only=True)
    if baseline["splits"] != groups:
        raise ValueError("Expected the saved source split")
    old = TransferNet().eval()
    old.load_state_dict(baseline["weights"])
    if replay:
        ckpt = torch.load("models/challenge.pt", map_location="cpu", weights_only=True)
        if ckpt["splits"] != groups or ckpt["seed"] != SEED:
            raise ValueError("Checkpoint mismatch")
        net = TransferNet(21).eval()
        net.load_state_dict(ckpt["weights"])
    else:
        net = train(data, groups["train"])
        torch.save(dict(weights=net.state_dict(), splits=groups, seed=SEED), "models/challenge.pt")
    rows = benchmark(data, groups, net, old)
    report = summarize(rows)
    report.update(splits=groups, seed=SEED, twins=twin_control(data, groups["test"], net, old))
    with open("survey/challenge.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    Path("web/mimic_data.js").write_text(
        "const mimicReport = " + json.dumps(report, allow_nan=False) + ";\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    main(parser.parse_args().replay)
