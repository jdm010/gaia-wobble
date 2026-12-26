"""Does the transformer gain come from its sequences, or only from nonlinearity?

Trains a small MLP on the same summary statistics as the logistic baseline and
applies the same calibration rule. Run after fusion.py. All sensors are visible.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gaia_wobble.fusion import SEED, SEEDS, dataset, view
from gaia_wobble.injections import schedules, split_ids
from gaia_wobble.transfer_metrics import metrics, threshold


def table(blocks):
    x = torch.cat([view(b, "APVW")[2][:, :13] for b in blocks])
    return x, torch.arange(len(x)) % 3


def main():
    torch.set_num_threads(4)
    data, groups = schedules(), split_ids()
    sets = {
        k: table(dataset(data, groups[k], n, SEED + i))
        for i, (k, n) in enumerate([("train", 40), ("cal", 64), ("test", 64)])
    }
    x, system = sets["train"]
    mean, std = x.mean(0), x.std(0)
    results = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(13, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        for _ in range(40):
            for i in torch.randperm(len(x)).split(128):
                loss = F.binary_cross_entropy_with_logits(
                    net((x[i] - mean) / std).flatten(), (system[i] > 0).float()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            out = {k: net((v - mean) / std).flatten().numpy() for k, (v, _) in sets.items()}
        cut = threshold(out["cal"][sets["cal"][1].numpy() == 0])
        s = sets["test"][1].numpy()
        keep = s < 2
        m = metrics(s[keep].tolist(), out["test"][keep].tolist(), cut)
        results[str(seed)] = {k: m[k] for k in ("tp", "pos", "fp", "neg", "auc")}
        print(seed, results[str(seed)])
    Path("survey/fusion_ablation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
