"""Fresh synthetic evaluation after model selection, with a different seed."""

import json
from pathlib import Path

import numpy as np
import torch

from gaia_wobble.experiment import search, simulate
from gaia_wobble.model import predict
from gaia_wobble.transformer import build_model, score_sequences, sequence


def validate():
    torch.set_num_threads(3)
    checkpoint = torch.load("models/transformer.pt", map_location="cpu", weights_only=True)
    net = build_model(checkpoint["config"])
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    rng = np.random.default_rng(20261226)
    tokens, features = [], []
    for i in range(1000):
        amp = rng.uniform(0.08, 1.1) if i % 2 else 0.0
        period = np.exp(rng.uniform(np.log(120), np.log(1500)))
        data = simulate(
            rng, amp, period, rng.uniform(-1, 1), rng.uniform(0.1, 0.5), rng.uniform(0, 0.35)
        )
        best, x = search(data[:, 12:])
        refined, _ = search(data[:, 12:], np.linspace(0.97 * best, 1.03 * best, 121))
        tokens.append(sequence(data, refined))
        features.append(x)
    scores = score_sequences(
        net, checkpoint["mean"].numpy(), checkpoint["std"].numpy(), np.array(tokens)
    )
    labels = np.arange(len(tokens)) % 2

    def metrics(values):
        return dict(
            accuracy=np.mean(values == labels),
            recall=np.mean(values[labels == 1]),
            falsePositive=np.mean(values[labels == 0]),
        )

    measures = dict(
        peak=metrics(np.array(features)[:, 1] > checkpoint["metrics"]["threshold"]),
        transformer=metrics(scores >= 0.5),
        mlp=metrics(
            predict(json.loads(Path("models/weights.json").read_text()), np.array(features)) >= 0.5
        ),
    )
    print(measures)
    with open("models/validation.json", "w") as f:
        json.dump(measures, f, indent=2)


if __name__ == "__main__":
    validate()
