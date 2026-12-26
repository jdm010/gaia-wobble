"""Seeded synthetic astrometry benchmark and offline demo export."""

import json
from pathlib import Path

import numpy as np

from gaia_wobble.model import predict, train
from gaia_wobble.physics import design, fit

GRID = np.geomspace(110, 1600, 96)


def simulate(rng, amplitude, period, tilt, noise, e=0.0):
    t = np.sort(rng.uniform(0, 2009, 96))
    theta = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t / 365.25 + theta)
    sigma = noise * rng.uniform(0.8, 1.2, len(t))
    node = rng.uniform(-0.45, 0.45)
    c, s = np.cos(node), np.sin(node)
    coeff = np.r_[rng.normal(size=4) * 8, 50.0, amplitude * np.array([c, s, -tilt * s, tilt * c])]
    A = design(t, theta, pf, period, e, rng.uniform(0, 6.28))
    y = A @ coeff + rng.normal(size=len(t)) * sigma
    return np.array([t, theta, pf, y, sigma])


def search(data, grid=GRID):
    """Profile linear terms out of the circular-orbit likelihood."""
    t, th, pf, y, err = data
    base = design(t, th, pf)
    Q = np.linalg.qr(base / err[:, None])[0]
    z = y / err
    residual = z - Q @ (Q.T @ z)
    phase = 2 * np.pi * t[None, :] / grid[:, None]
    terms = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
    B = (terms[:, :, :, None] * base[None, :, None, :2]).reshape(len(grid), len(t), 4)
    B /= err[None, :, None]
    B -= Q @ (Q.T @ B)
    proj = np.linalg.qr(B)[0].transpose(0, 2, 1) @ residual
    gain = (proj**2).sum(axis=1)
    chi = residual @ residual
    peak = gain.max()
    return grid[gain.argmax()], np.array(
        [chi / (len(t) - 5), peak, peak / max(chi, 1e-20), np.median(gain)]
    )


def example(seed, amplitude, period, tilt, noise, model):
    data = simulate(np.random.default_rng(seed), amplitude, period, tilt, noise)
    return reconstruct(data, model, period if amplitude else None)


def reconstruct(data, model, truth=None, held=12):
    t, th, pf, y, err = data
    mask = np.arange(len(t)) >= held
    later = data[:, mask]
    p, x = search(later)
    p, _ = search(later, np.linspace(0.97 * p, 1.03 * p, 121))
    A = design(t, th, pf, p)
    b, _ = fit(A[mask], y[mask], err[mask])
    null, _ = fit(A[mask, :5], y[mask], err[mask])
    pred = A @ b
    baseline = A[:, :5] @ null

    def rmse(v):
        return np.sqrt(np.mean((v[~mask] - y[~mask]) ** 2)) if held else None

    return dict(
        period=p,
        truth=truth,
        score=None if model is None else float(predict(model, x[None, :])[0]),
        coeff=b[5:].tolist(),
        rms=rmse(pred),
        nullRms=rmse(baseline),
        scans=np.c_[t, th, y - A[:, :5] @ b[:5], A[:, 5:] @ b[5:], err].round(6).tolist(),
    )


def main():
    rng = np.random.default_rng(73)
    rows = []
    for i in range(3000):
        amp = rng.uniform(0.08, 1.1) if i % 2 else 0.0
        period = np.exp(rng.uniform(np.log(120), np.log(1500)))
        data = simulate(
            rng, amp, period, rng.uniform(-1, 1), rng.uniform(0.1, 0.5), rng.uniform(0, 0.35)
        )
        best, features = search(data[:, 12:])
        rows.append((features, i % 2, abs(best / period - 1)))
    X, y, delta = map(np.array, zip(*rows))
    model = train(X[:2400], y[:2400])
    scores = predict(model, X[2400:]).reshape(-1)
    labels = y[2400:]
    # Learn a one-feature threshold from the training set only.
    order = np.argsort(X[:2400, 1])
    cut = np.argmax(np.cumsum(1 - 2 * y[:2400][order]))
    threshold = X[:2400, 1][order[cut]]
    metrics = dict(
        peakBaseline=np.mean((X[2400:, 1] > threshold) == labels),
        accuracy=np.mean((scores >= 0.5) == labels),
        falsePositive=np.mean(scores[labels == 0] >= 0.5),
        recall=np.mean(scores[labels == 1] >= 0.5),
        periodWithin5=np.mean(delta[2400:][labels == 1] < 0.05),
    )
    cases = [
        example(*args, model)
        for args in [
            (14, 0.78, 672, 0.46, 0.17),
            (55, 0.39, 343, 0.69, 0.29),
            (31, 0.19, 1240, 0.33, 0.38),
            (89, 0, 0.1, 0, 0.21),
        ]
    ]
    Path("models/weights.json").write_text(json.dumps(model, allow_nan=False))
    Path("web/data.js").write_text(
        "const demo = " + json.dumps(dict(metrics=metrics, cases=cases), allow_nan=False) + ";\n"
    )
    print(metrics)
    for case in cases:
        print({k: v for k, v in case.items() if k not in ("scans", "coeff")})


if __name__ == "__main__":
    main()
