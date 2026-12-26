"""Compare circular and eccentric fits on identical scans, without fitting holdouts."""

import csv
import json
from pathlib import Path

import numpy as np

from gaia_wobble.eccentric import reconstruct_eccentric
from gaia_wobble.experiment import reconstruct, simulate
from gaia_wobble.hd81040 import CACHE, load
from gaia_wobble.physics import design
from gaia_wobble.uncertainty import DEMO_CONFIGS


def compare(data, held):
    result = reconstruct_eccentric(data, held)
    if not held:
        result.update(rms=None, nullRms=None)
    return result


def export():
    hd = Path("survey/hd.npy")
    if CACHE.exists() or not hd.exists():
        np.save(hd, load())
    data = np.load(hd, allow_pickle=False)
    cases = {"0": compare(data, int(sum(data[0] < 127)))}
    for idx, (seed, *args) in enumerate(DEMO_CONFIGS, 1):
        cases[str(idx)] = compare(simulate(np.random.default_rng(seed), *args), 12)
    with np.load("survey/visits.npz", allow_pickle=False) as visits:
        for sid, data in visits.items():
            cases[sid] = compare(data, int(sum(data[0] < 127)))
    # A high-eccentricity example makes model mismatch easy to see.
    data = simulate(np.random.default_rng(812), 0.92, 571, 0.62, 0.12, 0.65)
    cases["5"] = compare(data, 12)
    cases["stress"] = reconstruct(data, None, 571)
    Path("web/fits.js").write_text("const fits = " + json.dumps(cases, allow_nan=False) + ";\n")
    for key, result in cases.items():
        print(key, *(result.get(k) for k in ("period", "ecc", "deltaBic", "rms")))


def trial(row, rng):
    p, e = float(row["period"]), float(row["eccentricity"])
    coeff = [float(row[k + "_thiele_innes"]) for k in "bagf"]
    t = np.sort(rng.uniform(0, 2009, 96))
    th = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t / 365.25 + th)
    sigma = 0.15 * rng.uniform(0.8, 1.2, len(t))
    A = design(t, th, pf, p, e, rng.uniform(0, 2 * np.pi))
    y = A @ np.r_[rng.normal(size=4) * 8, 50.0, coeff] + rng.normal(size=len(t)) * sigma
    data = np.array([t, th, pf, y, sigma])
    circular = reconstruct(data, None, held=12)
    elliptical = compare(data, 12)
    return [
        row["source_id"],
        p,
        e,
        circular["period"],
        elliptical["period"],
        circular["rms"],
        elliptical["rms"],
        elliptical["deltaBic"],
    ]


def benchmark():
    rng = np.random.default_rng(62026)
    with open("survey/published.csv") as f:
        rows = list(csv.DictReader(f))
    with open("survey/comparison.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source_id",
                "period",
                "e",
                "circular_period",
                "eccentric_period",
                "circular_rmse",
                "eccentric_rmse",
                "delta_bic",
            ]
        )
        for i, row in enumerate(rows):
            writer.writerow(trial(row, rng))
            if i % 20 == 0:
                print(i + 1, flush=True)
                f.flush()


if __name__ == "__main__":
    import sys

    if "--benchmark" in sys.argv:
        benchmark()
    else:
        export()
