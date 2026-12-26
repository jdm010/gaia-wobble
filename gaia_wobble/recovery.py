"""Stress-test the circular search on published DR4 shapes under simulated scans."""

import csv
from pathlib import Path

import numpy as np

from gaia_wobble.experiment import search
from gaia_wobble.physics import design


def inject(row, rng, noise=0.15):
    period, ecc = map(float, (row["period"], row["eccentricity"]))
    # Catalogue A,F point north and B,G east. Our design stores east first.
    coeff = [float(row[k + "_thiele_innes"]) for k in "bagf"]
    t = np.sort(rng.uniform(0, 2009, 96))
    angle = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t / 365.25 + angle)
    sigma = noise * rng.uniform(0.8, 1.2, len(t))
    a = design(t, angle, pf, period, ecc, rng.uniform(0, 2 * np.pi))
    y = a @ np.r_[rng.normal(size=4) * 8, 50.0, coeff] + rng.normal(size=len(t)) * sigma
    best, _ = search(np.array([t, angle, pf, y, sigma])[:, 12:])
    return abs(best / period - 1) < 0.05


def run():
    rng = np.random.default_rng(41)
    records = []
    with Path("survey/published.csv").open() as file:
        for row in csv.DictReader(file):
            hits = sum(inject(row, rng) for _ in range(10))
            records.append([row["source_id"], hits])
    with Path("survey/recovery.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(["source_id", "within_5_percent_of_10"])
        writer.writerows(records)
    print("Correct periods within 5%:", sum(h for _, h in records), "/", len(records) * 10)


if __name__ == "__main__":
    run()
