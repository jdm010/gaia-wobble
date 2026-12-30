"""Find the orbital period of a twin binary from its Gaia RVS spectra alone.

    python -m gaia_wobble.rvs_period SAMPLE

SAMPLE names a list in survey/period_SAMPLE.json: [{"sample": ..., "label": ...}].
The astrometric orbit is never given to the fit. It is only compared with the
result. docs/rvs_protocol.md gives the rules.
"""

import csv
import json
import sys

import numpy as np

from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_search as rs

STEP = 2.0  # km/s between trial separations
SEPS = np.arange(0, 81, STEP)
MIDS = np.arange(-6, 7, 2.0)  # velocity of the pair about its mean
LIGHTS = (0.4, 0.5, 0.6)
PERIODS = (25.0, 2000.0)
N_TEMPLATES = 20


def make_template(star):
    """Median spectrum of the control stars nearest in colour."""
    with rs.CONTROLS.open() as f:
        rows = [r for r in csv.DictReader(f) if r["used"] == "yes"]
    rows.sort(key=lambda r: abs(float(r["bp_rp"]) - star["bp_rp"]))
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    means = []
    for r in rows:
        ids, data, w = rs.load_star(rs.SPECTRA / f"{r['source_id']}.zip", bank)
        if len(ids) >= rs.MIN_TRANSITS:
            means.append(w @ data / w.sum())
        if len(means) == N_TEMPLATES:
            break
    return np.median(means, axis=0)


def separation_curves(data, weights, template):
    """Chi-squared of each transit against the separation of two copies of the template."""
    logw = np.log(rs.WAVE)
    out = np.full((len(data), len(SEPS)), np.inf)
    total = weights * (data**2).sum(axis=1)
    for k, sep in enumerate(SEPS):
        for light in LIGHTS:
            for mid in MIDS:
                m = light * np.interp(logw - (mid + sep / 2) / rf.C, logw, template)
                m += (1 - light) * np.interp(logw - (mid - sep / 2) / rf.C, logw, template)
                fit = np.maximum(data @ m, 0) ** 2 / (m @ m)
                out[:, k] = np.minimum(out[:, k], total - weights * fit)
    return out


def shapes():
    """Orbit shapes at 48 phases: relative velocity divided by its amplitude."""
    mean = np.arange(48) * 2 * np.pi / 48
    out = [np.cos(mean)]
    for ecc in (0.2, 0.4, 0.6):
        for w in np.arange(12) * np.pi / 6:
            out.append(np.cos(w + rf.true_anomaly(mean, ecc)) + ecc * np.cos(w))
    return np.abs(np.array(out))


def scan(t, curves):
    """Best chi-squared at each trial period."""
    span = np.ptp(t)
    freqs = np.arange(1 / PERIODS[1], 1 / PERIODS[0], 1 / span / 8)
    shape = shapes()
    amps = np.geomspace(8, 90, 14)
    n = np.arange(len(t))
    best = np.empty(len(freqs))
    for j, f in enumerate(freqs):
        phase = (t * f)[None] + np.arange(24)[:, None] / 24
        s = shape[:, np.rint(phase * 48).astype(int) % 48]  # shape, start phase, transit
        low = np.inf
        for amp in amps:
            k = np.minimum(np.rint(s * amp / STEP).astype(int), len(SEPS) - 1)
            low = min(low, curves[n, k].sum(axis=-1).min())
        best[j] = low
    return freqs, best


def judge(star, t, curves):
    """Best period, and whether it agrees with the astrometric one."""
    freqs, best = scan(t, curves)
    k = int(np.argmin(best))
    steady = curves.sum(axis=0).min()  # the same separation, or line width, on every date
    away = np.abs(freqs - freqs[k]) > 1.5 / np.ptp(t)
    f_gaia = 1 / star["orbit"]["period"]
    near = np.abs(freqs - f_gaia) <= 1 / np.ptp(t)
    return dict(
        transits=len(t),
        gaia_period=round(star["orbit"]["period"], 2),
        period=round(1 / freqs[k], 2),
        gain=round(steady - best[k], 1),
        margin=round(best[away].min() - best[k], 1),
        chance=round(float(near.mean()), 3),
        match=bool(near[k]),
    )


def find_period(star):
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    ids, data, w = rs.load_star(rs.SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([rs.visit(i)[0] for i in ids])
    return judge(star, t, separation_curves(data, w, make_template(star)))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    name = sys.argv[1]
    rows = json.loads((rf.ROOT / f"survey/period_{name}.json").read_text())
    stars = {}
    for sample in {r["sample"] for r in rows}:
        for s in json.loads((rf.ROOT / f"survey/{sample}.json").read_text()):
            stars[sample, s["label"]] = s
    out = rf.ROOT / f"survey/rvs_period_{name}.csv"
    done = []
    if out.exists():
        with out.open() as f:
            done = [r["label"] for r in csv.DictReader(f)]
    with out.open("a", newline="") as f:
        writer = None
        for r in rows:
            if r["label"] in done:
                continue
            star = stars[r["sample"], r["label"]]
            row = dict(label=r["label"], source_id=star["source_id"], group=r["group"])
            row.update(find_period(star))
            if writer is None:
                writer = csv.DictWriter(f, row)
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
