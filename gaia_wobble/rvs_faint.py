"""Search trusted candidates that are fainter than the main sample.

    python -m gaia_wobble.rvs_faint controls   # thresholds and recovery, from control stars
    python -m gaia_wobble.rvs_faint targets    # score each candidate once

The search is the one in rvs_search. Noise is added to the control spectra, because most
controls are brighter than these stars. docs/rvs_protocol.md gives the rules.
"""

import csv
import json
import sys

import numpy as np

from gaia_wobble import rvs_completeness as rc
from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_search as rs

SAMPLE = rf.ROOT / "survey/faint_candidates.json"
N_TWINS = 2  # hidden twins per control star


def dim(data, weights, sigma, rng):
    """Add noise until each spectrum has at least this error per pixel."""
    extra = np.sqrt(np.maximum(sigma**2 - 1 / weights, 0))
    noisy = data + extra[:, None] * rng.normal(size=data.shape)
    return rs.flatten(noisy), np.minimum(weights, sigma**-2)


def calibrate(star):
    """Threshold from single control stars, and the share of hidden twins flagged."""
    c = rs.setup()
    bank = rs.bank_for(c["spec"], star["bp_rp"])
    times = rs.target_times(star)
    times = times[times > rs.FIRST_SHARP_DAY]
    sigma = np.hypot(np.sqrt(len(star["transits"])) / star["snr_total"], rs.FLOOR)
    rng = np.random.default_rng([31, int(star["label"][1:])])
    q = rc.twin_mass_ratio(star["m1"], star["m2_dark"])
    null, twins = [], []
    for name in rs.nearest_controls(star, c["controls"]):
        for k in range(rs.N_PHASES):
            t, data, w = rs.pair(times, *c["controls"][name][:2], rng)
            fake = rs.shifted(star, rng)
            mass = star["m1"] * (1 + q) * (1 + 0.1 * rng.normal())
            seps = rf.separation(t, rf.draw_orbit(fake["orbit"], rng), mass)
            single = dim(rs.wobble(data, seps, rng), w, sigma, rng)
            null.append(rs.score(fake, t, *single, bank, rng))
            if k < N_TWINS:
                twins.append((fake, t, *dim(rc.split(data, w, seps, q), w, sigma, rng)))
    cut = max(float(np.quantile(null, 1 - rs.ALPHA, method="higher")), rs.MIN_CUT)
    found = [rs.decide(f, cut, t, d, w, bank)[1] > cut for f, t, d, w in twins]
    return dict(
        label=star["label"],
        source_id=star["source_id"],
        metallicity_used=star["metallicity_used"],
        gold=star["gold"],
        snr=star["snr_total"],
        cut=round(cut, 2),
        recovery=round(float(np.mean(found)), 3),
    )


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("controls", "targets"):
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    stars = json.loads(SAMPLE.read_text())
    stars = [s for s in stars if not s["metallicity_used"]]
    if mode == "targets":
        with (rf.ROOT / "survey/rvs_faint_controls.csv").open() as f:
            cuts = {r["label"]: float(r["cut"]) for r in csv.DictReader(f)}
        stars = [{**s, "cut": cuts[s["label"]]} for s in stars if s["label"] in cuts]
    out = rf.ROOT / f"survey/rvs_faint_{mode}.csv"
    done = set()
    if out.exists():
        with out.open() as f:
            done = {r["label"] for r in csv.DictReader(f)}
    with out.open("a", newline="") as f:
        writer = None
        for star in stars:
            if star["label"] in done:
                continue
            row = calibrate(star) if mode == "controls" else score_star(star)
            if writer is None:
                writer = csv.DictWriter(f, row)
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


def score_star(star):
    """Score the real spectra on the Gaia orbit, and a quarter of a period out."""
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    ids, data, weights = rs.load_star(rs.SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([rs.visit(i)[0] for i in ids])
    row = dict(label=star["label"], source_id=star["source_id"], transits=len(t), cut=star["cut"])
    for name, turn in (("", 0), ("decoy_", 0.25)):
        orbit = dict(star["orbit"])
        orbit["t_periastron"] += turn * orbit["period"]
        full, weakest = rs.decide({**star, "orbit": orbit}, star["cut"], t, data, weights, bank)
        row[name + "score"] = round(full, 2)
        row[name + "without_best"] = round(weakest, 2)
        row[name + "flagged"] = bool(weakest > star["cut"])
    return row


if __name__ == "__main__":
    main()
