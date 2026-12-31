"""Hide twin binaries in the spectra of real candidates and count how many are found.

    python -m gaia_wobble.rvs_completeness trusted   # candidates that Gaia rates as dark
    python -m gaia_wobble.rvs_completeness check     # known binaries, hidden in control stars
    python -m gaia_wobble.rvs_completeness orbit     # trusted candidates, search on the Gaia orbit

docs/rvs_protocol.md gives the rules. An interrupted run can be started again.
"""

import csv
import json
import sys

import numpy as np

from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_period as rp
from gaia_wobble import rvs_search as rs

TRIALS = 4
TRUSTED = 0.9  # lowest Gaia dark probability
JUPITER = 9.546e-4  # solar masses
MIN_GAIN = 10


def twin_mass_ratio(m1, m2_dark):
    """Mass ratio of the near-equal pair that gives the same photocentre orbit.

    Light is taken as mass to the fourth power. The photocentre moves by
    q/(1+q) - q^4/(1+q^4) of the true separation, which is small near q = 1.
    """
    m2 = m2_dark * JUPITER
    size = m2 / (m1 + m2) * ((m1 + m2) / (2 * m1)) ** (1 / 3)
    q = np.linspace(1, 0.7, 3001)
    shift = q / (1 + q) - q**4 / (1 + q**4)
    return float(q[np.argmax(shift >= size)]) if shift.max() >= size else 0.7


def split(data, weights, seps, q):
    """Replace the mean spectrum in each transit by two shifted copies of itself.

    Using the star's own spectrum keeps its real line shapes. Model spectra have
    weaker line cores and give signals two to three times too small.
    """
    mean = weights @ data / weights.sum()
    light = q**4 / (1 + q**4)
    logw = np.log(rs.WAVE)
    v1, v2 = -seps * q / (1 + q), seps / (1 + q)
    pair = [
        (1 - light) * np.interp(logw - a / rf.C, logw, mean)
        + light * np.interp(logw - b / rf.C, logw, mean)
        for a, b in zip(v1, v2, strict=True)
    ]
    return data + np.array(pair) - mean


def hide(star, t, data, weights, rng):
    """Turn a star into a twin binary on an orbit drawn from the Gaia errors."""
    q = twin_mass_ratio(star["m1"], star["m2_dark"] or 10.0)
    mass = star["m1"] * (1 + q) * (1 + 0.1 * rng.normal())
    seps = rf.separation(t, rf.draw_orbit(star["orbit"], rng), mass)
    return split(data, weights, seps, q)


def recovered(star, t, data, weights, template):
    curves = rp.separation_curves(data, weights, template)
    found = rp.judge(star, t, curves)
    return found["match"] and min(found["gain"], found["margin"]) >= MIN_GAIN


def trial(star, mode):
    rng = np.random.default_rng([21, int(star["label"][1:])])
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    template = rp.make_template(star)
    hits = 0
    if mode == "trusted":
        ids, data, w = rs.load_star(rs.SPECTRA / f"{star['source_id']}.zip", bank)
        t = np.array([rs.visit(i)[0] for i in ids])
        for _ in range(TRIALS):
            hits += recovered(star, t, hide(star, t, data, w, rng), w, template)
    else:
        controls = rs.setup()["controls"]
        times = rs.target_times(star)
        times = times[times > rs.FIRST_SHARP_DAY]
        for name in rng.choice(rs.nearest_controls(star, controls), TRIALS, replace=False):
            t, data, w = rs.pair(times, *controls[name][:2], rng)
            hits += recovered(star, t, hide(star, t, data, w, rng), w, template)
    return hits


def orbit_trial(star, cut):
    """Hidden twins flagged by the orbit search, without and with its leave-one-out rule."""
    rng = np.random.default_rng([22, int(star["label"][1:])])
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    ids, data, w = rs.load_star(rs.SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([rs.visit(i)[0] for i in ids])
    scores = [rs.decide(star, cut, t, hide(star, t, data, w, rng), w, bank) for _ in range(TRIALS)]
    return [sum(s[k] > cut for s in scores) for k in (0, 1)]


def orbit_main():
    stars = json.loads((rf.ROOT / "survey/planet_candidates.json").read_text())
    with (rf.ROOT / "survey/rvs_planet_candidates_survey.csv").open() as f:
        cuts = {r["label"]: float(r["cut"]) for r in csv.DictReader(f)}
    out = rf.ROOT / "survey/rvs_completeness_orbit.csv"
    done = set()
    if out.exists():
        with out.open() as f:
            done = {r["label"] for r in csv.DictReader(f)}
    with out.open("a", newline="") as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(["label", "source_id", "trials", "above_cut", "found"])
        for s in stars:
            if (s["p_dark"] or 0) >= TRUSTED and s["label"] not in done:
                counts = orbit_trial(s, cuts[s["label"]])
                writer.writerow([s["label"], s["source_id"], TRIALS, *counts])
                f.flush()


def main():
    if sys.argv[1:] == ["orbit"]:
        return orbit_main()
    if len(sys.argv) != 2 or sys.argv[1] not in ("trusted", "check"):
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    sample = "planet_candidates" if mode == "trusted" else "survey_binaries"
    stars = json.loads((rf.ROOT / f"survey/{sample}.json").read_text())
    if mode == "trusted":
        stars = [s for s in stars if (s["p_dark"] or 0) >= TRUSTED]
    else:
        stars = [s for s in stars if s["binary"]]
    out = rf.ROOT / f"survey/rvs_completeness_{mode}.csv"
    done = set()
    if out.exists():
        with out.open() as f:
            done = {r["label"] for r in csv.DictReader(f)}
    with out.open("a", newline="") as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(["label", "source_id", "trials", "found"])
        for s in stars:
            if s["label"] not in done:
                writer.writerow([s["label"], s["source_id"], TRIALS, trial(s, mode)])
                f.flush()


if __name__ == "__main__":
    main()
