"""Prepare the real spectra shown on the results page.

    python -m gaia_wobble.rvs_page

Fits an orbit to the spectra of four twin binaries and writes web/rvs_data.js. Each
spectrum is turned into a line profile with a broadening function: the profile that turns
a single-star template into the observed spectrum. Two stars give two peaks.
"""

import json

import numpy as np
from scipy.optimize import minimize

from gaia_wobble import rvs_feasibility as rf
from gaia_wobble import rvs_period as rp
from gaia_wobble import rvs_search as rs

STARS = ("S725", "S489", "S229", "S1012")
VELOCITY = np.arange(-80, 81, 4.0)
N_PHASES = 16
PHASE_WIDTH = 0.045  # smoothing in orbital phase
RIDGE = 0.03


def curve(q, t):
    """Relative velocity for (period, e sin w, e cos w, phase, amplitude)."""
    period, h, k, start, size = q
    ecc = min(np.hypot(h, k), 0.9)
    w = np.arctan2(h, k)
    return size * (
        np.cos(w + rf.true_anomaly(start + 2 * np.pi * t / period, ecc)) + ecc * np.cos(w)
    )


def fit_orbit(t, curves, period):
    """Orbit that best explains the separation curves, near a known period."""
    n = np.arange(len(t))

    def cost(q):
        if np.hypot(q[1], q[2]) > 0.8 or not 5 < q[4] < 100:
            return 1e9
        x = np.minimum(np.abs(curve(q, t)) / rp.STEP, len(rp.SEPS) - 1.001)
        i = x.astype(int)
        return ((1 - x + i) * curves[n, i] + (x - i) * curves[n, i + 1]).sum()

    rng = np.random.default_rng(3)
    starts = [
        (
            period * (1 + 0.01 * rng.normal()),
            *(0.4 * rng.normal(size=2)),
            rng.uniform(0, 2 * np.pi),
            rng.uniform(15, 60),
        )
        for _ in range(3000)
    ]
    starts.sort(key=cost)
    fits = [
        minimize(cost, s, method="Nelder-Mead", options=dict(maxiter=3000, adaptive=True))
        for s in starts[:10]
    ]
    return min(fits, key=lambda r: r.fun).x


def broadening(data, weights, template):
    """Line profile on VELOCITY, by least squares with a penalty on roughness."""
    logw = np.log(rs.WAVE)
    m = np.array([np.interp(logw - v / rf.C, logw, template) for v in VELOCITY])
    gram = m @ m.T
    rough = np.diff(np.eye(len(VELOCITY)), 2, axis=0)
    size = RIDGE * np.trace(gram) / len(gram)
    inverse = np.linalg.inv(gram + size * rough.T @ rough + 0.02 * size * np.eye(len(gram)))
    mean = weights @ data / weights.sum()
    profile = inverse @ (m @ mean)
    error = np.sqrt(np.diag(inverse @ gram @ inverse) / weights.sum())
    return profile, error


def prepare(star, period):
    bank = rs.bank_for(rs.setup()["spec"], star["bp_rp"])
    ids, data, w = rs.load_star(rs.SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([rs.visit(i)[0] for i in ids])
    template = rp.make_template(star)
    q = fit_orbit(t, rp.separation_curves(data, w, template), period)
    phase = np.mod(t / q[0], 1)
    profiles, used, scale = [], [], None
    for k in range(N_PHASES):
        away = np.abs(np.mod(phase - k / N_PHASES + 0.5, 1) - 0.5)
        weight = w * np.exp(-0.5 * (away / PHASE_WIDTH) ** 2)
        profiles.append(broadening(data, weight, template)[0])
        used.append(int((away < 1.5 * PHASE_WIDTH).sum()))
    scale = np.max(profiles)
    grid = np.arange(96) / 96 * q[0]
    ecc = float(np.hypot(q[1], q[2]))
    return dict(
        label=star["label"],
        name=star["name"],
        source_id=star["source_id"],
        visits=len(t),
        dark=round(star["p_dark"], 3),
        mass=round(star["m2_dark"], 1),
        gaia_period=round(star["orbit"]["period"], 1),
        period=round(float(q[0]), 1),
        eccentricity=round(ecc, 3),
        argument=round(float(np.arctan2(q[1], q[2])), 4),
        start=round(float(np.mod(q[3], 2 * np.pi)), 4),
        amplitude=round(float(q[4]), 2),
        separation=np.round(curve(q, grid), 1).tolist(),
        visit_phase=np.round(np.sort(phase), 3).tolist(),
        used=used,
        profiles=np.round(np.array(profiles) / scale, 3).tolist(),
    )


def main():
    import csv

    with (rf.ROOT / "survey/rvs_period_candidates.csv").open() as f:
        period = {r["label"]: float(r["period"]) for r in csv.DictReader(f)}
    stars = json.loads((rf.ROOT / "survey/planet_candidates.json").read_text())
    stars = {s["label"]: s for s in stars}
    out = [prepare(stars[k], period[k]) for k in STARS]
    text = json.dumps(dict(velocity=VELOCITY.tolist(), stars=out), separators=(",", ":"))
    (rf.ROOT / "web/rvs_data.js").write_text(f"const rvsReport={text};\n")
    for s in out:
        print({k: v for k, v in s.items() if not isinstance(v, list)}, min(s["used"]))


if __name__ == "__main__":
    main()
