"""Simulate a twin-binary search in Gaia RVS epoch spectra for the 24 GEODES cool stars.

Each star keeps its real transit times, signal-to-noise and catalogue orbit. The
search compares one star against two stars that follow the orbit's predicted
velocity separation. No observed RVS spectrum is used.

    python -m gaia_wobble.rvs_feasibility
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ROOT / "survey/geodes_cool.json"
TEMPLATES = ROOT / "survey/rvs_templates.npz"
OUT = ROOT / "survey/rvs_feasibility.csv"
SUMMARY = ROOT / "survey/rvs_feasibility.json"

C = 299792.458
# Transit times count days on Gaia's on-board clock (OBMT). J2015.0 is 1717.6256
# six-hour revolutions, and orbits use J2017.5.
EPOCH = 1717.6256 / 4 + 2.5 * 365.25
SIGMA_LSF = C / 11500 / 2.3548
PIXEL = 0.25  # angstrom, spacing of the released epoch spectra
FIT_TEMPLATES = ("T03300_p00", "T03700_p00", "T03500_m05")
TRUE_TEMPLATES = ("T03200_p00", "T03500_p00", "T03500_p05")
BROADENING = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)  # extra Gaussian sigma, km/s
SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
SYSTEMIC = np.arange(-5, 5.1, 1.0)
VGRID = np.arange(-150, 151, 1.0)
N_ORBITS = 24
ALPHA = 0.02

# rv: per-transit velocity error; lsf: per-transit fractional change in line width;
# noise: factor on the catalogue noise; mismatch: truth template differs from the fit set.
# model: RMS of a fixed random error in the star's spectrum, as a fraction of the continuum.
SCENARIOS = {
    "clean": dict(rv=0.0, lsf=0.0, noise=1.0, mismatch=False, model=0.0),
    "realistic": dict(rv=1.0, lsf=0.05, noise=1.2, mismatch=True, model=0.03),
    "harsh": dict(rv=2.0, lsf=0.10, noise=1.5, mismatch=True, model=0.05),
}


def true_anomaly(mean, ecc):
    mean = np.mod(mean + np.pi, 2 * np.pi) - np.pi
    lo, hi = np.full_like(mean, -np.pi), np.full_like(mean, np.pi)
    for _ in range(45):
        mid = (lo + hi) / 2
        high = mid - ecc * np.sin(mid) > mean
        hi, lo = np.where(high, mid, hi), np.where(high, lo, mid)
    ea = (lo + hi) / 2
    return 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(ea / 2), np.sqrt(1 - ecc) * np.cos(ea / 2))


def separation(t, orbit, total_mass):
    """Velocity of one star relative to the other, km/s, at days after J2017.5."""
    period, ecc, t0, inc, arg = orbit
    k = 29.785 * (total_mass / (period / 365.25)) ** (1 / 3)
    k *= np.sin(np.radians(inc)) / np.sqrt(1 - ecc**2)
    w = np.radians(arg)
    nu = true_anomaly(2 * np.pi * (t - t0) / period, ecc)
    return k * (np.cos(w + nu) + ecc * np.cos(w))


def nominal(o):
    keys = ("period", "eccentricity", "t_periastron", "inclination", "arg_periastron")
    return tuple(o[k] for k in keys)


def draw_orbit(o, rng):
    """Draw an orbit from the catalogue errors, keeping the well-measured orbital phase."""
    period = max(o["period"] + o["period_error"] * rng.normal(), 0.5 * o["period"])
    ecc = -1.0
    for _ in range(100):
        ecc = o["eccentricity"] + o["eccentricity_error"] * rng.normal()
        if 0 <= ecc < 0.95:
            break
    ecc = min(max(ecc, 0.0), 0.95)  # a sharply measured value can lie outside the range
    shift = o["arg_periastron_error"] * rng.normal()
    from_arg = o["period"] * o["arg_periastron_error"] / 360
    rest = np.sqrt(max(o["t_periastron_error"] ** 2 - from_arg**2, 0))
    t0 = o["t_periastron"] + o["period"] * shift / 360 + rest * rng.normal()
    inc = o["inclination"] + o["inclination_error"] * rng.normal()
    return period, ecc, t0, inc, o["arg_periastron"] + shift


class Spectra:
    """Broadened templates sampled on the RVS pixels at arbitrary velocities."""

    def __init__(self, path=TEMPLATES):
        with np.load(path) as f:
            self.wave = f["wave"]
            self.raw = {k: f[k].astype(float) for k in f.files if k != "wave"}
        self.pixels = np.arange(8465, 8695, PIXEL)
        self.freq = np.fft.rfftfreq(len(self.wave))  # the grid step is 1 km/s
        self.fft = {k: np.fft.rfft(v - 1) for k, v in self.raw.items()}

    def profile(self, name, sigma):
        damp = np.exp(-2 * (np.pi * sigma * self.freq) ** 2)
        return np.fft.irfft(self.fft[name] * damp, len(self.wave))

    def smooth_noise(self, sigma, rng):
        """Random spectrum with unit RMS and the instrument's resolution."""
        damp = np.exp(-2 * (np.pi * sigma * self.freq) ** 2)
        x = np.fft.irfft(np.fft.rfft(rng.normal(size=len(self.wave))) * damp, len(self.wave))
        return x / x.std()

    def sample(self, profile, velocity):
        rest = self.pixels[None, :] * (1 - np.atleast_1d(velocity)[:, None] / C)
        out = np.interp(rest, self.wave, profile)
        return out - out.mean(axis=1, keepdims=True)

    def fit_bank(self):
        bank = []
        for name in FIT_TEMPLATES:
            for extra in BROADENING:
                m = self.sample(self.profile(name, np.hypot(SIGMA_LSF, extra)), VGRID)
                # Autocorrelation against separation; a common shift barely matters.
                auto = np.array([m[150 - v // 2] @ m[150 - v // 2 + v] for v in range(0, 151)])
                bank.append((m, auto))
        return bank


def lookup(table, v):
    """Linear interpolation along the last axis of ``table`` on the 1 km/s grid."""
    x = np.clip(v - VGRID[0], 0, len(VGRID) - 1.001)
    i = x.astype(int)
    f = x - i
    rows = np.arange(table.shape[0])
    return table[rows, i] * (1 - f) + table[rows, i + 1] * f


def statistic(data, weights, seps, bank):
    """Chi-squared gained by adding a second star that follows a predicted separation.

    ``seps`` has shape (trial orbits and scales, transits). Both models have free
    line depth, broadening, template and systemic velocity.
    """
    single, double = 0.0, 0.0
    size = np.abs(seps)
    k = np.minimum(size.astype(int), 149)
    frac = np.minimum(size - k, 1)
    for m, auto in bank:
        cc = (data @ m.T) * weights[:, None]
        a0 = auto[0] * weights.sum()
        cross = ((auto[k] * (1 - frac) + auto[k + 1] * frac) * weights).sum(axis=1)
        for gamma in SYSTEMIC:
            r = lookup(cc, np.full(len(data), gamma)).sum()
            if r > 0:
                single = max(single, r * r / a0)
            r1 = lookup(cc, gamma - seps / 2).sum(axis=1)
            r2 = lookup(cc, gamma + seps / 2).sum(axis=1)
            det = a0 * a0 - cross**2
            x1, x2 = a0 * r1 - cross * r2, a0 * r2 - cross * r1
            ok = (x1 > 0) & (x2 > 0) & (det > 1e-6 * a0 * a0)
            if ok.any():
                gain = (r1 * x1 + r2 * x2)[ok] / det[ok]
                double = max(double, gain.max())
    return max(double - single, 0.0)


def simulate(star, spec, scenario, flux_ratio, rng):
    """Epoch spectra for a single star (flux_ratio None) or a twin binary."""
    t = np.array([x[0] for x in star["transits"]]) - EPOCH
    ccds = np.array([x[1] for x in star["transits"]])
    keep = np.sort(rng.choice(len(t), min(star["n_used"], len(t)), replace=False))
    t, ccds = t[keep], ccds[keep]
    snr = star["snr_total"] * np.sqrt(ccds / ccds.sum()) / scenario["noise"]
    names = TRUE_TEMPLATES if scenario["mismatch"] else FIT_TEMPLATES
    name = names[rng.integers(len(names))]
    rotation = rng.uniform(0, 6)
    gamma = rng.uniform(-3, 3)
    offsets = gamma + scenario["rv"] * rng.normal(size=len(t))
    widths = SIGMA_LSF * (1 + scenario["lsf"] * rng.normal(size=len(t)))
    if flux_ratio is None:
        parts = [(1.0, offsets)]
    else:
        q = flux_ratio**0.3
        light = flux_ratio / (1 + flux_ratio)
        mass = star["m1"] * (1 + q) * (1 + 0.1 * rng.normal())
        dv = separation(t, draw_orbit(star["orbit"], rng), mass)
        parts = [(1 - light, offsets - dv * q / (1 + q)), (light, offsets + dv / (1 + q))]
    error = spec.smooth_noise(SIGMA_LSF, rng) * scenario["model"]
    data = np.zeros((len(t), len(spec.pixels)))
    for j, width in enumerate(widths):
        profile = spec.profile(name, np.hypot(width, rotation))
        profile = profile + error
        for weight, velocity in parts:
            data[j] += weight * spec.sample(profile, velocity[j])[0]
    data += rng.normal(size=data.shape) / snr[:, None]
    return t, data, snr**2


def trial_separations(star, t, rng):
    orbits = [nominal(star["orbit"])]
    orbits += [draw_orbit(star["orbit"], rng) for _ in range(N_ORBITS)]
    base = np.array([separation(t, o, 2 * star["m1"]) for o in orbits])
    return np.concatenate([s * base for s in SCALES])


def run_star(job):
    star, name, n_null, n_twin = job
    spec = Spectra()
    bank = spec.fit_bank()
    scenario = SCENARIOS[name]
    flux = star["keck_flux_ratio"] or 0.8
    seed = [20261227, int(star["label"][1:]), list(SCENARIOS).index(name)]
    scores = {}
    for kind, n in (("single", n_null), ("twin", n_twin)):
        values = []
        for k in range(n):
            rng = np.random.default_rng(seed + [kind == "twin", k])
            t, data, w = simulate(star, spec, scenario, flux if kind == "twin" else None, rng)
            values.append(statistic(data, w, trial_separations(star, t, rng), bank))
        scores[kind] = np.array(values)
    cut = float(np.quantile(scores["single"], 1 - ALPHA, method="higher"))
    return dict(
        scenario=name,
        label=star["label"],
        keck_binary=star["keck_sb2"],
        flux_ratio=flux,
        snr_transit=round(star["snr_total"] / star["n_used"] ** 0.5, 1),
        transits=star["n_used"],
        cut=round(cut, 2),
        median_twin=round(float(np.median(scores["twin"])), 2),
        power=round(float((scores["twin"] > cut).mean()), 4),
    )


def summarize(rows):
    out = {}
    rng = np.random.default_rng(7)
    for name in SCENARIOS:
        power = np.array([r["power"] for r in rows if r["scenario"] == name and r["keck_binary"]])
        if not len(power):
            continue
        found = (rng.random((100_000, len(power))) < power).sum(axis=1)
        out[name] = dict(
            binaries=len(power),
            expected_found=round(float(power.sum()), 2),
            range_90=[int(x) for x in np.quantile(found, [0.05, 0.95])],
            chance_of_10_or_more=round(float((found >= 10).mean()), 4),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--null", type=int, default=300)
    p.add_argument("--twin", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    stars = json.loads(TARGETS.read_text())
    jobs = [(s, name, a.null, a.twin) for name in SCENARIOS for s in stars]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool, OUT.open("w", newline="") as f:
        for row in pool.map(run_star, jobs):
            if not rows:
                w = csv.DictWriter(f, row)
                w.writeheader()
            w.writerow(row)
            f.flush()
            rows.append(row)
    result = dict(alpha=ALPHA, null=a.null, twin=a.twin, scenarios=summarize(rows))
    SUMMARY.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
