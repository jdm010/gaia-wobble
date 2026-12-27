"""Search real Gaia RVS epoch spectra for a second star on the astrometric orbit.

    python -m gaia_wobble.rvs_search controls SPECTRA_DIR   # develop and calibrate
    python -m gaia_wobble.rvs_search targets SPECTRA_DIR CONTROL_DIR

Each directory holds one DataLink zip of EPOCH_SPECTRUM_RVS files per source.
docs/rvs_protocol.md gives the rules for using the two commands.
"""

import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gaia_wobble import rvs_feasibility as rf

ROOT = rf.ROOT
CONTROLS = ROOT / "survey/rvs_controls.csv"
WAVE = np.arange(8465, 8695, rf.PIXEL)
N_CONTROLS = 40  # controls per target, nearest in signal-to-noise
N_PHASES = 3
ALPHA = 0.02
N_SHUFFLES = 9
MIN_TRANSITS = 8


def read_zip(path):
    """Return transit ids, fluxes and errors on the fixed pixel grid."""
    ids, flux, error = [], [], []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            head, *lines = z.read(name).decode().splitlines()
            cols = head.split(",")
            pick = [cols.index(c) for c in ("wavelength", "flux", "flux_error")]
            rows = [line.split(",") for line in lines]
            w, f, e = (
                np.array([float(r[i]) if r[i] not in ("", "null") else np.nan for r in rows])
                for i in pick
            )
            keep = np.searchsorted(w * 10, WAVE - rf.PIXEL / 2)
            if not np.allclose(w[keep] * 10, WAVE, atol=0.01):
                raise ValueError(f"{name}: unexpected wavelength grid")
            ids.append(rows[0][cols.index("transit_id")])
            flux.append(f[keep])
            error.append(e[keep])
    return ids, np.array(flux), np.array(error)


BASIS = np.linalg.qr(np.vander(np.linspace(-1, 1, len(WAVE)), 3))[0]


def flatten(x):
    """Remove a quadratic baseline from each row."""
    return x - (x @ BASIS) @ BASIS.T


def reduce(flux, error):
    """Return usable rows, baseline-free data and inverse variance per transit."""
    ok = np.isfinite(flux) & (error > 0)
    usable = ok.mean(axis=1) > 0.8
    flux, error, ok = flux[usable], error[usable], ok[usable]
    if not len(flux):
        return usable, flux, np.array([])
    level = np.array([np.median(f[k]) for f, k in zip(flux, ok, strict=True)])
    sigma = np.array([np.median(e[k]) for e, k in zip(error, ok, strict=True)])
    good = (level > 0.3) & (sigma < 1)
    flux, ok, sigma = flux[good], ok[good], sigma[good]
    usable[np.flatnonzero(usable)[~good]] = False
    typical = np.nanmedian(np.where(ok, flux, np.nan), axis=0)
    typical = np.where(np.isfinite(typical), typical, 1.0)
    bad = ~ok | (np.abs(np.where(ok, flux, 0) - typical) > 6 * sigma[:, None])
    return usable, flatten(np.where(bad, typical, flux)), sigma**-2


def build_bank(spec):
    bank = []
    for name in ("T03300_p00", "T03500_p00", "T03700_p00", "T03500_m05"):
        for extra in rf.BROADENING:
            m = flatten(spec.sample(spec.profile(name, np.hypot(rf.SIGMA_LSF, extra)), rf.VGRID))
            auto = np.array([m[150 - v // 2] @ m[150 - v // 2 + v] for v in range(151)])
            bank.append((m, auto))
    return bank


def systemic(data, weights, bank):
    """Velocity of the best single-star match to the mean spectrum."""
    mean = (weights @ data / weights.sum())[None]
    best = (-np.inf, 0.0)
    for start in (0.0, -200.0, 200.0):  # each start covers 150 km/s on both sides
        moved = centre(mean, start)[0]
        scores = np.max([m @ moved / np.sqrt(auto[0]) for m, auto in bank], axis=0)
        k = np.argmax(scores)
        best = max(best, (scores[k], start + rf.VGRID[k]))
    return best[1]


def centre(data, velocity):
    """Shift spectra so that the systemic velocity is zero."""
    source = WAVE * (1 + velocity / rf.C)
    return flatten(np.array([np.interp(source, WAVE, row) for row in data]))


def load_star(path, bank):
    ids, flux, error = read_zip(path)
    usable, data, weights = reduce(flux, error)
    ids = [i for i, k in zip(ids, usable, strict=True) if k]
    if len(ids):
        data = centre(data, systemic(data, weights, bank))
    return ids, data, weights


def target_times(star):
    return np.array([x[0] for x in star["transits"]]) - rf.EPOCH


def shifted(star, rng):
    """The target's orbit with a random phase, so any control star is a null case."""
    orbit = dict(star["orbit"])
    orbit["t_periastron"] += orbit["period"] * rng.random()
    return {**star, "orbit": orbit}


def inject(data, weights, seps, flux_ratio, spec, rng):
    """Turn a control star into a twin binary, keeping its noise and artefacts."""
    light = flux_ratio / (1 + flux_ratio)
    q = flux_ratio**0.3
    # Match the line depth of the control star with the nearest model spectrum.
    mean = weights @ data / weights.sum()
    best = max(
        (
            (float(p @ mean) / np.sqrt(p @ p), n, b, p)
            for n in spec.raw
            for b in (0, 4, 8, 12)
            for p in [flatten(spec.sample(spec.profile(n, np.hypot(rf.SIGMA_LSF, b)), 0.0))[0]]
        ),
        key=lambda x: x[0],
    )
    _, name, b, p = best
    depth = p @ mean / (p @ p)
    prof = spec.profile(name, np.hypot(rf.SIGMA_LSF, b))
    one = flatten(spec.sample(prof, -seps * q / (1 + q)))
    two = flatten(spec.sample(prof, seps / (1 + q)))
    return data + depth * ((1 - light) * one + light * two - p)


def score(star, t, data, weights, bank, rng):
    """Statistic minus its median after shuffling the transits.

    A spectrum that no template fits scores highly in any order. The shuffles
    remove that part and leave only the signal that follows the orbit.
    """
    seps = rf.trial_separations(star, t, rng)
    value = rf.statistic(data, weights, seps, bank)
    if value == 0:
        return 0.0
    shuffled = []
    for _ in range(N_SHUFFLES):
        k = rng.permutation(len(t))
        shuffled.append(rf.statistic(data[k], weights[k], seps, bank))
    return max(value - float(np.median(shuffled)), 0.0)


_CACHE = {}


def setup(control_dir):
    if not _CACHE:
        spec = rf.Spectra()
        bank = build_bank(spec)
        controls = {}
        with CONTROLS.open() as f:
            names = [r["source_id"] for r in csv.DictReader(f) if r["used"] == "yes"]
        for path in (Path(control_dir) / f"{n}.zip" for n in names):
            if not path.exists():
                continue
            _, data, weights = load_star(path, bank)
            if len(data) >= MIN_TRANSITS:
                controls[path.stem] = (data, weights)
        _CACHE.update(spec=spec, bank=bank, controls=controls)
    return _CACHE


def nearest_controls(star, controls):
    want = star["snr_total"]
    order = sorted(controls, key=lambda c: abs(np.log(controls[c][1].sum() ** 0.5 / want)))
    return order[:N_CONTROLS]


def pair(times, data, weights, rng):
    """Assign control spectra to the target's transit times at random."""
    n = min(len(times), len(data))
    return (
        np.sort(rng.choice(times, n, replace=False)),
        *(lambda k: (data[k], weights[k]))(rng.choice(len(data), n, replace=False)),
    )


def calibrate(job):
    star, control_dir, n_inject = job
    c = setup(control_dir)
    times = target_times(star)
    null, twin = [], []
    rng = np.random.default_rng([11, int(star["label"][1:])])
    for name in nearest_controls(star, c["controls"]):
        for k in range(N_PHASES):
            t, data, w = pair(times, *c["controls"][name], rng)
            fake = shifted(star, rng)
            null.append(score(fake, t, data, w, c["bank"], rng))
            if k < n_inject:
                mass = 2 * star["m1"] * (1 + 0.1 * rng.normal())
                seps = rf.separation(t, rf.draw_orbit(fake["orbit"], rng), mass)
                ratio = star["keck_flux_ratio"] or 0.8
                mixed = inject(data, w, seps, ratio, c["spec"], rng)
                twin.append(score(fake, t, mixed, w, c["bank"], rng))
    cut = float(np.quantile(null, 1 - ALPHA, method="higher"))
    return dict(
        label=star["label"],
        keck_binary=star["keck_sb2"],
        cut=round(cut, 2),
        median_null=round(float(np.median(null)), 2),
        median_twin=round(float(np.median(twin)), 2) if twin else None,
        power=round(float(np.mean(np.array(twin) > cut)), 3) if twin else None,
    )


def test_star(job):
    star, target_dir, control_dir = job
    c = setup(control_dir)
    row = calibrate((star, control_dir, 0))
    ids, data, weights = load_star(Path(target_dir) / f"{star['source_id']}.zip", c["bank"])
    when = json.loads((Path(target_dir) / "times.json").read_text())
    known = [k for k, i in enumerate(ids) if i in when]
    data, weights = data[known], weights[known]
    t = np.array([when[ids[k]] for k in known]) - rf.EPOCH
    rng = np.random.default_rng([12, int(star["label"][1:])])
    usable = len(t) >= MIN_TRANSITS
    value = score(star, t, data, weights, c["bank"], rng) if usable else 0.0
    for key in ("median_twin", "power"):
        row.pop(key)
    return dict(row, transits=len(t), score=round(value, 2), flagged=bool(value > row["cut"]))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    mode, *dirs = sys.argv[1:]
    stars = json.loads(rf.TARGETS.read_text())
    with ProcessPoolExecutor(6) as pool:
        if mode == "controls":
            rows = list(pool.map(calibrate, [(s, dirs[0], 1) for s in stars]))
            write(ROOT / "survey/rvs_calibration.csv", rows)
            power = [r["power"] for r in rows if r["keck_binary"]]
            print(f"expected binaries found: {sum(power):.1f} of {len(power)}")
        elif mode == "targets":
            rows = list(pool.map(test_star, [(s, *dirs) for s in stars]))
            write(ROOT / "survey/rvs_targets.csv", rows)
            found = sum(r["flagged"] for r in rows if r["keck_binary"])
            false = sum(r["flagged"] for r in rows if not r["keck_binary"])
            usable = sum(r["transits"] >= MIN_TRANSITS for r in rows)
            print(f"usable {usable}/24, binaries found {found}/16, others flagged {false}/8")
        else:
            raise SystemExit(__doc__)
    for r in rows:
        print(*r.values(), sep="\t")


if __name__ == "__main__":
    main()
