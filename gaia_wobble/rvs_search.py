"""Search real Gaia RVS epoch spectra for a second star on the astrometric orbit.

    python -m gaia_wobble.rvs_search controls SAMPLE   # calibrate on control stars
    python -m gaia_wobble.rvs_search targets SAMPLE    # score the sample
    python -m gaia_wobble.rvs_search survey SAMPLE     # score with decoys; can be resumed
    python -m gaia_wobble.rvs_search quarter SAMPLE    # second decoy, after a survey

SAMPLE names a file in survey/: geodes_cool, known_outcomes,
survey_binaries or planet_candidates.
Download the spectra first with gaia_wobble.rvs_fetch. docs/rvs_protocol.md gives
the rules for each test.
"""

import csv
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from gaia_wobble import rvs_feasibility as rf

ROOT = rf.ROOT
CONTROLS = ROOT / "survey/rvs_controls.csv"
SPECTRA = ROOT / "data/rvs"
WIDTHS = ROOT / "survey/rvs_line_width.json"
WAVE = np.arange(8465, 8695, rf.PIXEL)
N_CONTROLS = 20  # controls per target, nearest in signal-to-noise and colour
N_PHASES = 12
FIRST_SHARP_DAY = -985.0  # spectra taken earlier, before the first refocus, are blurred
FLOOR = 0.008  # error per pixel left after the line-width correction
N_INJECT = 3
MIN_CUT = 6.0  # lowest score that can be flagged
ALPHA = 0.02
WOBBLE = (0.01, 0.02, 0.04, 0.06)  # velocity of a single star as a fraction of the separation
LIGHT = (0.25, 0.375, 0.5, 0.625, 0.75)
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


COOL = ("T03300_p00", "T03500_p00", "T03700_p00", "T03500_m05")
WARM = {t: f"T0{t}_p00" for t in (3700, 4000, 4500, 5000, 5500, 6000)}


def template_names(bp_rp):
    """Templates to try for a star of this colour."""
    if bp_rp > 1.9:
        return COOL
    teff = np.interp(
        bp_rp, (0.65, 0.82, 0.98, 1.25, 1.5, 1.8), (6200, 5770, 5300, 4750, 4300, 3900)
    )
    return tuple(WARM[t] for t in sorted(WARM, key=lambda t: abs(t - teff))[:3])


def build_bank(spec, names=COOL):
    bank = []
    for name in names:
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


def visit(transit_id):
    """Days after J2017.5, telescope (0 or 1) and CCD row encoded in a transit id."""
    i = int(transit_id)
    return (i >> 17) * 204800 / 86400e9 - rf.EPOCH, i >> 15 & 3, i >> 12 & 7


def width_profile(data, weights):
    """Change in a star's mean spectrum per km^2/s^2 of added line variance."""
    mean = weights @ data / weights.sum()
    shifted_pair = [np.interp(WAVE * (1 + v / rf.C), WAVE, mean) for v in (-12, 12)]
    return flatten(np.mean(shifted_pair, axis=0)[None])[0] / 144 - mean / 144


def width_changes(data, weights):
    """Added line variance of each transit, with its error, in km^2/s^2."""
    shape = width_profile(data, weights)
    moving = data - weights @ data / weights.sum()
    return moving @ shape / (shape @ shape), 1 / np.sqrt(weights * (shape @ shape))


def instrument_width(ids):
    """Line variance added by the instrument, measured on control stars."""
    table = json.loads(WIDTHS.read_text())
    out = []
    for t, telescope, row in map(visit, ids):
        base = np.interp(t, table["day"], table["variance"][telescope])
        out.append(base + table["row"][telescope][row - 4])
    return np.array(out)


def load_star(path, bank, correct=True):
    ids, flux, error = read_zip(path)
    usable, data, weights = reduce(flux, error)
    ids = [i for i, k in zip(ids, usable, strict=True) if k]
    if len(ids):
        data = centre(data, systemic(data, weights, bank))
    if correct and len(ids):
        sharp = np.array([visit(i)[0] > FIRST_SHARP_DAY for i in ids])
        ids = [i for i, k in zip(ids, sharp, strict=True) if k]
        data, weights = data[sharp], weights[sharp]
        if len(ids):
            extra = instrument_width(ids)
            data = data - np.outer(
                extra - np.average(extra, weights=weights), width_profile(data, weights)
            )
            weights = 1 / (1 / weights + FLOOR**2)
    return ids, data, weights


def measure_instrument():
    """Write the instrument's line variance against time, telescope and CCD row."""
    spec = rf.Spectra()
    rows = []
    with CONTROLS.open() as f:
        used = [r for r in csv.DictReader(f) if r["used"] == "yes"]
    for r in used:
        path = SPECTRA / f"{r['source_id']}.zip"
        ids, data, weights = load_star(path, bank_for(spec, float(r["bp_rp"])), correct=False)
        sharp = np.array([visit(i)[0] > FIRST_SHARP_DAY for i in ids], bool)
        if sharp.sum() < MIN_TRANSITS:
            continue
        kept = [i for i, k in zip(ids, sharp, strict=True) if k]
        change, error = width_changes(data[sharp], weights[sharp])
        rows += [(*visit(i), c, e) for i, c, e in zip(kept, change, error, strict=True)]
    day, telescope, row, change, error = np.array(rows).T
    w = 1 / (error**2 + 8.0**2)
    edges = np.concatenate([np.arange(-1000, 900, 60), [940]])
    slot = np.clip(np.digitize(day, edges) - 1, 0, len(edges) - 2)
    base, by_row = np.zeros((2, len(edges) - 1)), np.zeros((2, 4))
    for _ in range(10):
        for k in (0, 1):
            for j in range(len(edges) - 1):
                q = (telescope == k) & (slot == j)
                left = change[q] - by_row[k][row[q].astype(int) - 4]
                base[k, j] = np.average(left, weights=w[q]) if q.any() else 0.0
            for j in range(4):
                q = (telescope == k) & (row == j + 4)
                by_row[k, j] = np.average(change[q] - base[k][slot[q]], weights=w[q])
    middle = (edges[:-1] + edges[1:]) / 2
    table = dict(day=middle.tolist(), variance=base.round(2).tolist(), row=by_row.round(2).tolist())
    WIDTHS.write_text(json.dumps(table) + "\n")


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


def spread(v):
    """Linear-interpolation indices and weights for velocities on ``rf.VGRID``."""
    x = np.clip(v - rf.VGRID[0], 0, len(rf.VGRID) - 1.001)
    k = x.astype(int)
    return k, x - k


def changes(data, weights, seps, bank, lights=LIGHT):
    """Chi-squared gained by line-profile changes that follow a predicted separation.

    The star's own mean spectrum is removed from the data and from the model, so a
    template that fits the average spectrum badly cannot create or hide a signal.
    The secondary must give 25% to 75% of the light, and the line depth must agree
    with the depth of the mean spectrum.
    """
    total = weights.sum()
    mean = weights @ data / total
    moving = data - mean
    trials = np.arange(len(seps))[:, None]
    best = 0.0
    for m, auto in bank:
        gram = m @ m.T
        depth = max(np.max(m[145:156] @ mean) / auto[0], 0.0)
        cc = (moving @ m.T) * weights[:, None]
        rows = np.arange(len(data))
        parts = []
        for v in (-seps / 2, seps / 2):
            k, f = spread(v)
            match = (cc[rows, k] * (1 - f) + cc[rows, k + 1] * f).sum(axis=1)
            histogram = np.zeros((len(seps), len(rf.VGRID)))
            np.add.at(histogram, (trials, k), weights * (1 - f))
            np.add.at(histogram, (trials, k + 1), weights * f)
            parts.append((match, histogram))
        (r1, h1), (r2, h2) = parts
        g1, g2 = h1 @ gram, h2 @ gram
        m11, m12, m22 = (g1 * h1).sum(1), (g1 * h2).sum(1), (g2 * h2).sum(1)
        size = np.minimum(np.abs(seps), 149)
        k = size.astype(int)
        cross = ((auto[k] * (1 - size + k) + auto[k + 1] * (size - k)) * weights).sum(axis=1)
        for light in lights:
            a, b = 1 - light, light
            match = a * r1 + b * r2
            power = (a * a + b * b) * auto[0] * total + 2 * a * b * cross
            power -= (a * a * m11 + 2 * a * b * m12 + b * b * m22) / total
            power = np.maximum(power, 1e-9)
            amplitude = np.clip(match / power, 0.7 * depth, 1.4 * depth)
            best = max(best, float((2 * amplitude * match - amplitude**2 * power).max()))
    return best


def score(star, t, data, weights, bank, rng):
    """Evidence for a second star over a single star that moves with the orbit."""
    seps = rf.trial_separations(star, t, rng)
    twin = changes(data, weights, seps, bank)
    if twin == 0:
        return 0.0
    single = max(changes(data, weights, 2 * k * seps, bank, (0.0, 1.0)) for k in WOBBLE)
    return max(twin - single, 0.0)


_CACHE = {}


def setup():
    if not _CACHE:
        spec = rf.Spectra()
        with CONTROLS.open() as f:
            used = {
                r["source_id"]: float(r["bp_rp"]) for r in csv.DictReader(f) if r["used"] == "yes"
            }
        controls = {}
        for name, colour in used.items():
            path = SPECTRA / f"{name}.zip"
            if not path.exists():
                continue
            _, data, weights = load_star(path, bank_for(spec, colour))
            if len(data) >= MIN_TRANSITS:
                controls[name] = (data, weights, colour)
        _CACHE.update(spec=spec, controls=controls)
    return _CACHE


_BANKS = {}


def bank_for(spec, colour):
    names = template_names(colour)
    if names not in _BANKS:
        _BANKS[names] = build_bank(spec, names)
    return _BANKS[names]


def nearest_controls(star, controls):
    def distance(name):
        _, weights, colour = controls[name]
        noise = abs(np.log(weights.sum() ** 0.5 / star["snr_total"]))
        return noise / 0.5 + abs(colour - star["bp_rp"]) / 0.2

    return sorted(controls, key=distance)[:N_CONTROLS]


def wobble(data, seps, rng):
    """Move a control star as an unseen companion would, by up to 5% of the separation."""
    size = rng.uniform(0, 0.05)
    return flatten(
        np.array(
            [
                np.interp(WAVE * (1 + size * v / rf.C), WAVE, row)
                for v, row in zip(seps, data, strict=True)
            ]
        )
    )


def pair(times, data, weights, rng):
    """Assign control spectra to the target's transit times at random."""
    n = min(len(times), len(data))
    return (
        np.sort(rng.choice(times, n, replace=False)),
        *(lambda k: (data[k], weights[k]))(rng.choice(len(data), n, replace=False)),
    )


def calibrate(star):
    c = setup()
    bank = bank_for(c["spec"], star["bp_rp"])
    times = target_times(star)
    times = times[times > FIRST_SHARP_DAY]
    null, twin = [], []
    rng = np.random.default_rng([11, int(star["label"][1:])])
    for name in nearest_controls(star, c["controls"]):
        for k in range(N_PHASES):
            t, data, w = pair(times, *c["controls"][name][:2], rng)
            fake = shifted(star, rng)
            mass = 2 * star["m1"] * (1 + 0.1 * rng.normal())
            seps = rf.separation(t, rf.draw_orbit(fake["orbit"], rng), mass)
            null.append(score(fake, t, wobble(data, seps, rng), w, bank, rng))
            if k < N_INJECT:
                ratio = star["flux_ratio"] or rng.uniform(0.5, 1.0)
                mixed = inject(data, w, seps, ratio, c["spec"], rng)
                twin.append(score(fake, t, mixed, w, bank, rng))
    cut = max(float(np.quantile(null, 1 - ALPHA, method="higher")), MIN_CUT)
    return dict(
        label=star["label"],
        source_id=star["source_id"],
        binary=star["binary"],
        cut=round(cut, 2),
        median_twin=round(float(np.median(twin)), 2),
        power=round(float(np.mean(np.array(twin) > cut)), 3),
    )


def decide(star, cut, t, data, weights, bank):
    """Score a star, then require the score to survive the loss of any one transit."""

    def value(keep):
        rng = np.random.default_rng([12, int(star["label"][1:])])
        return score(star, t[keep], data[keep], weights[keep], bank, rng)

    every = np.arange(len(t))
    full = value(every) if len(t) >= MIN_TRANSITS else 0.0
    weakest = full
    if full > cut:
        weakest = min(value(np.delete(every, k)) for k in every)
    return full, weakest


def test_star(star, decoy=False):
    row = calibrate(star)
    bank = bank_for(setup()["spec"], star["bp_rp"])
    ids, data, weights = load_star(SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([visit(i)[0] for i in ids])
    full, weakest = decide(star, row["cut"], t, data, weights, bank)
    row.update(
        transits=len(t),
        score=round(full, 2),
        without_best=round(weakest, 2),
        flagged=bool(weakest > row["cut"]),
    )
    if decoy:
        # The same spectra with the orbit a quarter to three quarters of a period out.
        rng = np.random.default_rng([13, int(star["label"][1:])])
        orbit = dict(star["orbit"])
        orbit["t_periastron"] += orbit["period"] * rng.uniform(0.25, 0.75)
        full, weakest = decide({**star, "orbit": orbit}, row["cut"], t, data, weights, bank)
        row.update(decoy_score=round(full, 2), decoy_flagged=bool(weakest > row["cut"]))
    return row


def survey_star(star):
    return test_star(star, decoy=True)


def quarter_star(star):
    """Second decoy: the orbit a quarter of a period out, with the survey's threshold."""
    bank = bank_for(setup()["spec"], star["bp_rp"])
    ids, data, weights = load_star(SPECTRA / f"{star['source_id']}.zip", bank)
    t = np.array([visit(i)[0] for i in ids])
    orbit = dict(star["orbit"])
    orbit["t_periastron"] += orbit["period"] / 4
    full, weakest = decide({**star, "orbit": orbit}, star["cut"], t, data, weights, bank)
    return dict(
        label=star["label"],
        source_id=star["source_id"],
        decoy_score=round(full, 2),
        decoy_flagged=bool(weakest > star["cut"]),
    )


MODES = {
    "controls": calibrate,
    "targets": test_star,
    "survey": survey_star,
    "quarter": quarter_star,
}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in MODES:
        raise SystemExit(__doc__)
    mode, sample = sys.argv[1:]
    stars = json.loads((ROOT / f"survey/{sample}.json").read_text())
    out = ROOT / f"survey/rvs_{sample}_{mode}.csv"
    resumable = mode in ("survey", "quarter")
    if mode == "quarter":
        with (ROOT / f"survey/rvs_{sample}_survey.csv").open() as f:
            cuts = {r["label"]: float(r["cut"]) for r in csv.DictReader(f)}
        stars = [{**s, "cut": cuts[s["label"]]} for s in stars]
    done = set()
    if resumable and out.exists():
        with out.open() as f:
            done = {r["label"] for r in csv.DictReader(f)}
    stars = [s for s in stars if s["label"] not in done]
    rows = []
    with ProcessPoolExecutor(6) as pool, out.open("a" if done else "w", newline="") as f:
        for row in pool.map(MODES[mode], stars):
            if not rows:
                writer = csv.DictWriter(f, row)
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
    if resumable:
        with out.open() as f:
            rows = list(csv.DictReader(f))
        for name in ("flagged", "decoy_flagged"):
            if name not in rows[0]:
                continue
            print(f"{name}: {sum(r[name] == 'True' for r in rows)} of {len(rows)}")
        return
    power = [r["power"] for r in rows if r["binary"]]
    print(f"expected binaries found: {sum(power):.1f} of {len(power)}")
    if mode == "targets":
        for binary, name in ((True, "binaries"), (False, "others")):
            group = [r["flagged"] for r in rows if r["binary"] == binary]
            print(f"{name} flagged: {sum(group)} of {len(group)}")


if __name__ == "__main__":
    main()
