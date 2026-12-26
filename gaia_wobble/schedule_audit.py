"""Measure false alarms of the first transformer on real Gaia schedules.

Every trial is a simulated single star. Three scenarios are scored:

gaia_schedule            times, angles and errors from seven Gaia sources
simulated_schedule       random schedules with matched length and errors
gaia_schedule_jitter_1x  Gaia schedules with unmodelled noise equal to sigma

The network was trained on 84 scans but has no positional encoding, so real
schedules of 60-95 scans are scored in batches of equal length. Results go to
``survey/schedule_audit.csv`` with 95% Wilson intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from gaia_wobble.calibrate import calibrated_probability, load_frozen
from gaia_wobble.experiment import search
from gaia_wobble.physics import design
from gaia_wobble.transformer import score_sequences

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/transformer.pt"
CALIBRATION_JS = ROOT / "web" / "calibration.js"
HD_PATH = ROOT / "survey" / "hd.npy"
VISITS_PATH = ROOT / "survey" / "visits.npz"
EXPORT = ROOT / "survey" / "schedule_audit.csv"

CUTOFF_DAYS = 127.98148
PEAK_THRESHOLD = 19.119616
N_NULLS = 200
N_NULLS_PER_SCHEDULE = N_NULLS
AUDIT_SEED = 20261230
JITTER_SCALE = 1.0
MAX_THREADS = 3
WILSON_Z = 1.959963984540054
CLIP_Z = 8.0
TIME_SPAN_DAYS = 2009.0
YEAR_DAYS = 365.25

SCENARIOS = (
    ("gaia_schedule", dict(simulated_schedule=False, jitter=0.0)),
    ("simulated_schedule", dict(simulated_schedule=True, jitter=0.0)),
    ("gaia_schedule_jitter_1x", dict(simulated_schedule=False, jitter=JITTER_SCALE)),
)
DETECTORS = ("calibrated", "peak")
CSV_COLUMNS = (
    "scenario",
    "schedule",
    "detector",
    "n",
    "false_alarms",
    "rate",
    "wilson_low",
    "wilson_high",
)


def configure_torch(max_threads=MAX_THREADS):
    """Keep CPU PyTorch bounded to at most ``max_threads`` threads."""
    threads = max(1, min(int(max_threads), os.cpu_count() or 1))
    torch.set_num_threads(threads)
    return torch.get_num_threads()


def filter_schedule(data, cutoff=CUTOFF_DAYS):
    """Drop visits before ``cutoff`` days and preserve the remaining length."""
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != 5:
        raise ValueError("schedule data must have shape (5, n_visits)")
    if not np.isfinite(array).all():
        raise ValueError("schedule data must be finite")
    kept = array[:, array[0] >= float(cutoff)]
    if kept.shape[1] < 6:
        raise ValueError("schedule leaves fewer than six visits after cutoff")
    return np.ascontiguousarray(kept)


def load_schedules(hd_path=HD_PATH, visits_path=VISITS_PATH, cutoff=CUTOFF_DAYS):
    """Load and filter the seven frozen schedules in stable order."""
    schedules = OrderedDict()
    schedules["hd"] = filter_schedule(np.load(Path(hd_path), allow_pickle=False), cutoff)
    with np.load(Path(visits_path), allow_pickle=False) as visits:
        for source_id in visits.files:
            schedules[source_id] = filter_schedule(visits[source_id], cutoff)
    return schedules


def load_calibration(path=CALIBRATION_JS):
    """Read slope, intercept and threshold from the exported calibration.js."""
    text = Path(path).read_text().strip()
    prefix = "const calibration = "
    if not text.startswith(prefix):
        raise ValueError("calibration.js does not start with the expected export")
    body = text[len(prefix) :].rstrip()
    if body.endswith(";"):
        body = body[:-1].rstrip()
    payload = json.loads(body)
    for key in ("slope", "intercept", "threshold"):
        if not isinstance(payload.get(key), (int, float)):
            raise ValueError(f"calibration.js is missing numeric {key!r}")
        payload[key] = float(payload[key])
    return payload


def sequence(data, period):
    """Variable-length transformer tokens for already-filtered schedule data.

    This mirrors transformer.sequence, but does not drop the first HELD scans:
    the audit has already applied its day cutoff and preserves every
    remaining visit.  The encoder accepts any sequence length.
    """
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != 5:
        raise ValueError("data must have shape (5, n_visits)")
    t, th, pf, y, err = array
    A0 = design(t, th, pf)
    Q = np.linalg.qr(A0 / err[:, None])[0]
    z = y / err
    z_null = z - Q @ (Q.T @ z)
    phi = 2.0 * np.pi * t / float(period)
    X, Y = np.cos(phi), np.sin(phi)
    s, c = np.sin(th), np.cos(th)
    B = np.column_stack([X * s, X * c, Y * s, Y * c]) / err[:, None]
    B = B - Q @ (Q.T @ B)
    coef, *_ = np.linalg.lstsq(B, z_null, rcond=None)
    z_orb = z_null - B @ coef
    r_null = z_null * err
    r_orb = z_orb * err
    feats = np.column_stack(
        [
            X,
            Y,
            s,
            c,
            X * s,
            X * c,
            Y * s,
            Y * c,
            t / TIME_SPAN_DAYS - 0.5,
            np.clip(r_null / err, -CLIP_Z, CLIP_Z),
            np.clip(r_orb / err, -CLIP_Z, CLIP_Z),
            (err - 0.3) / 0.2,
        ]
    )
    return feats.astype(np.float32)


def search_period(data):
    """Coarse + refined period search and coarse search features."""
    array = np.asarray(data, dtype=np.float64)
    best, features = search(array)
    refined, _ = search(array, np.linspace(0.97 * best, 1.03 * best, 121))
    return float(refined), np.asarray(features, dtype=np.float64)


def simulate_null(schedule, rng, simulated_schedule=False, jitter=0.0):
    """Make one null control (no signal, Gaussian measurement noise).

    ``schedule`` is a filtered (5, n) array.  The model's nuisance terms are
    regenerated with the same coefficient distribution as experiment.simulate.
    Per-scan sigma is resampled from the schedule's empirical uncertainty
    distribution, giving the same random sigma distribution on every trial.
    ``jitter`` adds an independent Gaussian term of std jitter * sigma on top
    of the nominal measurement noise; ``err`` remains the nominal sigma.
    """
    source = np.asarray(schedule, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] != 5:
        raise ValueError("schedule must have shape (5, n_visits)")
    t0, theta0, pf0, _, err0 = source
    n = t0.size
    if simulated_schedule:
        t = np.sort(rng.uniform(0.0, TIME_SPAN_DAYS, n))
        theta = rng.uniform(0.0, 2.0 * np.pi, n)
        pf = np.sin(2.0 * np.pi * t / YEAR_DAYS + theta)
    else:
        t, theta, pf = t0.copy(), theta0.copy(), pf0.copy()
    sigma = rng.choice(err0, size=n, replace=True)
    nuisance = design(t, theta, pf)
    coeff = np.r_[rng.normal(size=4) * 8.0, 50.0]
    y = nuisance @ coeff + rng.normal(size=n) * sigma
    if jitter:
        y = y + rng.normal(size=n) * (float(jitter) * sigma)
    return np.array([t, theta, pf, y, sigma], dtype=np.float64)


def score_datasets(model, mean, std, datasets, calibration, batch=256):
    """Score a list of (5, n) datasets with variable sequence lengths.

    Sequences are batched only with others of the same length, so padding is
    never passed to the transformer.
    """
    datasets = list(datasets)
    if not datasets:
        raise ValueError("need at least one dataset")
    configure_torch()
    seqs = []
    peaks = np.empty(len(datasets), dtype=np.float64)
    for i, data in enumerate(datasets):
        period, features = search_period(data)
        seqs.append(sequence(data, period))
        peaks[i] = float(features[1])

    raw = np.empty(len(datasets), dtype=np.float64)
    groups = {}
    for i, seq in enumerate(seqs):
        groups.setdefault(seq.shape[0], []).append(i)
    for indices in groups.values():
        for start in range(0, len(indices), batch):
            chunk_index = indices[start : start + batch]
            chunk = [seqs[i] for i in chunk_index]
            raw[chunk_index] = score_sequences(model, mean, std, chunk, batch=batch)

    calibrated = calibrated_probability(raw, calibration["slope"], calibration["intercept"])
    return dict(
        raw=raw,
        calibrated=calibrated,
        peak=peaks,
        calibrated_alarm=calibrated >= calibration["threshold"],
        peak_alarm=peaks >= PEAK_THRESHOLD,
    )


def wilson_interval(successes, trials, z=WILSON_Z):
    """Return (rate, low, high) with a 95% Wilson score interval."""
    trials = int(trials)
    successes = int(successes)
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie in [0, trials]")
    p = successes / trials
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    margin = float(z) * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    if successes == 0:
        low = 0.0
    if successes == trials:
        high = 1.0
    return p, low, high


def wilson_ci(successes, trials, z=WILSON_Z):
    """Lower and upper Wilson interval bounds."""
    _, low, high = wilson_interval(successes, trials, z)
    return low, high


def _row(scenario, schedule, detector, trials, alarms):
    rate, low, high = wilson_interval(alarms, trials)
    return dict(
        scenario=scenario,
        schedule=schedule,
        detector=detector,
        n=int(trials),
        false_alarms=int(alarms),
        rate=float(rate),
        wilson_low=float(low),
        wilson_high=float(high),
    )


def write_csv(rows, path=EXPORT):
    """Write audit rows to CSV, keeping IDs and headers stable."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in CSV_COLUMNS})


def run(n_nulls=N_NULLS, export=EXPORT, seed=AUDIT_SEED, verbose=True):
    """Run the calibration transfer audit and write the CSV table."""
    configure_torch()
    calibration = load_calibration()
    model, mean, std = load_frozen(CHECKPOINT)
    schedules = load_schedules()
    if len(schedules) != 7:
        raise RuntimeError(f"expected 7 frozen schedules, found {len(schedules)}")

    rows = []
    scenario_summaries = []
    for scenario_index, (scenario, options) in enumerate(SCENARIOS):
        totals = {detector: [0, 0] for detector in DETECTORS}
        for schedule_index, (name, schedule) in enumerate(schedules.items()):
            # Independent, reproducible stream for every scenario/schedule.
            rng = np.random.default_rng([int(seed), scenario_index, schedule_index])
            datasets = [simulate_null(schedule, rng, **options) for _ in range(int(n_nulls))]
            result = score_datasets(model, mean, std, datasets, calibration)
            for detector, alarm_key in (("calibrated", "calibrated_alarm"), ("peak", "peak_alarm")):
                alarms = int(np.sum(result[alarm_key]))
                totals[detector][0] += alarms
                totals[detector][1] += int(n_nulls)
                rows.append(_row(scenario, name, detector, int(n_nulls), alarms))
        for detector in DETECTORS:
            alarms, trials = totals[detector]
            row = _row(scenario, "ALL", detector, trials, alarms)
            rows.append(row)
            scenario_summaries.append(row)

    write_csv(rows, export)

    n_threads = torch.get_num_threads()
    if verbose:
        print(f"Frozen transformer: {CHECKPOINT.name}; torch CPU threads: {n_threads}")
        print(f"Schedules: {len(schedules)}; nulls per schedule: {n_nulls}; seed: {seed}")
        print(f"Cutoff: t >= {CUTOFF_DAYS} days; peak threshold: {PEAK_THRESHOLD}")
        for row in scenario_summaries:
            print(
                f"{row['scenario']:<24} {row['detector']:<10} "
                f"{row['false_alarms']:>4}/{row['n']:<5} "
                f"rate {row['rate']:.4f} "
                f"95% Wilson [{row['wilson_low']:.4f}, "
                f"{row['wilson_high']:.4f}]"
            )
        print(f"Wrote {export}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--nulls",
        type=int,
        default=N_NULLS,
        help="null trials per schedule and scenario (default 200)",
    )
    parser.add_argument("--export", type=Path, default=EXPORT)
    args = parser.parse_args()
    run(n_nulls=args.nulls, export=args.export)


if __name__ == "__main__":
    main()
