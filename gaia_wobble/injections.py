"""Inject synthetic companions into real Gaia schedules.

Only visit times, scan angles, parallax factors and quoted errors are taken from
``survey/epochs.npz``. The measured positions are discarded, and each injection
draws new astrometric terms and noise. ``split_ids`` gives the fixed split of 27
training, 8 calibration and 8 test stars.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from gaia_wobble.ingest import CUT
from gaia_wobble.physics import design

ROOT = Path(__file__).resolve().parents[1]
EPOCHS_PATH = ROOT / "survey" / "epochs.npz"

SPLIT_SEED = 8026
SPLIT_SIZES = {"train": 27, "cal": 8, "test": 8}

PERIOD_RANGE = (120.0, 1500.0)
AMPLITUDE_RANGE = (0.03, 1.0)
MAX_ECCENTRICITY = 0.80

MIXED_JITTER_RANGE = (0.02, 0.25)
STRESS_JITTER = 0.35
MIXED_OUTLIER_PROB = 0.02
STRESS_OUTLIER_PROB = 0.04
CORRELATION_TIMESCALE_RANGE = (5.0, 30.0)

SCENARIOS = ("clean", "mixed", "stress")


def _loguniform(rng, low, high):
    """Draw from a log-uniform distribution on [low, high]."""
    return float(np.exp(rng.uniform(math.log(low), math.log(high))))


def _schedule_from_epochs(sid, data, raw):
    """Filter one gate-4 source to post-CUT visits and zero the ordinate."""
    kept = raw > CUT
    if not np.any(kept):
        raise ValueError(f"source {sid} has no post-CUT gate-4 visits")
    out = np.array(data[:, kept], dtype=np.float64, copy=True)
    if out.shape[0] != 5 or not np.isfinite(out).all():
        raise ValueError(f"source {sid} has an invalid gate-4 schedule")
    # Never expose or reuse the real measured along-scan ordinate.
    out[3] = 0.0
    return out


def schedules():
    """Return post-CUT gate-4 schedules keyed by sorted source-ID strings.

    Each value is a fresh (5, N) float64 array with rows
    ``time_days, scan_angle, parallax_factor, y, sigma`` and ``y`` set to zero.
    """
    result = {}
    with np.load(EPOCHS_PATH, allow_pickle=False) as epochs:
        ids = sorted(k[:-2] for k in epochs.files if k.endswith("_4") and not k.endswith("_tcb"))
        for sid in ids:
            data = epochs[sid + "_4"]
            raw = epochs[sid + "_4_tcb"]
            result[sid] = _schedule_from_epochs(sid, data, raw)
    if not result:
        raise ValueError("no gate-4 schedules found in epochs.npz")
    return result


def split_ids():
    """Split sorted source IDs into train/cal/test lists of sizes 27/8/8."""
    ids = sorted(schedules())
    order = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    train_end = SPLIT_SIZES["train"]
    cal_end = train_end + SPLIT_SIZES["cal"]
    return {
        "train": shuffled[:train_end],
        "cal": shuffled[train_end:cal_end],
        "test": shuffled[cal_end:],
    }


def _correlated_noise(t, rng, amplitude, timescale):
    """Stationary OU/AR(1) errors with an exponential time correlation."""
    n = t.size
    if amplitude <= 0.0 or n == 0:
        return np.zeros(n, dtype=np.float64)
    eps = rng.normal(size=n)
    times = np.asarray(t, dtype=np.float64).tolist()
    out = np.empty(n, dtype=np.float64)
    out[0] = amplitude * eps[0]
    for i in range(1, n):
        rho = math.exp(-(times[i] - times[i - 1]) / timescale)
        out[i] = rho * out[i - 1] + amplitude * math.sqrt(max(0.0, 1.0 - rho * rho)) * eps[i]
    return out


def _noise_model(schedule, rng, scenario):
    """Draw measurement noise and report nominal extra scales for outliers."""
    sigma = schedule[4]
    n = sigma.size
    noise = rng.normal(size=n) * sigma
    if scenario == "clean":
        return noise, None

    if scenario == "mixed":
        jitter = _loguniform(rng, *MIXED_JITTER_RANGE)
        red_scale = rng.uniform(0.5, 1.0)
        red_sigma = red_scale * jitter
        outlier_prob = MIXED_OUTLIER_PROB
    else:  # stress
        jitter = STRESS_JITTER
        red_sigma = 0.5 * STRESS_JITTER
        outlier_prob = STRESS_OUTLIER_PROB

    noise = noise + rng.normal(size=n) * jitter
    timescale = _loguniform(rng, *CORRELATION_TIMESCALE_RANGE)
    noise = noise + _correlated_noise(schedule[0], rng, red_sigma, timescale)

    hits = rng.random(n) < outlier_prob
    if np.any(hits):
        scale = np.sqrt(sigma**2 + jitter**2 + red_sigma**2)
        count = int(hits.sum())
        direction = rng.choice(np.array([-1.0, 1.0]), size=count)
        magnitude = rng.uniform(5.0, 12.0, size=count)
        noise[hits] += direction * magnitude * scale[hits]
    return noise, jitter


def inject(schedule, rng, positive, scenario="mixed"):
    """Inject a companion (or a null) into a fresh-noise copy of a schedule.

    Parameters
    ----------
    schedule : array-like (5, N)
        Visit geometry and quoted uncertainty.  Its measured y row is ignored.
    rng : numpy.random.Generator
        Random source.
    positive : bool
        If true, draw an eccentric companion orbit and inject it; otherwise
        return a signal-free control.
    scenario : {'clean', 'mixed', 'stress'}
        Noise model.  ``clean`` uses only the quoted per-visit sigma.
        ``mixed`` adds log-uniform 0.02-0.25 mas jitter, short-timescale
        correlated errors and rare outliers.  ``stress`` uses 0.35 mas extra
        jitter with correlation and outliers.

    Returns
    -------
    data : ndarray (5, N)
        ``[time, angle, parallax_factor, y, sigma]`` with fresh nuisance
        coefficients, the injected signal and simulated noise.
    true_period : float
        Injected orbital period in days, or 0.0 for a control.
    signal : ndarray (N,)
        Noiseless projected orbital displacement in mas, excluding nuisance.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    source = np.asarray(schedule, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] != 5:
        raise ValueError("schedule must have shape (5, n_visits)")
    if source.shape[1] == 0:
        raise ValueError("schedule must contain at least one visit")
    if not np.isfinite(source).all():
        raise ValueError("schedule must be finite")

    t, theta, pf = source[0], source[1], source[2]
    sigma = source[4]
    n = t.size

    period = 0.0
    signal = np.zeros(n, dtype=np.float64)
    if positive:
        period = _loguniform(rng, *PERIOD_RANGE)
        amplitude = _loguniform(rng, *AMPLITUDE_RANGE)
        e = float(rng.uniform(0.0, MAX_ECCENTRICITY))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        node = float(rng.uniform(0.0, 2.0 * math.pi))
        # Isotropic inclination: cos(i) uniform on [-1, 1].
        cos_i = float(rng.uniform(-1.0, 1.0))
        c, s = math.cos(node), math.sin(node)
        # physics.design orbital columns are [X*s, X*c, Y*s, Y*c].
        # Rotate within the orbital plane before projecting the inclination.
        omega = rng.uniform(0, 2 * math.pi)
        u, v = math.cos(omega), math.sin(omega)
        sky = np.array([[c, -cos_i * s], [s, cos_i * c]])
        orbital_coeff = amplitude * (sky @ [[u, -v], [v, u]]).T.ravel()
        design_full = design(t, theta, pf, period, e, phase)
        signal = design_full[:, 5:] @ orbital_coeff

    nuisance_coeff = np.r_[rng.normal(size=4) * 8.0, 50.0]
    nuisance = design(t, theta, pf) @ nuisance_coeff
    noise, _ = _noise_model(source, rng, scenario)

    y = nuisance + signal + noise
    data = np.array([t, theta, pf, y, sigma], dtype=np.float64, copy=True)
    return data, float(period), signal
