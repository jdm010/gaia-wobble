"""Simulated signals that can be mistaken for an orbit.

``mimic(schedule, rng, kind)`` returns a noiseless along-scan signal in mas.

quiet       zero
activity    two spot groups with 5-100 d rotation and 20-300 d lifetimes
instrument  three scan-angle harmonics plus one to three persistent jumps
binary      an unresolved orbit with a 3,000-20,000 d period

Except for ``quiet``, the RMS is log-uniform from 0.03 to 1 mas. These strengths
are assumptions chosen to stress the detector.
"""

from __future__ import annotations

import math

import numpy as np

from gaia_wobble.physics import design

KINDS = ("quiet", "activity", "instrument", "binary")

# Characteristic signal RMS for non-quiet kinds (mas).
AMPLITUDE_RANGE = (0.03, 1.0)

ACTIVITY_PERIOD_RANGE = (5.0, 100.0)  # days
ACTIVITY_LIFETIME_RANGE = (20.0, 300.0)  # days
ACTIVITY_WEIGHT_RANGE = (0.25, 0.75)
ACTIVITY_AXIS_RANGE = (0.35, 1.0)
ACTIVITY_MODULATION_RANGE = (0.25, 0.65)
ACTIVITY_DIFFERENTIAL_RANGE = (0.02, 0.12)

INSTRUMENT_HARMONICS = (1.0, 0.55, 0.25)  # m = 1, 2, 3
INSTRUMENT_MAX_JUMPS = 3
INSTRUMENT_JUMP_RANGE = (0.5, 1.5)

BINARY_PERIOD_RANGE = (3000.0, 20000.0)  # days
BINARY_ECC_RANGE = (0.0, 0.8)

_GEOMETRY_ROWS = (0, 1, 2, 4)


def _loguniform(rng, low, high):
    """Draw from a log-uniform distribution on [low, high]."""
    return float(np.exp(rng.uniform(math.log(low), math.log(high))))


def _validate(schedule):
    """Check the schedule geometry without reading or copying the y row."""
    source = np.asarray(schedule, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] != 5:
        raise ValueError("schedule must have shape (5, n_visits)")
    if source.shape[1] == 0:
        raise ValueError("schedule must contain at least one visit")
    if not np.isfinite(source[list(_GEOMETRY_ROWS)]).all():
        raise ValueError("schedule time, angle, parallax factor and sigma must be finite")
    return source


def _rms_scaled(raw, target):
    """Scale a finite waveform to a requested RMS, with a degenerate guard."""
    raw = np.asarray(raw, dtype=np.float64)
    rms = float(np.sqrt(np.mean(raw * raw)))
    if not rms > 0.0:
        raw = np.ones(raw.shape, dtype=np.float64)
        rms = 1.0
    return raw * (target / rms)


def _activity(source, rng, target):
    """Quasi-periodic rotating spot photocentre projected along scan."""
    t, theta = source[0], source[1]
    period = _loguniform(rng, *ACTIVITY_PERIOD_RANGE)
    drift = rng.uniform(*ACTIVITY_DIFFERENTIAL_RANGE) * rng.choice((-1.0, 1.0))
    period2 = period * (1.0 + drift)
    tau = _loguniform(rng, *ACTIVITY_LIFETIME_RANGE)
    tau2 = tau * rng.uniform(0.6, 1.4)
    weight2 = rng.uniform(*ACTIVITY_WEIGHT_RANGE)
    axis = rng.uniform(*ACTIVITY_AXIS_RANGE)
    depth = rng.uniform(*ACTIVITY_MODULATION_RANGE)
    phi1, phi2, psi1, psi2 = rng.uniform(0.0, 2.0 * math.pi, size=4)

    env1 = 1.0 + depth * np.sin(2.0 * math.pi * t / tau + psi1)
    env2 = 1.0 + depth * np.sin(2.0 * math.pi * t / tau2 + psi2)
    phase1 = 2.0 * math.pi * t / period + phi1
    phase2 = 2.0 * math.pi * t / period2 + phi2
    east = env1 * np.cos(phase1) + weight2 * env2 * np.cos(phase2)
    north = axis * (env1 * np.sin(phase1) + weight2 * env2 * np.sin(phase2))
    raw = east * np.sin(theta) + north * np.cos(theta)
    return _rms_scaled(raw, target)


def _instrument(source, rng, target):
    """Scan-angle Fourier systematics plus persistent calibration jumps."""
    t, theta = source[0], source[1]
    raw = np.zeros(theta.size, dtype=np.float64)
    for harmonic, weight in enumerate(INSTRUMENT_HARMONICS, start=1):
        raw += weight * np.cos(harmonic * theta + rng.uniform(0.0, 2.0 * math.pi))

    times = np.unique(t)
    if times.size > 1:
        count = int(rng.integers(1, INSTRUMENT_MAX_JUMPS + 1))
        count = min(count, times.size - 1)
        positions = np.sort(rng.choice(np.arange(1, times.size), size=count, replace=False))
        boundaries = 0.5 * (times[positions - 1] + times[positions])
        signs = rng.choice((-1.0, 1.0), size=count)
        sizes = signs * rng.uniform(*INSTRUMENT_JUMP_RANGE, size=count)
        for boundary, size in zip(boundaries, sizes):
            raw += np.where(t >= boundary, size, 0.0)
    return _rms_scaled(raw, target)


def _binary(source, rng, target):
    """Long-period orbital photocentre curvature from physics.design."""
    t, theta, pf = source[0], source[1], source[2]
    period = _loguniform(rng, *BINARY_PERIOD_RANGE)
    eccentricity = float(rng.uniform(*BINARY_ECC_RANGE))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    basis = design(t, theta, pf, period, eccentricity, phase)[:, 5:]

    node = rng.uniform(0.0, 2.0 * math.pi)
    omega = rng.uniform(0.0, 2.0 * math.pi)
    cos_i = rng.uniform(-1.0, 1.0)
    c, s = math.cos(node), math.sin(node)
    u, v = math.cos(omega), math.sin(omega)
    sky = np.array([[c, -cos_i * s], [s, cos_i * c]])
    turn = np.array([[u, -v], [v, u]])
    # Orbital columns are [X*sin, X*cos, Y*sin, Y*cos].
    coefficients = (sky @ turn).T.ravel()
    return _rms_scaled(basis @ coefficients, target)


def mimic(schedule, rng, kind):
    """Generate one noiseless impostor signal in mas.

    Parameters
    ----------
    schedule : array-like, shape (5, N)
        Visit table ``[time, scan_angle, parallax_factor, y, sigma]``.
        Rows 0-2 generate the signal; ``y`` is intentionally ignored.
    rng : numpy.random.Generator
        Random source used for all prior draws.
    kind : {'quiet', 'activity', 'instrument', 'binary'}
        Impostor family.

    Returns
    -------
    ndarray, shape (N,), float64
        Along-scan displacement to add to injected data.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    source = _validate(schedule)
    n = source.shape[1]
    if kind == "quiet":
        return np.zeros(n, dtype=np.float64)

    target = _loguniform(rng, *AMPLITUDE_RANGE)
    if kind == "activity":
        return _activity(source, rng, target)
    if kind == "instrument":
        return _instrument(source, rng, target)
    return _binary(source, rng, target)
