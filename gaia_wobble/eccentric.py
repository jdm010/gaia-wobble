"""Eccentric-orbit reconstruction with variable projection.

The nonlinear parameters (period, eccentricity, phase at t=0) are searched
with a coarse multistart grid and refined by weighted nonlinear least squares.
For every trial the linear astrometric and orbital coefficients are profiled
out with the same weighted design matrix used by :mod:`physics`.
"""

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from gaia_wobble.physics import design

PERIOD_MIN = 110.0
PERIOD_MAX = 1600.0
ECC_MAX = 0.85
PERIOD_GRID = np.geomspace(PERIOD_MIN, PERIOD_MAX, 96)
ECC_GRID = np.array([0.0, 0.2833333333333333, 0.5666666666666667, ECC_MAX])
PHASE_GRID = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)


def _linear_profile(t, th, pf, y, err, period, e, phase):
    """Profile the nine linear coefficients for fixed nonlinear parameters."""
    A = design(t, th, pf, period, e, phase)
    w = 1.0 / err
    Aw = A * w[:, None]
    yw = y * w
    coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    resid = yw - Aw @ coeff
    chi2 = float(resid @ resid)
    return chi2, coeff, A, resid


def _coarse_candidates(t, th, pf, y, err):
    """Coarse multistart over period, eccentricity and orbital phase."""
    w = 1.0 / err
    yw = y * w
    candidates = []
    for period in PERIOD_GRID:
        # At e == 0 phase is degenerate; evaluate it only once.
        for e in ECC_GRID:
            phases = (0.0,) if e == 0.0 else PHASE_GRID
            for phase in phases:
                A = design(t, th, pf, period, e, phase)
                Aw = A * w[:, None]
                coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
                resid = yw - Aw @ coeff
                candidates.append((float(resid @ resid), period, e, phase))
    return candidates


def _select_seeds(candidates, count=5):
    """Pick low-chi2 seeds that are separated in nonlinear parameter space."""
    chosen = []
    for chi2, period, e, phase in sorted(candidates, key=lambda row: row[0]):
        distinct = True
        for _, p2, e2, ph2 in chosen:
            dphase = abs((phase - ph2 + np.pi) % (2.0 * np.pi) - np.pi)
            if abs(np.log(period / p2)) < 0.03 and abs(e - e2) < 0.18 and dphase < 0.7:
                distinct = False
                break
        if distinct:
            chosen.append((chi2, period, e, phase))
        if len(chosen) >= count:
            break
    return chosen


def _refine_seed(t, th, pf, y, err, period, e, phase):
    """Refine period, e and phase with the linear terms projected out."""
    w = 1.0 / err
    yw = y * w

    def resid(x):
        A = design(t, th, pf, x[0], x[1], x[2])
        Aw = A * w[:, None]
        coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        return yw - Aw @ coeff

    x0 = np.array([period, e, phase], dtype=float)
    result = least_squares(
        resid,
        x0,
        bounds=([PERIOD_MIN, 0.0, -np.inf], [PERIOD_MAX, ECC_MAX, np.inf]),
        method="trf",
        x_scale="jac",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=80,
    )
    p, ecc, ph = (float(v) for v in result.x)
    p = min(max(p, PERIOD_MIN), PERIOD_MAX)
    ecc = min(max(ecc, 0.0), ECC_MAX)
    chi2, coeff, A, _ = _linear_profile(t, th, pf, y, err, p, ecc, ph)
    return chi2, p, ecc, ph, coeff, A


def _best_circular(t, th, pf, y, err):
    """Best circular (e=0) weighted fit, used as the null comparison model."""
    w = 1.0 / err
    yw = y * w

    def chi2_at(period):
        A = design(t, th, pf, period, 0.0, 0.0)
        Aw = A * w[:, None]
        coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        resid = yw - Aw @ coeff
        return float(resid @ resid)

    coarse = []
    for i, period in enumerate(PERIOD_GRID):
        coarse.append((chi2_at(float(period)), i))
    coarse.sort()

    intervals = []
    for _, i in coarse:
        lo = PERIOD_GRID[max(i - 1, 0)]
        hi = PERIOD_GRID[min(i + 1, len(PERIOD_GRID) - 1)]
        # Skip coarse minima whose interval overlaps an already refined one.
        if any(not (hi < a or lo > b) for a, b in intervals):
            continue
        intervals.append((float(lo), float(hi)))
        if len(intervals) >= 3:
            break

    best = (np.inf, PERIOD_MIN)
    for lo, hi in intervals:
        if hi <= lo:
            val, p = chi2_at(lo), lo
        else:
            res = minimize_scalar(
                chi2_at, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3, maxiter=80)
            )
            val, p = float(res.fun), float(res.x)
        if val < best[0]:
            best = (val, p)
    return best


def reconstruct_eccentric(data, held=12):
    """Fit an eccentric orbit to later scans and score held-out scans.

    ``data`` has shape (5, n) with rows time, scan angle, parallax factor,
    measurement and uncertainty, exactly as used by :mod:`experiment`.
    The first ``held`` scans are withheld from every fit and model choice;
    they are only used to report out-of-sample residuals.  No generative
    truth is accepted or returned.
    """
    raw = np.asarray(data, dtype=float)
    if raw.ndim != 2 or raw.shape[0] != 5:
        raise ValueError("data must have shape (5, n)")
    t, th, pf, y, err = raw
    n = len(t)
    held_count = int(held)
    mask = np.arange(n) >= held_count
    if not np.any(mask):
        raise ValueError("held leaves no scans for fitting")

    tl, thl, pfl, yl, errl = t[mask], th[mask], pf[mask], y[mask], err[mask]
    nfit = int(mask.sum())

    candidates = _coarse_candidates(tl, thl, pfl, yl, errl)
    seeds = _select_seeds(candidates, count=5)

    best = None
    for _, period, e, phase in seeds:
        trial = _refine_seed(tl, thl, pfl, yl, errl, period, e, phase)
        if best is None or trial[0] < best[0]:
            best = trial

    chi2_circ, p_circ = _best_circular(tl, thl, pfl, yl, errl)

    # The eccentric family contains the circular family at e = 0.  Guard
    # against a refinement that fails to beat the dedicated circular fit.
    if chi2_circ < best[0]:
        chi2, coeff, A, _ = _linear_profile(tl, thl, pfl, yl, errl, p_circ, 0.0, 0.0)
        best = (chi2, p_circ, 0.0, 0.0, coeff, A)

    chi2, period, ecc, phase, coeff, _ = best
    phase = float(phase % (2.0 * np.pi))

    # Re-evaluate the final model on all scan times so held-out predictions
    # use the parameters learned strictly from the later scans.
    A = design(t, th, pf, period, ecc, phase)
    pred = A @ coeff
    baseline = A[:, :5] @ coeff[:5]
    null_coeff, *_ = np.linalg.lstsq(A[mask, :5] / err[mask, None], y[mask] / err[mask], rcond=None)
    null_prediction = A[:, :5] @ null_coeff

    def rmse(values):
        if held_count <= 0 or not np.any(~mask):
            return None
        return float(np.sqrt(np.mean((values[~mask] - y[~mask]) ** 2)))

    small = 1e-300
    delta_bic = float(nfit * np.log(max(chi2_circ, small) / max(chi2, small)) - 2.0 * np.log(nfit))

    scans = np.c_[t, th, y - baseline, pred - baseline, err].round(6).tolist()
    return dict(
        period=float(period),
        truth=None,
        score=None,
        coeff=np.asarray(coeff[5:], dtype=float).tolist(),
        ecc=float(ecc),
        phase=phase,
        chi2=float(chi2),
        deltaBic=delta_bic,
        rms=rmse(pred),
        nullRms=rmse(null_prediction),
        held=held_count,
        scans=scans,
    )
