"""Orbital mechanics and linear astrometric fits."""

import numpy as np

YEAR_DAYS = 365.25


def solve_kepler(M, e):
    """Solve Kepler's equation E - e*sin(E) = M for E, vectorized over M.

    Newton-Raphson with a fixed iteration budget; accurate to ~1e-12
    for all 0 <= e < 1.
    """
    M = np.asarray(M, dtype=float)
    e = float(e)
    if not (0.0 <= e < 1.0):
        raise ValueError("eccentricity e must satisfy 0 <= e < 1")
    # Good initial guess for all eccentricities.
    E = M + e * np.sin(M) + 0.5 * e * e * np.sin(2.0 * M)
    for _ in range(50):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E = E - dE
        if np.all(np.abs(dE) < 1e-13):
            break
    return E


def orbit(t, period, e=0.0, phase=0.0):
    """Relative orbit (X, Y) = (cos E - e, sqrt(1-e^2) sin E).

    t in days, period in days, phase is the mean anomaly at t=0 (radians).
    Returns a tuple of two ndarrays shaped like t.
    """
    t = np.asarray(t, dtype=float)
    e = float(e)
    M = 2.0 * np.pi * t / float(period) + float(phase)
    E = solve_kepler(M, e)
    X = np.cos(E) - e
    Y = np.sqrt(1.0 - e * e) * np.sin(E)
    return X, Y


def design(t, theta, pf, period=None, e=0.0, phase=0.0):
    """Astrometry design matrix.

    Columns (5): sin(th), cos(th), tau*sin(th), tau*cos(th), pf
    Extra columns (4, only if period is not None):
        X*sin(th), X*cos(th), Y*sin(th), Y*cos(th)
    where tau = t/365.25.  Returns shape (n, 5) or (n, 9).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    n = t.shape[0]
    theta = np.broadcast_to(np.asarray(theta, dtype=float), (n,))
    pf_arr = np.broadcast_to(np.asarray(pf, dtype=float), (n,))
    tau = t / YEAR_DAYS
    s = np.sin(theta)
    c = np.cos(theta)

    cols = [s, c, tau * s, tau * c, pf_arr]
    if period is not None:
        X, Y = orbit(t, period, e=e, phase=phase)
        cols.extend([X * s, X * c, Y * s, Y * c])
    return np.column_stack(cols)


def fit(A, y, sigma):
    """Weighted linear least squares.

    Returns (coeff, chi2) where chi2 = sum(((y - A@coeff)/sigma)^2).
    """
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    w = 1.0 / sigma
    Aw = A * w[:, None]
    yw = y * w
    coeff, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    resid = (y - A @ coeff) / sigma
    chi2 = float(np.sum(resid * resid))
    return coeff, chi2
