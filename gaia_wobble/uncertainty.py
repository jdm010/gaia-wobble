"""Period posteriors for circular orbits.

Scans are modelled as y = B gamma + C(P) beta + noise. The five astrometric
terms gamma have a flat prior and are projected out by weighted QR. The four
orbit coefficients beta have an isotropic Gaussian prior and are marginalised
analytically. log P is uniform over the search range and evaluated on a grid.
Withheld scans are removed before the calculation.

``python -m gaia_wobble.uncertainty`` writes ``web/clouds.js``.
"""

import json
from pathlib import Path

import numpy as np

from gaia_wobble.physics import design

ORBIT_PRIOR_SIGMA = 10.0  # mas, weak proper prior on [a, b, f, g]
PERIOD_MIN = 110.0  # days, same search interval as experiment.GRID
PERIOD_MAX = 1600.0  # days
N_GRID = 3001  # dense log-spaced period grid
N_SAMPLES = 80
LOWER_QUANTILE = 0.05  # central 90% interval = [5%, 95%]
UPPER_QUANTILE = 0.95

DEMO_HELD = 12
HD_HELD_DAY = 127.0  # visits before 29 Nov 2014 are the holdout
HD_SEED = 81040
# (seed, amplitude, period, tilt, noise), identical to experiment.main().
DEMO_CONFIGS = (
    (14, 0.78, 672, 0.46, 0.17),
    (55, 0.39, 343, 0.69, 0.29),
    (31, 0.19, 1240, 0.33, 0.38),
    (89, 0, 0.1, 0, 0.21),
)
CLOUDS_PATH = Path(__file__).resolve().parents[1] / "web" / "clouds.js"
_ORBIT_COLUMNS = 4


def period_grid():
    """Return the dense log-spaced period grid in days."""
    return np.geomspace(PERIOD_MIN, PERIOD_MAX, N_GRID)


def _prepare(data):
    """Whiten data and project out the five shared astrometric columns.

    Parameters
    ----------
    data : array-like, shape (5, n)
        Rows are time, scan angle, parallax factor, measurement and error.

    Returns
    -------
    tuple
        ``(t, sin_theta, cos_theta, inv_sigma, Q, residual)`` where ``Q`` is
        an orthonormal basis for the whitened nuisance columns and
        ``residual`` is the whitened measurement orthogonal to them.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 5:
        raise ValueError("data must have shape (5, n)")
    if arr.shape[1] < 10:
        raise ValueError("at least 10 later scans are required")
    t, theta, pf, y, sigma = arr
    if not np.all(np.isfinite(arr)) or np.any(sigma <= 0.0):
        raise ValueError("data must be finite with positive uncertainties")

    inv_sigma = 1.0 / sigma
    base = design(t, theta, pf)
    weighted_base = base * inv_sigma[:, None]
    Q, R = np.linalg.qr(weighted_base, mode="reduced")
    diag = np.abs(np.diag(R))
    if diag.size != 5 or diag.min() <= np.finfo(float).eps * max(diag.max(), 1.0):
        raise ValueError("shared astrometric columns are rank deficient")
    yw = y * inv_sigma
    residual = yw - Q @ (Q.T @ yw)
    # One re-orthogonalisation pass keeps the residual tightly in Q-perp.
    residual = residual - Q @ (Q.T @ residual)
    return t, np.sin(theta), np.cos(theta), inv_sigma, Q, residual


def _orbit_projected(prep, period):
    """Whiten and project the four circular-orbit columns at one period."""
    t, sin_t, cos_t, inv_sigma, Q, _ = prep
    phase = 2.0 * np.pi * t / float(period)
    c = np.cos(phase)
    s = np.sin(phase)
    orbit = np.column_stack((c * sin_t, c * cos_t, s * sin_t, s * cos_t))
    weighted = orbit * inv_sigma[:, None]
    projected = weighted - Q @ (Q.T @ weighted)
    projected = projected - Q @ (Q.T @ projected)
    return projected


def _conditional_gaussian(prep, period, prior_sigma):
    """Return (log marginal likelihood, beta mean, beta covariance, L)."""
    if not (np.isfinite(period) and period > 0.0):
        raise ValueError("period must be positive and finite")
    if not (np.isfinite(prior_sigma) and prior_sigma > 0.0):
        raise ValueError("prior_sigma must be positive and finite")
    _, _, _, _, _, residual = prep
    Cp = _orbit_projected(prep, period)
    prior_precision = 1.0 / float(prior_sigma) ** 2
    M = Cp.T @ Cp + prior_precision * np.eye(_ORBIT_COLUMNS)
    L = np.linalg.cholesky(M)  # M = L L.T, always SPD
    rhs = Cp.T @ residual
    z = np.linalg.solve(L, rhs)  # L^{-1} rhs
    mean = np.linalg.solve(L.T, z)  # M^{-1} rhs

    # Evaluate the Gaussian quadratic through the actual residual to avoid
    # cancellation when the orbit fits very well.
    fit_residual = residual - Cp @ mean
    quadratic = float(fit_residual @ fit_residual + prior_precision * (mean @ mean))
    log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
    log_marginal = -0.5 * (quadratic + log_det)

    Linv = np.linalg.solve(L, np.eye(_ORBIT_COLUMNS))
    covariance = Linv.T @ Linv
    covariance = 0.5 * (covariance + covariance.T)
    return log_marginal, mean, covariance, L


def log_marginal_likelihood(data, periods, prior_sigma=ORBIT_PRIOR_SIGMA):
    """Log marginal likelihood of the later scans at one or more periods.

    The five shared astrometric terms are marginalised with a flat prior and
    the four orbit coefficients with ``N(0, prior_sigma**2 I)``.  The result
    omits only constants that do not depend on the period.
    """
    prep = _prepare(data)
    grid = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    values = np.array([_conditional_gaussian(prep, p, prior_sigma)[0] for p in grid])
    return float(values[0]) if np.ndim(periods) == 0 else values


def conditional_posterior(data, period, prior_sigma=ORBIT_PRIOR_SIGMA):
    """Return ``(mean, covariance)`` of [a, b, f, g] conditional on period.

    The mean and covariance are those of the Gaussian posterior after
    marginalising the shared astrometric terms and applying the proper weak
    orbit prior.
    """
    prep = _prepare(data)
    _, mean, covariance, _ = _conditional_gaussian(prep, period, prior_sigma)
    return mean, covariance


def _logsumexp(values):
    values = np.asarray(values, dtype=np.float64)
    peak = float(np.max(values))
    if not np.isfinite(peak):
        raise ValueError("non-finite log posterior")
    return peak + float(np.log(np.sum(np.exp(values - peak))))


def period_posterior(data, periods=None, prior_sigma=ORBIT_PRIOR_SIGMA):
    """Evaluate the marginal posterior of period on a log-spaced grid.

    Returns a dictionary with the grid, log marginal likelihood, normalised
    grid weights, their cumulative distribution and the trapezoidal log
    evidence.  Weights integrate a uniform prior on log period using
    trapezoidal weights in log period, so non-uniform grids are handled too.
    """
    if periods is None:
        periods = period_grid()
    periods = np.asarray(periods, dtype=np.float64)
    if periods.ndim != 1 or periods.size < 2:
        raise ValueError("periods must be a one-dimensional grid")
    if not np.all(np.isfinite(periods)) or np.any(periods <= 0.0):
        raise ValueError("periods must be positive and finite")
    order = np.argsort(periods)
    periods = periods[order]
    if np.any(np.diff(periods) <= 0.0):
        raise ValueError("periods must be distinct")

    log_marginal = log_marginal_likelihood(data, periods, prior_sigma)
    log_period = np.log(periods)
    step = np.diff(log_period)
    trap = np.zeros(periods.size, dtype=np.float64)
    trap[:-1] += 0.5 * step
    trap[1:] += 0.5 * step
    log_unnormalised = log_marginal + np.log(trap)
    log_evidence = _logsumexp(log_unnormalised)
    weights = np.exp(log_unnormalised - log_evidence)
    weights /= weights.sum()
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    return {
        "periods": periods,
        "log_marginal": log_marginal,
        "log_evidence": log_evidence,
        "weights": weights,
        "cdf": cdf,
    }


def period_quantiles(posterior, quantiles=(LOWER_QUANTILE, UPPER_QUANTILE)):
    """Interpolate period quantiles in days from a ``period_posterior`` dict."""
    q = np.atleast_1d(np.asarray(quantiles, dtype=np.float64))
    if np.any((q < 0.0) | (q > 1.0)):
        raise ValueError("quantiles must lie in [0, 1]")
    log_period = np.log(posterior["periods"])
    cdf = posterior["cdf"]
    values = np.exp(np.interp(q, cdf, log_period))
    return values


def _inverse_cdf_periods(posterior, n):
    """Stratified inverse-CDF period draws (midpoint rule in probability)."""
    probabilities = (np.arange(n, dtype=np.float64) + 0.5) / n
    log_period = np.log(posterior["periods"])
    return np.exp(np.interp(probabilities, posterior["cdf"], log_period))


def sample_posterior(data, n=N_SAMPLES, seed=0, periods=None, prior_sigma=ORBIT_PRIOR_SIGMA):
    """Draw posterior samples of ``[period, a, b, f, g]``.

    Periods use stratified inverse-CDF draws over the log-period posterior,
    giving even coverage of the central 90% and tails.  For each period the
    orbit coefficients are drawn from the exact conditional Gaussian
    posterior with a Cholesky factor.  Only ``data`` (later scans) enters.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    posterior = period_posterior(data, periods=periods, prior_sigma=prior_sigma)
    draw_periods = _inverse_cdf_periods(posterior, int(n))
    prep = _prepare(data)
    rng = np.random.default_rng(seed)
    draws = np.empty((int(n), 5), dtype=np.float64)
    for i, period in enumerate(draw_periods):
        _, mean, _, L = _conditional_gaussian(prep, period, prior_sigma)
        # If L L.T = M then L^{-T} L^{-1} is the posterior covariance.
        beta = mean + np.linalg.solve(L.T, rng.standard_normal(_ORBIT_COLUMNS))
        draws[i, 0] = period
        draws[i, 1:] = beta
    return draws


def cloud(data, n=N_SAMPLES, seed=0, periods=None, prior_sigma=ORBIT_PRIOR_SIGMA):
    """Return ``{lo, hi, samples}`` for one case.

    ``lo`` and ``hi`` are the 5th and 95th percentiles (central 90% interval)
    of the sampled periods in days.  ``samples`` has ``n`` rows of
    ``[period, a, b, f, g]``.
    """
    samples = sample_posterior(data, n=n, seed=seed, periods=periods, prior_sigma=prior_sigma)
    lo, hi = np.percentile(samples[:, 0], [100.0 * LOWER_QUANTILE, 100.0 * UPPER_QUANTILE])
    return {
        "lo": float(lo),
        "hi": float(hi),
        "samples": samples.tolist(),
    }


def later_scans(data, held):
    """Drop the first ``held`` scans (ordered by time) before any fitting."""
    arr = np.asarray(data, dtype=np.float64)
    held = int(held)
    if held < 0 or held >= arr.shape[1]:
        raise ValueError("held must leave at least one later scan")
    return arr[:, held:]


def hd_later():
    """Actual later-scans-only HD 81040 data from ``hd81040.load()``."""
    from gaia_wobble.hd81040 import load

    data = load()
    held = int(np.sum(data[0] < HD_HELD_DAY))
    return later_scans(data, held)


def demo_later(config):
    """Synthetic demo data with held-out scans removed via ``simulate``."""
    from gaia_wobble.experiment import simulate

    seed, amplitude, period, tilt, noise = config
    data = simulate(np.random.default_rng(seed), amplitude, period, tilt, noise)
    return later_scans(data, DEMO_HELD)


def load_cases():
    """Return ``[(name, later_data, seed), ...]``: HD first, then 4 demos."""
    cases = [("hd81040", hd_later(), HD_SEED)]
    for config in DEMO_CONFIGS:
        cases.append((str(config[0]), demo_later(config), int(config[0])))
    return cases


def build_clouds(periods=None, prior_sigma=ORBIT_PRIOR_SIGMA, n=N_SAMPLES):
    """Compute the five posterior clouds in export order (HD first)."""
    return [
        cloud(data, n=n, seed=seed, periods=periods, prior_sigma=prior_sigma)
        for _, data, seed in load_cases()
    ]


def write_clouds(path=CLOUDS_PATH, clouds=None, **kwargs):
    """Write ``web/clouds.js`` as ``const clouds = [...];``."""
    if clouds is None:
        clouds = build_clouds(**kwargs)
    text = "const clouds = " + json.dumps(clouds, allow_nan=False, separators=(",", ":")) + ";\n"
    Path(path).write_text(text)
    return clouds


def main():
    cases = load_cases()
    clouds = [cloud(data, n=N_SAMPLES, seed=seed) for _, data, seed in cases]
    write_clouds(clouds=clouds)
    for (name, data, _), result in zip(cases, clouds):
        arr = np.asarray(result["samples"])
        print(
            name,
            "n_later=%d" % data.shape[1],
            "lo=%.2f hi=%.2f median=%.2f"
            % (result["lo"], result["hi"], float(np.median(arr[:, 0]))),
            "coeff_scale=%.3f" % float(np.sqrt(np.mean(arr[:, 1:] ** 2))),
        )


if __name__ == "__main__":
    main()
