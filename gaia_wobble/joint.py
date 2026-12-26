"""Fit HD 81040 with Gaia DR4 astrometry and published radial velocities.

Inputs are read from ``survey/``; docs/data.md records where each file came from.
The result is written to ``web/joint_data.js``.

Clock: t = 0 is JD 2456863.5 (2014-07-25). Gaia times are TCB nanoseconds since
J2010.0 plus the supplied barycentric correction. RV times are treated as JD.
The UTC-TDB offset is under a minute and is ignored.

Geometry: with X = cos E - e, Y = sqrt(1 - e^2) sin E and Thiele-Innes constants
in mas, dRA* = B X + G Y and dDec = A X + F Y. For a dark companion the
photocentre follows the host star, so

    v(t) = gamma + K [cos(nu + w) + e cos w]
    K = 2 pi AU / (P sqrt(1 - e^2)) * (a0 / parallax) * sin i
    M_c^3 / (M_star + M_c)^2 = (a0 / parallax)^3 / P^2    (AU, years, Msun)

Astrometry is unchanged by (w, node) -> (w + pi, node + pi), which flips the
sign of K. The velocities select the branch.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

from gaia_wobble.physics import design, orbit, solve_kepler

ROOT = Path(__file__).resolve().parents[1]
AST_PATH = ROOT / "survey" / "epochs.npz"
RV_PATH = ROOT / "survey" / "hd81040_rv.csv"
PHOT_PATH = ROOT / "survey" / "hd81040_photometry.csv"
REPORT_PATH = ROOT / "web" / "joint_data.js"

SOURCE = "637329067477530368"
AST_KEY = SOURCE + "_4"
AST_URL = (
    "https://gea.esac.esa.int/data-server/data?ID="
    + SOURCE
    + "&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_ASTROMETRY"
    "&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv"
)
RV_URL = (
    "https://spectroscopy-webapp-pg.obsuksprd2.unige.ch/target/HD81040/"
    "timeseries/radial-velocities?limit=10000&filters=%7B%7D&sort=%7B%7D"
)
PHOT_URL = (
    "https://gea.esac.esa.int/data-server/data?ID="
    + SOURCE
    + "&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY"
    "&DATA_STRUCTURE=DATAMODEL_STANDARD&FORMAT=csv"
)

START = 1666  # days from 2010-01-01 to 2014-07-25
JD_J2010 = 2455197.5  # Gaia TCB zero point
JD0 = JD_J2010 + START  # 2456863.5, Gaia clock day 0
DAY_NS = 86_400_000_000_000
DAY_S = 86_400.0
AU_M = 1.495978707e11
MSUN_KG = 1.989e30
MJUP_KG = 1.89813e27
YEAR_D = 365.25

HOST_MASS = 0.96
HOST_MASS_ERR = 0.04
HOST_MASS_REF = "Sozzetti et al. 2006, A&A 449, 417 (2006A&A...449..417S; arXiv:astro-ph/0511679)"

PERIOD_MIN = 110.0
PERIOD_MAX = 1600.0
ECC_MAX = 0.9

# Constants added inside sqrt() so that the log-sigma terms of the Gaussian
# likelihood can be carried as least-squares residuals.  They shift the
# objective by a constant and do not move the optimum.
C_AST = 12.0
C_RV = 1.0

PUBLISHED_TAG = "Sozzetti et al. 2006"


# --------------------------------------------------------------------------
# Data loading and clocks
# --------------------------------------------------------------------------


def ast_clock(raw_tcb_ns, bary_corr_ns):
    """Gaia TCB nanoseconds -> days since JD 2456863.5 (vectorised)."""
    raw = np.asarray(raw_tcb_ns, dtype=np.float64)
    bc = np.asarray(bary_corr_ns, dtype=np.float64)
    return (raw + bc) / DAY_NS - START


def rv_clock(time_bjd):
    """JD (DACE RJD + 2_400_000) -> days since JD 2456863.5."""
    return np.asarray(time_bjd, dtype=np.float64) - JD0


def load_astrometry(path=AST_PATH, key=AST_KEY):
    """Load gate-4 visits: t (d since JD 2456863.5), theta, pf, y (mas), err (mas)."""
    with np.load(path, allow_pickle=False) as f:
        data = np.array(f[key], dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != 5:
        raise ValueError("astrometry array must have shape (5, n)")
    t, th, pf, y, err = data
    if not np.all(np.isfinite(data)) or np.any(err <= 0):
        raise ValueError("astrometry data must be finite with positive errors")
    return dict(t=t, theta=th, pf=pf, y=y, err=err, n=data.shape[1])


def load_rv(path=RV_PATH):
    """Load the real RV table; returns times on the Gaia clock in days."""
    rows = list(csv.DictReader(Path(path).open()))
    if not rows:
        raise ValueError("empty RV table")
    t = rv_clock([float(r["time_bjd"]) for r in rows])
    v = np.array([float(r["rv_ms"]) for r in rows], dtype=np.float64)
    err = np.array([float(r["err_ms"]) for r in rows], dtype=np.float64)
    inst = np.array([r["instrument"] for r in rows])
    ref = np.array([r["reference"] for r in rows])
    if not (
        np.all(np.isfinite(t))
        and np.all(np.isfinite(v))
        and np.all(np.isfinite(err))
        and np.all(err > 0)
    ):
        raise ValueError("RV table contains non-finite values or non-positive errors")
    published = np.array([PUBLISHED_TAG in r for r in ref])
    return dict(t=t, v=v, err=err, inst=inst, ref=ref, published=published, n=len(rows))


def load_photometry(path=PHOT_PATH):
    """Load the Gaia DR4 epoch-photometry CSV (not used in the fit)."""
    rows = list(csv.DictReader(Path(path).open()))
    if not rows:
        raise ValueError("empty photometry table")
    return rows


# --------------------------------------------------------------------------
# Orbital physics
# --------------------------------------------------------------------------


def ti_constants(a0, inc, w, node):
    """Thiele-Innes constants (A, B, F, G) in mas from Campbell elements."""
    cw, sw = np.cos(w), np.sin(w)
    cO, sO = np.cos(node), np.sin(node)
    ci = np.cos(inc)
    A = a0 * (cw * cO - sw * sO * ci)
    B = a0 * (cw * sO + sw * cO * ci)
    F = a0 * (-sw * cO - cw * sO * ci)
    G = a0 * (-sw * sO + cw * cO * ci)
    return A, B, F, G


def campbell_from_ti(A, B, F, G):
    """Invert Thiele-Innes constants -> (a0, inc, w, node).

    Returns inc in [0, pi], w in [0, pi) and node in [0, 2 pi).  The pair
    (w + pi, node + pi) gives identical constants and flips the RV sign.
    """
    # A^2+B^2+F^2+G^2 = a0^2 (1 + cos^2 i) and AG - BF = a0^2 cos i.
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    a2 = u + np.sqrt(max(u * u - v * v, 0.0))
    a0 = float(np.sqrt(a2))
    cosi = float(np.clip(v / a2, -1.0, 1.0))
    inc = float(np.arccos(cosi))
    w_plus_O = np.arctan2(B - F, A + G)
    w_minus_O = np.arctan2(-(B + F), A - G)
    w = 0.5 * (w_plus_O + w_minus_O)
    turns = np.floor(w / np.pi)
    # Reduce w and the node together, since only their joint half turn is free.
    node = float((0.5 * (w_plus_O - w_minus_O) - turns * np.pi) % (2.0 * np.pi))
    w = float(w - turns * np.pi)
    return a0, inc, w, node


def rv_shape(t, period, e, phase, w):
    """Dimensionless RV curve cos(nu + w) + e cos w (unit K)."""
    t = np.asarray(t, dtype=np.float64)
    M = 2.0 * np.pi * t / float(period) + float(phase)
    E = solve_kepler(M, e)
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0))
    return np.cos(nu + w) + e * np.cos(w)


def rv_k(a0, plx, period, e, inc):
    """RV semi-amplitude K (m/s) from the astrometric orbit (dark companion)."""
    return float(
        2.0 * np.pi * AU_M / (period * DAY_S * np.sqrt(1.0 - e * e)) * (a0 / plx) * np.sin(inc)
    )


def companion_mass_mjup(a0, plx, period, m_star=HOST_MASS):
    """Companion mass (MJup) from a0 (mas), parallax (mas), period (d)."""
    a_star_au = a0 / plx
    f_m = a_star_au**3 / (period / YEAR_D) ** 2
    m_c = brentq(lambda m: m**3 / (m_star + m) ** 2 - f_m, 1e-10, 50.0)
    return float(m_c * MSUN_KG / MJUP_KG)


def mass_from_rv(K, period, e, m_star=HOST_MASS, inc=np.pi / 2.0):
    """Companion mass (MJup) from RV K (m/s), P (d), e, inclination."""
    # m sin i from the mass function f(m) = (m sin i)^3 / (M_star + m)^2.
    f_m = (period * DAY_S) * K**3 * (1.0 - e * e) ** 1.5 / (2.0 * np.pi * 6.67430e-11)
    f_m /= MSUN_KG
    m_sini = brentq(lambda m: m**3 / (m_star + m) ** 2 - f_m, 1e-12, 10.0)
    return float(m_sini * MSUN_KG / MJUP_KG / np.sin(inc))


# --------------------------------------------------------------------------
# Astrometry-only fit
# --------------------------------------------------------------------------


def _ast_profile(ast, P, e, phase, s, ti=None, y=None):
    """Profile linear astrometric parameters at fixed nonlinear parameters.

    ti is None: 9 linear columns (5 nuisance + 4 Thiele-Innes).
    ti = (A, B, F, G): orbit fixed, only the 5 nuisance columns are linear.
    """
    t, th, pf, err = ast["t"], ast["theta"], ast["pf"], ast["err"]
    if y is None:
        y = ast["y"]
    sig = np.hypot(err, s)
    if ti is None:
        A = design(t, th, pf, P, e, phase)
        Aw = A / sig[:, None]
        yw = y / sig
        c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        r = yw - Aw @ c
        return r, c
    A_, B_, F_, G_ = ti
    X, Y = orbit(t, P, e, phase)
    orb = X * (B_ * np.sin(th) + A_ * np.cos(th)) + Y * (G_ * np.sin(th) + F_ * np.cos(th))
    A5 = design(t, th, pf)
    Aw = A5 / sig[:, None]
    yw = (y - orb) / sig
    c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    r = yw - Aw @ c
    return r, c


def _ast_resid(ast, x, y=None):
    P, e, phase, s = x
    r, _ = _ast_profile(ast, P, e, phase, s, y=y)
    sig = np.hypot(ast["err"], s)
    return np.concatenate([r, np.sqrt(np.log(sig**2) + C_AST)])


def _ast_nll(ast, x, y=None):
    r = _ast_resid(ast, x, y=y)
    return 0.5 * float(r @ r) - 0.5 * ast["n"] * C_AST


def _ast_elements(ast, P, e, phase, s, y=None):
    """Full astrometric summary at given nonlinear parameters."""
    r, c = _ast_profile(ast, P, e, phase, s, y=y)
    B, A, G, F = c[5], c[6], c[7], c[8]
    a0, inc, w, node = campbell_from_ti(A, B, F, G)
    plx = float(c[4])
    K = rv_k(a0, plx, P, e, inc)
    chi2 = float(r @ r)
    return dict(
        period=float(P),
        ecc=float(e),
        phase=float(phase),
        jitter_mas=float(s),
        coeff=c,
        parallax_mas=plx,
        a0_mas=a0,
        inclination_rad=inc,
        omega_rad=w,
        Omega_rad=node,
        K_pred_ms=K,
        chi2=chi2,
        nll=_ast_nll(ast, [P, e, phase, s], y=y),
        rms_mas=float(np.sqrt(np.mean((r * np.hypot(ast["err"], s)) ** 2))),
    )


def fit_astrometry(ast, n_seeds=10):
    """Multi-start eccentric fit to the astrometry alone (profiled jitter)."""
    t, th, pf, y, err = ast["t"], ast["theta"], ast["pf"], ast["y"], ast["err"]
    P_grid = np.geomspace(PERIOD_MIN, PERIOD_MAX, 96)
    e_grid = np.array([0.0, 0.2833333333333333, 0.5666666666666667, 0.85])
    ph_grid = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    w = 1.0 / err
    yw = y * w
    cands = []
    for P in P_grid:
        for e in e_grid:
            for ph in (0.0,) if e == 0.0 else ph_grid:
                A = design(t, th, pf, P, e, ph)
                Aw = A * w[:, None]
                c, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
                r = yw - Aw @ c
                cands.append((float(r @ r), float(P), float(e), float(ph)))
    cands.sort(key=lambda z: z[0])
    seeds = []
    for chi2, P, e, ph in cands:
        distinct = True
        for _, P2, e2, ph2 in seeds:
            dph = abs((ph - ph2 + np.pi) % (2.0 * np.pi) - np.pi)
            if abs(np.log(P / P2)) < 0.03 and abs(e - e2) < 0.18 and dph < 0.7:
                distinct = False
                break
        if distinct:
            seeds.append((chi2, P, e, ph))
        if len(seeds) >= n_seeds:
            break
    bounds = ([PERIOD_MIN, 0.0, -np.inf, 0.0], [PERIOD_MAX, ECC_MAX, np.inf, 1.0])
    best = None
    for _, P, e, ph in seeds:
        for s0 in (0.0, 0.02):
            res = least_squares(
                lambda x: _ast_resid(ast, x),
                [P, e, ph, s0],
                bounds=bounds,
                x_scale="jac",
                max_nfev=300,
            )
            nll = _ast_nll(ast, res.x)
            if best is None or nll < best[0]:
                best = (nll, res.x)
    out = _ast_elements(ast, *best[1])
    out["n_visits"] = ast["n"]
    # 5-parameter (no-orbit) null model for reference.
    A5 = design(t, th, pf)
    c5, chi5 = np.linalg.lstsq(A5 / err[:, None], y / err, rcond=None)[:2]
    r5 = (y - A5 @ c5) / err
    out["null_chi2"] = float(r5 @ r5)
    out["null_rms_mas"] = float(np.sqrt(np.mean((y - A5 @ c5) ** 2)))
    out["null_parallax_mas"] = float(c5[4])
    return out


# --------------------------------------------------------------------------
# RV-only fit
# --------------------------------------------------------------------------


def _rv_profile(rv, P, e, phase, w, s, K=None, mask=None, v=None):
    """Profile linear RV parameters (K and per-instrument offsets) at fixed shape."""
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    if v is None:
        v = rv["v"]
    t = rv["t"][mask]
    vv = v[mask]
    err = rv["err"][mask]
    inst = rv["inst"][mask]
    sig = np.hypot(err, s)
    g = rv_shape(t, P, e, phase, w)
    insts = sorted(set(inst.tolist()))
    cols = [(inst == k).astype(np.float64) for k in insts]
    if K is None:
        A = np.column_stack([g] + cols)
        Aw = A / sig[:, None]
        vw = vv / sig
        c, *_ = np.linalg.lstsq(Aw, vw, rcond=None)
        r = vw - Aw @ c
        return r, c, insts
    A = np.column_stack(cols)
    Aw = A / sig[:, None]
    vw = (vv - K * g) / sig
    c, *_ = np.linalg.lstsq(Aw, vw, rcond=None)
    r = vw - Aw @ c
    return r, c, insts


def _rv_resid(rv, x, mask=None, v=None):
    P, e, phase, w, s = x
    r, _, _ = _rv_profile(rv, P, e, phase, w, s, mask=mask, v=v)
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    sig = np.hypot(rv["err"][mask], s)
    return np.concatenate([r, np.sqrt(np.log(sig**2) + C_RV)])


def _rv_nll(rv, x, mask=None, v=None):
    r = _rv_resid(rv, x, mask=mask, v=v)
    n = int(np.sum(mask)) if mask is not None else rv["n"]
    return 0.5 * float(r @ r) - 0.5 * n * C_RV


def _rv_summary(rv, x, mask=None, v=None):
    P, e, phase, w, s = x
    r, c, insts = _rv_profile(rv, P, e, phase, w, s, mask=mask, v=v)
    K = float(c[0])
    w = float(w)
    if K < 0.0:
        K = -K
        w = float((w + np.pi) % (2.0 * np.pi))
    w = float(w % (2.0 * np.pi))
    offsets = {k: float(val) for k, val in zip(insts, c[1:])}
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    sig = np.hypot(rv["err"][mask], s)
    chi2 = float(r @ r)
    n = int(np.sum(mask))
    return dict(
        period=float(P),
        ecc=float(e),
        phase=float(phase),
        omega_rad=w,
        K_ms=K,
        jitter_ms=float(s),
        offsets_rel_ms=offsets,
        chi2=chi2,
        nll=_rv_nll(rv, x, mask=mask, v=v),
        rms_ms=float(np.sqrt(np.mean((r * sig) ** 2))),
        n_rv=n,
    )


def fit_rv(rv, mask=None, n_seeds=12):
    """Multi-start eccentric RV fit with per-instrument offsets and jitter."""
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    t = rv["t"][mask]
    v = rv["v"][mask]
    err = rv["err"][mask]
    inst = rv["inst"][mask]
    v_ref = float(np.median(v))
    vv = rv["v"] - v_ref  # full length; masked inside _rv_profile
    vvm = vv[mask]
    insts = sorted(set(inst.tolist()))
    cols = [(inst == k).astype(np.float64) for k in insts]
    P_grid = np.geomspace(PERIOD_MIN, PERIOD_MAX, 80)
    e_grid = np.array([0.0, 0.25, 0.5, 0.75])
    ph_grid = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    w_grid = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    wgt = 1.0 / err
    cands = []
    for P in P_grid:
        for e in e_grid:
            for ph in (0.0,) if e == 0.0 else ph_grid:
                for w in (0.0,) if e == 0.0 else w_grid:
                    g = rv_shape(t, P, e, ph, w)
                    A = np.column_stack([g] + cols)
                    Aw = A * wgt[:, None]
                    c, *_ = np.linalg.lstsq(Aw, vvm * wgt, rcond=None)
                    r = vvm * wgt - Aw @ c
                    cands.append((float(r @ r), float(P), float(e), float(ph), float(w)))
    cands.sort(key=lambda z: z[0])
    seeds = []
    for chi2, P, e, ph, w in cands:
        distinct = True
        for _, P2, e2, ph2, w2 in seeds:
            dph = abs((ph - ph2 + np.pi) % (2.0 * np.pi) - np.pi)
            dw = abs((w - w2 + np.pi) % (2.0 * np.pi) - np.pi)
            if abs(np.log(P / P2)) < 0.03 and abs(e - e2) < 0.2 and dph < 0.8 and dw < 0.8:
                distinct = False
                break
        if distinct:
            seeds.append((chi2, P, e, ph, w))
        if len(seeds) >= n_seeds:
            break
    bounds = (
        [PERIOD_MIN, 0.0, -np.inf, -np.inf, 0.0],
        [PERIOD_MAX, ECC_MAX, np.inf, np.inf, 200.0],
    )
    best = None
    for _, P, e, ph, w in seeds:
        for s0 in (0.0, 5.0):
            res = least_squares(
                lambda x: _rv_resid(rv, x, mask=mask, v=vv),
                [P, e, ph, w, s0],
                bounds=bounds,
                x_scale="jac",
                max_nfev=300,
            )
            nll = _rv_nll(rv, res.x, mask=mask, v=vv)
            if best is None or nll < best[0]:
                best = (nll, res.x)
    out = _rv_summary(rv, best[1], mask=mask, v=vv)
    out["v_ref_ms"] = v_ref
    out["offsets_ms"] = {k: v_ref + val for k, val in out["offsets_rel_ms"].items()}
    # Constant (per-instrument mean) null model.
    vm = vv[mask]
    const = np.zeros_like(vm)
    for k in insts:
        m = inst == k
        const[m] = np.sum(vm[m] / err[m] ** 2) / np.sum(1.0 / err[m] ** 2)
    out["rms_constant_ms"] = float(np.sqrt(np.mean((vm - const) ** 2)))
    out["n_published"] = int(np.sum(rv["published"] & mask))
    return out


# --------------------------------------------------------------------------
# Joint fit (shared P, e, phase, w and physically linked geometry)
# --------------------------------------------------------------------------


def _joint_profile(ast, rv, x, mask=None, y=None, v=None):
    """Profile linear nuisance parameters and return residuals + pieces."""
    P, e, phase, a0, inc, w, node, sa, sr = x
    A, B, F, G = ti_constants(a0, inc, w, node)
    ra, ca = _ast_profile(ast, P, e, phase, sa, ti=(A, B, F, G), y=y)
    plx = float(ca[4])
    K = rv_k(a0, plx, P, e, inc)
    rr, cr, insts = _rv_profile(rv, P, e, phase, w, sr, K=K, mask=mask, v=v)
    return ra, ca, rr, cr, insts, plx, K


def _joint_resid(ast, rv, x, mask=None, y=None, v=None):
    P, e, phase, a0, inc, w, node, sa, sr = x
    ra, ca, rr, cr, insts, plx, K = _joint_profile(ast, rv, x, mask=mask, y=y, v=v)
    siga = np.hypot(ast["err"], sa)
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    sigr = np.hypot(rv["err"][mask], sr)
    return np.concatenate(
        [ra, np.sqrt(np.log(siga**2) + C_AST), rr, np.sqrt(np.log(sigr**2) + C_RV)]
    )


def _joint_nll(ast, rv, x, mask=None, y=None, v=None):
    r = _joint_resid(ast, rv, x, mask=mask, y=y, v=v)
    return 0.5 * float(r @ r) - 0.5 * (
        ast["n"] * C_AST + (int(np.sum(mask)) if mask is not None else rv["n"]) * C_RV
    )


def _joint_summary(ast, rv, x, mask=None, y=None, v=None, v_ref=0.0):
    P, e, phase, a0, inc, w, node, sa, sr = x
    ra, ca, rr, cr, insts, plx, K = _joint_profile(ast, rv, x, mask=mask, y=y, v=v)
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    siga = np.hypot(ast["err"], sa)
    sigr = np.hypot(rv["err"][mask], sr)
    mass = companion_mass_mjup(a0, plx, P)
    return dict(
        period=float(P),
        ecc=float(e),
        phase=float(phase),
        a0_mas=float(a0),
        inclination_rad=float(inc),
        omega_rad=float(w % (2.0 * np.pi)),
        Omega_rad=float(node % (2.0 * np.pi)),
        parallax_mas=float(plx),
        K_ms=float(K),
        jitter_ast_mas=float(sa),
        jitter_rv_ms=float(sr),
        mass_mjup=float(mass),
        chi2_ast=float(ra @ ra),
        chi2_rv=float(rr @ rr),
        rms_ast_mas=float(np.sqrt(np.mean((ra * siga) ** 2))),
        rms_rv_ms=float(np.sqrt(np.mean((rr * sigr) ** 2))),
        offsets_ms={k: float(v_ref + val) for k, val in zip(insts, cr)},
        nll=_joint_nll(ast, rv, x, mask=mask, y=y, v=v),
        n_visits=ast["n"],
        n_rv=int(np.sum(mask)),
    )


def fit_joint(ast, rv, ast_fit=None, rv_fit=None, mask=None, coarse_grid=True):
    """Multi-start joint fit: shared P, e, phase, w; K linked to a0, i, plx."""
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    if ast_fit is None:
        ast_fit = fit_astrometry(ast)
    if rv_fit is None:
        rv_fit = fit_rv(rv, mask=mask)
    v_ref = rv_fit["v_ref_ms"]
    vv = rv["v"] - v_ref
    bounds = (
        [PERIOD_MIN, 0.0, -np.inf, 0.001, 0.01, -np.inf, -np.inf, 0.0, 0.0],
        [PERIOD_MAX, ECC_MAX, np.inf, 5.0, np.pi - 0.01, np.inf, np.inf, 1.0, 200.0],
    )

    def refine(x0, max_nfev=300):
        res = least_squares(
            lambda x: _joint_resid(ast, rv, x, mask=mask, v=vv),
            x0,
            bounds=bounds,
            x_scale="jac",
            max_nfev=max_nfev,
        )
        return _joint_nll(ast, rv, res.x, mask=mask, v=vv), res.x

    seeds = []
    # 1) Astrometry-only solution, both (w, node) branches.
    for dw in (0.0, np.pi):
        seeds.append(
            [
                ast_fit["period"],
                ast_fit["ecc"],
                ast_fit["phase"],
                ast_fit["a0_mas"],
                ast_fit["inclination_rad"],
                ast_fit["omega_rad"] + dw,
                ast_fit["Omega_rad"] + dw,
                0.015,
                12.0,
            ]
        )
    # 2) RV solution with a0 set by K and inclination from astrometry / 90 deg.
    for inc0 in (ast_fit["inclination_rad"], np.pi / 2.0, np.radians(60.0), np.radians(120.0)):
        for dw in (0.0, np.pi):
            w0 = rv_fit["omega_rad"] + dw
            plx0 = ast_fit["parallax_mas"]
            a0_0 = (
                rv_fit["K_ms"]
                * rv_fit["period"]
                * DAY_S
                * np.sqrt(1.0 - rv_fit["ecc"] ** 2)
                / (2.0 * np.pi * AU_M)
                * plx0
                / np.sin(inc0)
            )
            seeds.append(
                [
                    rv_fit["period"],
                    rv_fit["ecc"],
                    rv_fit["phase"],
                    a0_0,
                    inc0,
                    w0,
                    ast_fit["Omega_rad"] + dw,
                    0.015,
                    12.0,
                ]
            )
    # 3) Small coarse grid with inc = 90 deg and a0 from K = 160 m/s, then
    #    refine the best distinct grid solutions.  (A much larger 3024-point
    #    grid was run during development and found no better joint mode.)
    grid = []
    if coarse_grid:
        for P in (980.0, 1020.0):
            for e in (0.40, 0.60):
                for ph in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False):
                    for w in np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False):
                        a0_0 = (
                            160.0
                            * P
                            * DAY_S
                            * np.sqrt(1.0 - e * e)
                            / (2.0 * np.pi * AU_M)
                            * ast_fit["parallax_mas"]
                        )
                        x0 = [P, e, ph, a0_0, np.pi / 2.0, w, 0.3, 0.02, 15.0]
                        try:
                            nll, x = refine(x0, max_nfev=80)
                        except Exception:
                            continue
                        grid.append((nll, x))
    grid.sort(key=lambda z: z[0])
    picked = []
    for nll, x in grid:
        key = (
            round(x[0] / 10.0),
            round(x[1], 1),
            round(x[2], 1),
            round(np.degrees(x[4]) / 10.0),
            round(np.degrees(x[5]) / 10.0),
        )
        if key in picked:
            continue
        picked.append(key)
        seeds.append(list(x))
        if len(picked) >= 4:
            break

    best = None
    for x0 in seeds:
        for sa0, sr0 in ((0.015, 12.0), (0.0, 0.0)):
            x0 = list(x0)
            x0[7], x0[8] = sa0, sr0
            try:
                nll, x = refine(x0)
            except Exception:
                continue
            if best is None or nll < best[0]:
                best = (nll, x)
    out = _joint_summary(ast, rv, best[1], mask=mask, v=vv, v_ref=v_ref)
    out["v_ref_ms"] = v_ref
    return out


# --------------------------------------------------------------------------
# Key test: astrometry-only prediction vs real RVs
# --------------------------------------------------------------------------


def _offset_rms(t, v, err, inst, pred):
    """RMS after subtracting one weighted-mean constant per instrument."""
    resid = v - pred
    off = {}
    for k in sorted(set(inst.tolist())):
        m = inst == k
        w = 1.0 / err[m] ** 2
        off[k] = float(np.sum(resid[m] * w) / np.sum(w))
        resid[m] -= off[k]
    return float(np.sqrt(np.mean(resid**2))), off


def rv_prediction_test(ast_fit, rv, mask=None):
    """Compare the astrometry-only RV prediction with real RVs.

    Only per-instrument offsets and the overall sign (the astrometric
    (w, node) -> (w+pi, node+pi) ambiguity) are allowed.  A phase-free
    variant shifts the predicted curve by a constant phase.
    """
    if mask is None:
        mask = np.ones(rv["n"], dtype=bool)
    t = rv["t"][mask]
    v = rv["v"][mask]
    err = rv["err"][mask]
    inst = rv["inst"][mask]
    P, e, ph, w = (ast_fit["period"], ast_fit["ecc"], ast_fit["phase"], ast_fit["omega_rad"])
    K = ast_fit["K_pred_ms"]
    # Constant model: one weighted mean per instrument.
    const = np.zeros_like(v)
    for k in sorted(set(inst.tolist())):
        m = inst == k
        wt = 1.0 / err[m] ** 2
        const[m] = np.sum(v[m] * wt) / np.sum(wt)
    rms_const = float(np.sqrt(np.mean((v - const) ** 2)))
    out = dict(rms_constant=rms_const, n=int(np.sum(mask)), signs={})
    for sign in (1, -1):
        g = rv_shape(t, P, e, ph, w)
        pred = sign * K * g
        rms, off = _offset_rms(t, v, err, inst, pred)

        # Phase-free shape test: shift phase, refit offsets only.
        def rms_at(dphi):
            gp = rv_shape(t, P, e, ph + dphi, w)
            return _offset_rms(t, v, err, inst, sign * K * gp)[0]

        res = minimize_scalar(rms_at, bounds=(-np.pi, np.pi), method="bounded")
        # Best K with the astrometric shape and phase fixed (linear K + offsets).
        A = np.column_stack([g] + [(inst == k).astype(float) for k in sorted(set(inst.tolist()))])
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        rms_k = float(np.sqrt(np.mean((v - A @ c) ** 2)))
        out["signs"][int(sign)] = dict(
            rms=rms,
            offsets=off,
            rms_phasefree=float(res.fun),
            phase_shift_rad=float(res.x),
            phase_shift_days=float(res.x / (2.0 * np.pi) * P),
            K_best_ms=float(c[0]),
            rms_K_best=rms_k,
        )
    best_sign = 1 if out["signs"][1]["rms"] <= out["signs"][-1]["rms"] else -1
    out["best_sign"] = best_sign
    out["rms"] = out["signs"][best_sign]["rms"]
    out["rms_phasefree"] = out["signs"][best_sign]["rms_phasefree"]
    out["phase_shift_rad"] = out["signs"][best_sign]["phase_shift_rad"]
    out["phase_shift_days"] = out["signs"][best_sign]["phase_shift_days"]
    out["K_best_ms"] = out["signs"][best_sign]["K_best_ms"]
    out["rms_K_best"] = out["signs"][best_sign]["rms_K_best"]
    return out


# --------------------------------------------------------------------------
# Bootstraps
# --------------------------------------------------------------------------


def bootstrap_astrometry(ast, ast_fit, rv, n_boot=200, seed=81040):
    """Residual bootstrap of the astrometry-only fit; phase at RV epochs."""
    rng = np.random.default_rng(seed)
    P0, e0, ph0, s0 = (ast_fit["period"], ast_fit["ecc"], ast_fit["phase"], ast_fit["jitter_mas"])
    r, _ = _ast_profile(ast, P0, e0, ph0, s0)
    sig = np.hypot(ast["err"], s0)
    model = ast["y"] - r * sig
    resid = ast["y"] - model
    bounds = ([PERIOD_MIN, 0.0, -np.inf, 0.0], [PERIOD_MAX, ECC_MAX, np.inf, 1.0])
    x0 = np.array([P0, e0, ph0, s0])
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, ast["n"], ast["n"])
        ystar = model + resid[idx]
        res = least_squares(
            lambda x: _ast_resid(ast, x, y=ystar), x0, bounds=bounds, x_scale="jac", max_nfev=200
        )
        el = _ast_elements(ast, *res.x, y=ystar)
        rows.append(
            [
                el["period"],
                el["ecc"],
                el["phase"],
                el["a0_mas"],
                el["inclination_rad"],
                el["omega_rad"],
                el["K_pred_ms"],
                el["parallax_mas"],
            ]
        )
    arr = np.array(rows)
    t_pub = float(np.mean(rv["t"][rv["published"]]))
    t_soph = (
        float(np.mean(rv["t"][rv["inst"] == "SOPHIE"])) if np.any(rv["inst"] == "SOPHIE") else None
    )
    phase = {}
    for name, tt in (("published_mean_epoch", t_pub), ("sophie_mean_epoch", t_soph)):
        if tt is None:
            continue
        base = ph0 + 2.0 * np.pi * tt / P0
        d = arr[:, 2] + 2.0 * np.pi * tt / arr[:, 0] - base
        d = (d + np.pi) % (2.0 * np.pi) - np.pi
        phase[name] = dict(
            t_days=tt,
            sigma_rad=float(np.std(d, ddof=1)),
            p16_rad=float(np.percentile(d, 16)),
            p50_rad=float(np.percentile(d, 50)),
            p84_rad=float(np.percentile(d, 84)),
            analytic_rad=float(2.0 * np.pi * abs(tt) * np.std(arr[:, 0], ddof=1) / P0**2),
        )

    def q(a, lo=16, hi=84):
        return [
            float(np.percentile(a, lo)),
            float(np.percentile(a, 50)),
            float(np.percentile(a, hi)),
        ]

    return dict(
        n_boot=n_boot,
        seed=seed,
        period=q(arr[:, 0]),
        ecc=q(arr[:, 1]),
        phase=q(arr[:, 2]),
        a0_mas=q(arr[:, 3]),
        inclination_deg=[float(np.degrees(x)) for x in q(arr[:, 4])],
        omega_deg=[float(np.degrees(x)) for x in q(arr[:, 5])],
        K_pred_ms=q(arr[:, 6]),
        parallax_mas=q(arr[:, 7]),
        phase_at_rv_epoch=phase,
    )


def bootstrap_joint(
    ast, rv, joint_fit, n_boot=300, seed=81041, host_mass=HOST_MASS, host_mass_err=HOST_MASS_ERR
):
    """Residual bootstrap of the joint fit; mass interval incl. host-mass scatter."""
    rng = np.random.default_rng(seed)
    x0 = np.array(
        [
            joint_fit["period"],
            joint_fit["ecc"],
            joint_fit["phase"],
            joint_fit["a0_mas"],
            joint_fit["inclination_rad"],
            joint_fit["omega_rad"],
            joint_fit["Omega_rad"],
            joint_fit["jitter_ast_mas"],
            joint_fit["jitter_rv_ms"],
        ]
    )
    v_ref = joint_fit["v_ref_ms"]
    vv = rv["v"] - v_ref
    ra, ca, rr, cr, insts, plx, K = _joint_profile(ast, rv, x0, v=vv)
    siga = np.hypot(ast["err"], x0[7])
    sigr = np.hypot(rv["err"], x0[8])
    model_ast = ast["y"] - ra * siga
    resid_ast = ast["y"] - model_ast
    model_rv = vv - rr * sigr
    resid_rv = vv - model_rv
    bounds = (
        [PERIOD_MIN, 0.0, -np.inf, 0.001, 0.01, -np.inf, -np.inf, 0.0, 0.0],
        [PERIOD_MAX, ECC_MAX, np.inf, 5.0, np.pi - 0.01, np.inf, np.inf, 1.0, 200.0],
    )
    rows = []
    for _ in range(n_boot):
        ia = rng.integers(0, ast["n"], ast["n"])
        ir = rng.integers(0, rv["n"], rv["n"])
        ystar = model_ast + resid_ast[ia]
        vstar = model_rv + resid_rv[ir]
        res = least_squares(
            lambda x: _joint_resid(ast, rv, x, y=ystar, v=vstar),
            x0,
            bounds=bounds,
            x_scale="jac",
            max_nfev=250,
        )
        x = res.x
        A, B, F, G = ti_constants(x[3], x[4], x[5], x[6])
        _, c5 = _ast_profile(ast, x[0], x[1], x[2], x[7], ti=(A, B, F, G), y=ystar)
        plx_b = float(c5[4])
        K_b = rv_k(x[3], plx_b, x[0], x[1], x[4])
        m_stat = companion_mass_mjup(x[3], plx_b, x[0], m_star=host_mass)
        m_star_draw = float(np.clip(rng.normal(host_mass, host_mass_err), 0.5, 1.5))
        m_host = companion_mass_mjup(x[3], plx_b, x[0], m_star=m_star_draw)
        rows.append([x[0], x[1], x[3], np.degrees(x[4]), K_b, plx_b, m_stat, m_host, x[7], x[8]])
    arr = np.array(rows)

    def q(a, lo=16, hi=84):
        return [
            float(np.percentile(a, lo)),
            float(np.percentile(a, 50)),
            float(np.percentile(a, hi)),
        ]

    return dict(
        n_boot=n_boot,
        seed=seed,
        period=q(arr[:, 0]),
        ecc=q(arr[:, 1]),
        a0_mas=q(arr[:, 2]),
        inclination_deg=q(arr[:, 3]),
        K_ms=q(arr[:, 4]),
        parallax_mas=q(arr[:, 5]),
        mass_stat_mjup=q(arr[:, 6]),
        mass_mjup=q(arr[:, 7]),
        jitter_ast_mas=q(arr[:, 8]),
        jitter_rv_ms=q(arr[:, 9]),
    )


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _round(x, nd=4):
    return float(np.round(float(x), nd))


def build_report(
    ast,
    rv,
    ast_fit,
    rv_fit,
    joint_fit,
    pred_all,
    pred_pub,
    boot_ast,
    boot_joint,
    rv_fit_pub=None,
    pred_pub_only=None,
):
    """Assemble the JSON written to web/joint_data.js."""
    # Offset-subtracted RVs: subtract the RV-only fit's absolute offsets.
    v_sub = np.array([rv["v"][i] - rv_fit["offsets_ms"][rv["inst"][i]] for i in range(rv["n"])])
    rv_json = [
        dict(
            t=_round(rv["t"][i], 4),
            v=_round(v_sub[i], 3),
            e=_round(rv["err"][i], 3),
            inst=str(rv["inst"][i]),
        )
        for i in range(rv["n"])
    ]

    # Curves on the RV span, on the same zero point as the offset-subtracted RVs.
    t_grid = np.linspace(float(rv["t"].min()), float(rv["t"].max()), 300)
    wgt = 1.0 / rv["err"] ** 2
    g_joint = rv_shape(
        t_grid, joint_fit["period"], joint_fit["ecc"], joint_fit["phase"], joint_fit["omega_rad"]
    )
    g_ast = rv_shape(
        t_grid, ast_fit["period"], ast_fit["ecc"], ast_fit["phase"], ast_fit["omega_rad"]
    )
    sign = pred_all["best_sign"]
    g_joint_rv = rv_shape(
        rv["t"], joint_fit["period"], joint_fit["ecc"], joint_fit["phase"], joint_fit["omega_rad"]
    )
    g_ast_rv = rv_shape(
        rv["t"], ast_fit["period"], ast_fit["ecc"], ast_fit["phase"], ast_fit["omega_rad"]
    )
    c_joint = float(np.sum(wgt * (v_sub - joint_fit["K_ms"] * g_joint_rv)) / np.sum(wgt))
    c_ast = float(np.sum(wgt * (v_sub - sign * ast_fit["K_pred_ms"] * g_ast_rv)) / np.sum(wgt))
    curve_joint = [
        [_round(t_grid[i], 3), _round(joint_fit["K_ms"] * g_joint[i] + c_joint, 3)]
        for i in range(len(t_grid))
    ]
    curve_ast = [
        [_round(t_grid[i], 3), _round(sign * ast_fit["K_pred_ms"] * g_ast[i] + c_ast, 3)]
        for i in range(len(t_grid))
    ]

    def deg(x):
        return float(np.degrees(x))

    ast_summary = dict(
        period=_round(ast_fit["period"], 3),
        ecc=_round(ast_fit["ecc"], 4),
        phase_rad=_round(ast_fit["phase"], 4),
        jitter_mas=_round(ast_fit["jitter_mas"], 4),
        parallax_mas=_round(ast_fit["parallax_mas"], 4),
        a0_mas=_round(ast_fit["a0_mas"], 4),
        inclination_deg=_round(deg(ast_fit["inclination_rad"]), 2),
        omega_deg=_round(deg(ast_fit["omega_rad"]), 2),
        Omega_deg=_round(deg(ast_fit["Omega_rad"]), 2),
        K_pred_ms=_round(ast_fit["K_pred_ms"], 2),
        chi2=_round(ast_fit["chi2"], 2),
        nll=_round(ast_fit["nll"], 2),
        rms_mas=_round(ast_fit["rms_mas"], 4),
        null_chi2=_round(ast_fit["null_chi2"], 2),
        null_rms_mas=_round(ast_fit["null_rms_mas"], 4),
        null_parallax_mas=_round(ast_fit["null_parallax_mas"], 4),
        n_visits=ast_fit["n_visits"],
        bootstrap=dict(
            period=boot_ast["period"],
            ecc=boot_ast["ecc"],
            phase_rad=boot_ast["phase"],
            a0_mas=boot_ast["a0_mas"],
            inclination_deg=boot_ast["inclination_deg"],
            omega_deg=boot_ast["omega_deg"],
            K_pred_ms=boot_ast["K_pred_ms"],
            phase_at_rv_epoch=boot_ast["phase_at_rv_epoch"],
        ),
    )

    rv_summary = dict(
        period=_round(rv_fit["period"], 3),
        ecc=_round(rv_fit["ecc"], 4),
        phase_rad=_round(rv_fit["phase"], 4),
        omega_deg=_round(deg(rv_fit["omega_rad"]), 2),
        K_ms=_round(rv_fit["K_ms"], 2),
        jitter_ms=_round(rv_fit["jitter_ms"], 2),
        offsets_ms={k: _round(v, 2) for k, v in rv_fit["offsets_ms"].items()},
        chi2=_round(rv_fit["chi2"], 2),
        nll=_round(rv_fit["nll"], 2),
        rms_ms=_round(rv_fit["rms_ms"], 2),
        rms_constant_ms=_round(rv_fit["rms_constant_ms"], 2),
        n_rv=rv_fit["n_rv"],
        n_published=rv_fit["n_published"],
    )
    if rv_fit_pub is not None:
        rv_summary["published_only"] = dict(
            period=_round(rv_fit_pub["period"], 3),
            ecc=_round(rv_fit_pub["ecc"], 4),
            phase_rad=_round(rv_fit_pub["phase"], 4),
            omega_deg=_round(deg(rv_fit_pub["omega_rad"]), 2),
            K_ms=_round(rv_fit_pub["K_ms"], 2),
            jitter_ms=_round(rv_fit_pub["jitter_ms"], 2),
            offsets_ms={k: _round(v, 2) for k, v in rv_fit_pub["offsets_ms"].items()},
            rms_ms=_round(rv_fit_pub["rms_ms"], 2),
            rms_constant_ms=_round(rv_fit_pub["rms_constant_ms"], 2),
            n_rv=rv_fit_pub["n_rv"],
        )

    joint_summary = dict(
        period=_round(joint_fit["period"], 3),
        ecc=_round(joint_fit["ecc"], 4),
        phase_rad=_round(joint_fit["phase"], 4),
        K=_round(joint_fit["K_ms"], 2),
        inclination=_round(deg(joint_fit["inclination_rad"]), 2),
        mass_mjup=_round(joint_fit["mass_mjup"], 3),
        mass_lo=_round(boot_joint["mass_mjup"][0], 3),
        mass_hi=_round(boot_joint["mass_mjup"][2], 3),
        mass_stat_lo=_round(boot_joint["mass_stat_mjup"][0], 3),
        mass_stat_hi=_round(boot_joint["mass_stat_mjup"][2], 3),
        a0_mas=_round(joint_fit["a0_mas"], 4),
        omega_deg=_round(deg(joint_fit["omega_rad"]), 2),
        Omega_deg=_round(deg(joint_fit["Omega_rad"]), 2),
        parallax_mas=_round(joint_fit["parallax_mas"], 4),
        jitter_ast_mas=_round(joint_fit["jitter_ast_mas"], 4),
        jitter_rv_ms=_round(joint_fit["jitter_rv_ms"], 2),
        chi2_ast=_round(joint_fit["chi2_ast"], 2),
        chi2_rv=_round(joint_fit["chi2_rv"], 2),
        rms_ast_mas=_round(joint_fit["rms_ast_mas"], 4),
        rms_rv_ms=_round(joint_fit["rms_rv_ms"], 2),
        nll=_round(joint_fit["nll"], 2),
        delta_nll_vs_separate=_round(joint_fit["nll"] - ast_fit["nll"] - rv_fit["nll"], 2),
        host_mass_msun=HOST_MASS,
        host_mass_err_msun=HOST_MASS_ERR,
        bootstrap=dict(
            period=boot_joint["period"],
            ecc=boot_joint["ecc"],
            a0_mas=boot_joint["a0_mas"],
            inclination_deg=boot_joint["inclination_deg"],
            K_ms=boot_joint["K_ms"],
            mass_stat_mjup=boot_joint["mass_stat_mjup"],
            mass_mjup=boot_joint["mass_mjup"],
        ),
    )

    rms = dict(
        rv_vs_constant_all=_round(pred_all["rms_constant"], 2),
        rv_vs_constant_published=_round(pred_pub["rms_constant"], 2),
        ast_pred_all=_round(pred_all["rms"], 2),
        ast_pred_published=_round(pred_pub["rms"], 2),
        ast_pred_phasefree_all=_round(pred_all["rms_phasefree"], 2),
        ast_pred_phasefree_published=_round(pred_pub["rms_phasefree"], 2),
        ast_pred_phase_shift_rad=_round(pred_all["phase_shift_rad"], 3),
        ast_pred_phase_shift_days=_round(pred_all["phase_shift_days"], 1),
        ast_pred_K_best_ms=_round(pred_all["K_best_ms"], 2),
        ast_pred_rms_K_best=_round(pred_all["rms_K_best"], 2),
        ast_pred_sign=int(pred_all["best_sign"]),
        rv_fit_all=_round(rv_fit["rms_ms"], 2),
        rv_fit_published=_round(rv_fit_pub["rms_ms"], 2) if rv_fit_pub is not None else None,
        joint_ast=_round(joint_fit["rms_ast_mas"], 4),
        joint_rv=_round(joint_fit["rms_rv_ms"], 2),
        ast_null=_round(ast_fit["null_rms_mas"], 4),
    )

    notes = [
        "Astrometry: 58 Gaia DR4 visits. Velocities: 26 from Sozzetti et al. (2006) and 8 public "
        "SOPHIE pipeline values from DACE. Each instrument has its own velocity offset.",
        f"Position only: P = {ast_fit['period']:.0f} d, e = {ast_fit['ecc']:.2f}, "
        f"K = {ast_fit['K_pred_ms']:.0f} m/s "
        f"(68% interval {boot_ast['K_pred_ms'][0]:.0f} to {boot_ast['K_pred_ms'][2]:.0f}).",
        f"Velocity only: P = {rv_fit['period']:.0f} d, e = {rv_fit['ecc']:.2f}, "
        f"K = {rv_fit['K_ms']:.0f} m/s, with {rv_fit['jitter_ms']:.0f} m/s of extra noise.",
        f"The position-only orbit leaves an RMS of {pred_all['rms']:.0f} m/s in the velocities, "
        f"compared with {pred_all['rms_constant']:.0f} m/s for a constant. A shift of "
        f"{abs(pred_all['phase_shift_days']):.0f} days reduces it to "
        f"{pred_all['rms_phasefree']:.0f} m/s.",
        "Astrometry alone does not give the sign of the velocity curve. The sign that fits the "
        "velocities better is shown.",
        "The companion mass assumes a dark companion and a host mass of 0.96 +/- 0.04 solar "
        "masses (Sozzetti et al. 2006). Its 68% interval includes the host-mass uncertainty.",
        "Sozzetti et al. (2006) give P = 1001.7 +/- 7.0 d, e = 0.526 +/- 0.042 and "
        "K = 168 +/- 9 m/s.",
    ]

    sources = [
        dict(
            name="Sozzetti et al. 2006, A&A 449, 417 (ADS)",
            url="https://ui.adsabs.harvard.edu/abs/2006A&A...449..417S/abstract",
        ),
        dict(
            name="Sozzetti et al. 2006, arXiv:astro-ph/0511679 (Table 1 RVs)",
            url="https://arxiv.org/abs/astro-ph/0511679",
        ),
        dict(name="DACE public spectroscopy API, HD 81040 radial velocities", url=RV_URL),
        dict(name="Gaia DR4 data server, epoch astrometry (HD 81040)", url=AST_URL),
        dict(name="Gaia DR4 data server, epoch photometry (HD 81040)", url=PHOT_URL),
        dict(
            name="NASA Exoplanet Archive, HD 81040 b default parameters",
            url="https://exoplanetarchive.ipac.caltech.edu/overview/HD%2081040",
        ),
        dict(
            name="Gaia DR3 source 637329067477530368 (parallax 29.063 +/- 0.041 mas)",
            url="https://gea.esac.esa.int/archive/",
        ),
        dict(
            name="DACE web interface (radial velocities)",
            url="https://dace.unige.ch/radialVelocities/?pattern=HD81040",
        ),
    ]

    return dict(
        rv=rv_json,
        astrometry=ast_summary,
        rv_fit=rv_summary,
        joint=joint_summary,
        curve_joint=curve_joint,
        curve_astrometry=curve_ast,
        rms=rms,
        notes=notes,
        sources=sources,
    )


def write_report(report, path=REPORT_PATH):
    text = (
        "const jointReport = " + json.dumps(report, allow_nan=False, separators=(",", ":")) + ";\n"
    )
    Path(path).write_text(text)
    return text


def run(n_boot_ast=200, n_boot_joint=300, verbose=True):
    """Run the full real-data analysis and return the report dict."""
    ast = load_astrometry()
    rv = load_rv()
    phot = load_photometry()
    ast_fit = fit_astrometry(ast)
    rv_fit = fit_rv(rv)
    pub_mask = rv["published"]
    rv_fit_pub = fit_rv(rv, mask=pub_mask)
    joint_fit = fit_joint(ast, rv, ast_fit=ast_fit, rv_fit=rv_fit)
    pred_all = rv_prediction_test(ast_fit, rv)
    pred_pub = rv_prediction_test(ast_fit, rv, mask=pub_mask)
    boot_ast = bootstrap_astrometry(ast, ast_fit, rv, n_boot=n_boot_ast)
    boot_joint = bootstrap_joint(ast, rv, joint_fit, n_boot=n_boot_joint)
    report = build_report(
        ast,
        rv,
        ast_fit,
        rv_fit,
        joint_fit,
        pred_all,
        pred_pub,
        boot_ast,
        boot_joint,
        rv_fit_pub=rv_fit_pub,
    )
    report["photometry_rows"] = len(phot)
    if verbose:
        print(
            "astrometry:",
            {
                k: report["astrometry"][k]
                for k in (
                    "period",
                    "ecc",
                    "a0_mas",
                    "inclination_deg",
                    "omega_deg",
                    "K_pred_ms",
                    "parallax_mas",
                    "jitter_mas",
                    "rms_mas",
                    "null_rms_mas",
                )
            },
        )
        print(
            "rv fit:",
            {
                k: report["rv_fit"][k]
                for k in (
                    "period",
                    "ecc",
                    "K_ms",
                    "omega_deg",
                    "jitter_ms",
                    "rms_ms",
                    "rms_constant_ms",
                )
            },
        )
        print(
            "joint:",
            {
                k: report["joint"][k]
                for k in (
                    "period",
                    "ecc",
                    "K",
                    "inclination",
                    "mass_mjup",
                    "mass_lo",
                    "mass_hi",
                    "a0_mas",
                    "omega_deg",
                    "parallax_mas",
                    "jitter_ast_mas",
                    "jitter_rv_ms",
                    "delta_nll_vs_separate",
                )
            },
        )
        print("rms:", report["rms"])
        print("phase at RV epoch:", report["astrometry"]["bootstrap"]["phase_at_rv_epoch"])
    return report


def main():
    report = run()
    write_report(report)
    print("wrote", REPORT_PATH)


if __name__ == "__main__":
    main()
