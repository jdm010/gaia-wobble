"""Simulate Gaia and spectroscopic data for a single star, a planet and a binary.

Public API
----------
``simulate(schedule, rng, background) -> dict``

``schedule`` has shape ``(5, N)`` with rows
``[time_days, scan_angle_rad, parallax_factor, y, sigma_mas]`` exactly as
returned by :func:`injections.schedules`.  The ``y`` row is ignored (it is
never read) and the input array is never modified.

``background`` is one of ``BACKGROUNDS = ('quiet', 'activity', 'instrument')``.
Each call returns one triplet for ``SYSTEMS = ('none', 'planet', 'twin')``
sharing a single realization of orbital parameters, astrometric nuisance and
mixed noise, brightness noise, radial-velocity noise, line-width noise, and
any selected background.  The returned dictionary contains

``y`` (3, N)
    Along-scan astrometry in mas: nuisance + ``mixed`` noise + background +
    orbital photocentre signal.
``mag`` (N,), ``mag_err`` (N,)
    Shared brightness deviation (mmag; positive means fainter) at the Gaia
    visits and its per-visit uncertainty.  Includes activity modulation when
    ``background='activity'``.
``rv_t`` (24,), ``rv`` (3, 24), ``rv_err`` (24,)
    Sorted spectral epochs (days), measured centroid RVs (m/s) and reported
    RV uncertainties (m/s).  The white RV jitter is added to the data but is
    not included in ``rv_err``.
``width`` (3, 24), ``width_err`` (24,)
    Measured line widths (m/s) and their uncertainties.
``signal`` (3, N), ``rv_signal`` (3, 24)
    Noiseless orbital astrometric signal (mas) and noiseless orbital centroid
    RV (m/s); row 0 (the null system) is identically zero.
``meta``
    Dictionary of plain floats: ``period`` (days), ``eccentricity``,
    ``planet_mass_mjup``, ``total_mass_msun``, ``distance_pc``,
    ``amplitude_mas`` (photocentre angular semimajor axis ``f_m a_rel / d``),
    ``cos_i``, ``k_ms`` (planet-reflex RV semi-amplitude, m/s),
    ``light_fraction`` (the twin secondary's flux fraction ``l = 0.5 - f_m``)
    and ``separation_kms_max`` (maximum line-of-sight velocity separation of
    the twin components over the orbit, km/s).

Physics
-------
The relative orbit comes from :func:`physics.orbit`.  With the sky rotation
``[east, north] = R(node) diag(1, cos i) R(omega) [X, Y]`` used by
:mod:`injections` and :mod:`twins`, the line-of-sight coordinate is
``z = a_rel sin(i) (sin(omega) X + cos(omega) Y)``, taken positive away from
the observer.  ``r_rel`` is the 3-D vector (east, north, z) and its projection
on the scan direction is ``east*sin(theta) + north*cos(theta)``.  RVs are the
analytic time derivative of ``z`` (1 AU/day = 1731456.837 m/s).

* Dark planet: companion mass fraction ``f_m = m_p / M``; the photocenter and
  its RV are the host star's reflex, ``-f_m * r_rel`` and ``-f_m * dz/dt``.
* Luminous twin: two equal stars of mass ``M/2`` on the same relative orbit,
  with secondary flux fraction ``l = 0.5 - f_m``.  Its photocenter is
  ``(1-l) r1 + l r2`` with ``r1 = -0.5 r_rel``, ``r2 = +0.5 r_rel`` (identical
  to the planet's to round-off because ``l - 0.5 = -f_m``).  Its centroid RV
  is ``(1-l) v1 + l v2`` with ``v1 = -0.5 dz/dt``, ``v2 = +0.5 dz/dt``,
  again equal to the planet's reflex RV (the first moment of a blended line
  is the derivative of the photocenter).  The larger line width, however,
  differs: ``width_twin^2 = sigma0^2 + l(1-l)(v1-v2)^2``, where the shared
  intrinsic width ``sigma0`` is uniform in 3000-6000 m/s and none/planet have
  width ``sigma0``.

Spectral epochs are 24 random times inside ``[t.min, t.max]`` restricted to a
200-day observing season every 365.25 days with a random season phase, sorted
and finite.

Backgrounds and noise
---------------------
``quiet`` adds nothing.  ``instrument`` adds
``impostors.mimic(schedule, rng, 'instrument')`` to ``y`` only; it has no
counterpart in brightness, RV, or width.  ``activity`` is a shared two-spot
latent model evaluated continuously in time at both Gaia and spectral epochs:
two spot groups rotate with slightly differential rotation (rotation period
log-uniform 5-100 d), sit at random latitudes on a randomly inclined star,
and slowly evolve in size on log-uniform 20-300 d lifetimes.  The same latent
state produces (i) a brightness dip ``+f*max(mu, 0)`` scaled to a peak-to-peak
3-40 mmag, (ii) a projected photocenter shift proportional to
``-f*mu*(x, y)`` with RMS 0.03-0.3 mas, (iii) an RV proportional to
``-f*mu*x_across_equator`` with RMS 3-60 m/s, and (iv) a line-width change
with RMS 10-150 m/s.  The activity photocentre RMS of 0.03-0.3 mas is a
stress assumption, much larger than expected for nearby dwarfs.

Astrometric nuisance and ``mixed`` noise are drawn by calling
``injections.inject(schedule, rng, False, 'mixed')`` once and using its ``y``
row.  Brightness errors are log-uniform 0.5-3 mmag per simulated star with a
small per-visit lognormal scatter.  RV errors are log-uniform 3-30 m/s per
star plus an unreported white jitter log-uniform 1-10 m/s.  Width errors are
log-uniform 50-3000 m/s per star, from a stabilised spectrograph to a coarse
one, so that line broadening is not always obvious.
"""

from __future__ import annotations

import math

import numpy as np

from gaia_wobble import impostors, injections
from gaia_wobble.physics import YEAR_DAYS, orbit

BACKGROUNDS = ("quiet", "activity", "instrument")
SYSTEMS = ("none", "planet", "twin")

MJUP_PER_MSUN = 1047.57
AU_DAY_TO_MS = 1731456.837
K_COEFF_MS = 28.4329
MAS_PER_ARCSEC = 1000.0
N_SPECTRA = 24
SEASON_DAYS = 200.0

PERIOD_RANGE = (120.0, 1500.0)
ECCENTRICITY_RANGE = (0.0, 0.80)
TOTAL_MASS_RANGE = (0.7, 1.3)
PLANET_MASS_RANGE = (1.0, 13.0)  # M_Jup
DISTANCE_RANGE = (10.0, 60.0)  # pc

MAG_ERR_RANGE = (0.5, 3.0)  # mmag
MAG_ERR_SCATTER = 0.05  # small lognormal scatter
RV_ERR_RANGE = (3.0, 30.0)  # m/s
RV_JITTER_RANGE = (1.0, 10.0)  # m/s, not included in rv_err
WIDTH_ERR_RANGE = (50.0, 3000.0)  # m/s
SIGMA0_RANGE = (3000.0, 6000.0)  # m/s

ACTIVITY_PERIOD_RANGE = (5.0, 100.0)  # days
ACTIVITY_LIFETIME_RANGE = (20.0, 300.0)  # days
ACTIVITY_DIFFERENTIAL_RANGE = (0.02, 0.12)
ACTIVITY_LATITUDE_DEG = 60.0
ACTIVITY_DEPTH_RANGE = (0.20, 0.65)
ACTIVITY_WEIGHT_RANGE = (0.25, 0.75)
ACTIVITY_MAG_PTP_RANGE = (3.0, 40.0)  # mmag
ACTIVITY_PC_RMS_RANGE = (0.03, 0.3)  # mas, illustrative stress assumption
ACTIVITY_RV_RMS_RANGE = (3.0, 60.0)  # m/s
ACTIVITY_WIDTH_RMS_RANGE = (10.0, 150.0)  # m/s


def _loguniform(rng, low, high):
    """Draw a scalar log-uniform variate on [low, high]."""
    return float(np.exp(rng.uniform(math.log(float(low)), math.log(float(high)))))


def _validate_schedule(schedule):
    """Return schedule as float64 (5, N); the y row may be arbitrary."""
    try:
        arr = np.asarray(schedule, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("schedule must be a numeric (5, n_visits) array") from exc
    if arr.ndim != 2 or arr.shape[0] != 5:
        raise ValueError("schedule must have shape (5, n_visits)")
    if arr.shape[1] == 0:
        raise ValueError("schedule must contain at least one visit")
    if not np.isfinite(arr[[0, 1, 2, 4]]).all():
        raise ValueError("schedule time, scan angle, parallax factor and sigma must be finite")
    return arr


def _seasonal_times(rng, t, n=N_SPECTRA):
    """Draw sorted random spectral epochs inside a 200-day yearly season."""
    tmin = float(np.min(t))
    tmax = float(np.max(t))
    if not tmax > tmin:
        return np.full(n, tmin, dtype=np.float64)

    phase = float(rng.uniform(0.0, YEAR_DAYS))
    k_lo = int(math.floor((tmin - phase) / YEAR_DAYS)) - 1
    k_hi = int(math.ceil((tmax - phase) / YEAR_DAYS)) + 1
    starts = []
    ends = []
    for k in range(k_lo, k_hi + 1):
        start = phase + k * YEAR_DAYS
        lo = max(tmin, start)
        hi = min(tmax, start + SEASON_DAYS)
        if hi > lo:
            starts.append(lo)
            ends.append(hi)
    if not starts:
        # A baseline shorter than a season can miss a randomly placed season
        # window; in that case the whole baseline fits in one 200-day season.
        starts = [tmin]
        ends = [tmax]
    lo = np.asarray(starts, dtype=np.float64)
    hi = np.asarray(ends, dtype=np.float64)
    lengths = hi - lo
    total = float(np.sum(lengths))
    if not total > 0.0:
        return np.linspace(tmin, tmax, n, dtype=np.float64)

    u = rng.uniform(0.0, total, size=n)
    cumulative = np.cumsum(lengths)
    index = np.searchsorted(cumulative, u, side="right")
    index = np.minimum(index, lengths.size - 1)
    previous = np.where(index > 0, cumulative[index - 1], 0.0)
    times = lo[index] + (u - previous)
    times = np.sort(np.clip(times, tmin, tmax))
    return np.asarray(times, dtype=np.float64)


def _draw_orbit(rng):
    """Draw the shared physical orbit and derived metadata."""
    period = _loguniform(rng, *PERIOD_RANGE)
    eccentricity = float(rng.uniform(*ECCENTRICITY_RANGE))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    node = float(rng.uniform(0.0, 2.0 * math.pi))
    omega = float(rng.uniform(0.0, 2.0 * math.pi))
    cos_i = float(rng.uniform(-1.0, 1.0))
    total_mass = float(rng.uniform(*TOTAL_MASS_RANGE))
    planet_mass_mjup = _loguniform(rng, *PLANET_MASS_RANGE)
    distance_pc = _loguniform(rng, *DISTANCE_RANGE)

    f_m = planet_mass_mjup / (MJUP_PER_MSUN * total_mass)
    a_rel_au = (total_mass * (period / YEAR_DAYS) ** 2) ** (1.0 / 3.0)
    sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))
    amplitude_mas = f_m * a_rel_au / distance_pc * MAS_PER_ARCSEC
    k_ms = (
        K_COEFF_MS
        * planet_mass_mjup
        * sin_i
        * total_mass ** (-2.0 / 3.0)
        * (period / YEAR_DAYS) ** (-1.0 / 3.0)
        / math.sqrt(1.0 - eccentricity * eccentricity)
    )
    light_fraction = 0.5 - f_m
    k_rel_ms = (
        (2.0 * math.pi * a_rel_au / period)
        * AU_DAY_TO_MS
        * sin_i
        / math.sqrt(1.0 - eccentricity * eccentricity)
    )
    separation_kms_max = k_rel_ms * (1.0 + eccentricity * abs(math.cos(omega))) / 1000.0
    return {
        "period": float(period),
        "eccentricity": float(eccentricity),
        "phase": float(phase),
        "node": float(node),
        "omega": float(omega),
        "cos_i": float(cos_i),
        "sin_i": float(sin_i),
        "total_mass_msun": float(total_mass),
        "planet_mass_mjup": float(planet_mass_mjup),
        "distance_pc": float(distance_pc),
        "f_m": float(f_m),
        "a_rel_au": float(a_rel_au),
        "amplitude_mas": float(amplitude_mas),
        "k_ms": float(k_ms),
        "light_fraction": float(light_fraction),
        "separation_kms_max": float(separation_kms_max),
    }


def _orbit_signals(t_astrometry, theta, t_spectra, orb):
    """Compute orbital astrometric and RV signals at arbitrary epochs.

    Returns ``(signal, rv_signal, v_rel)`` where ``signal`` has shape
    ``(3, len(t_astrometry))``, ``rv_signal`` has shape
    ``(3, len(t_spectra))`` and ``v_rel`` is the relative line-of-sight
    velocity (m/s) at ``t_spectra``.
    """
    t_a = np.asarray(t_astrometry, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    t_s = np.asarray(t_spectra, dtype=np.float64)
    na = t_a.size
    ns = t_s.size
    t_all = np.concatenate([t_a, t_s])

    period = orb["period"]
    e = orb["eccentricity"]
    phase = orb["phase"]
    X_all, Y_all = orbit(t_all, period, e, phase)
    X_a, Y_a = X_all[:na], Y_all[:na]
    X_s, Y_s = X_all[na:], Y_all[na:]

    cw, sw = math.cos(orb["omega"]), math.sin(orb["omega"])
    cO, sO = math.cos(orb["node"]), math.sin(orb["node"])
    ci, si = orb["cos_i"], orb["sin_i"]
    f_m = orb["f_m"]
    l = orb["light_fraction"]
    a_au = orb["a_rel_au"]
    angular = a_au * MAS_PER_ARCSEC / orb["distance_pc"]

    # Scan projection: east*sin(theta) + north*cos(theta).
    s_th, c_th = np.sin(theta), np.cos(theta)
    p_x = cw * X_a - sw * Y_a
    p_y = sw * X_a + cw * Y_a
    proj = p_x * (cO * s_th + sO * c_th) + ci * p_y * (-sO * s_th + cO * c_th)

    signal = np.zeros((3, na), dtype=np.float64)
    signal[1] = -f_m * angular * proj
    # Twin: treat the two equal stars separately and form their photocentre.
    phot1 = -0.5 * angular * proj
    phot2 = 0.5 * angular * proj
    signal[2] = (1.0 - l) * phot1 + l * phot2

    # Analytic derivative of the radial coordinate z = a sin(i) p_y.
    sq = math.sqrt(1.0 - e * e)
    cos_E = X_s + e
    sin_E = Y_s / sq
    dE_dt = (2.0 * math.pi / period) / (1.0 - e * cos_E)
    X_dot = -sin_E * dE_dt
    Y_dot = sq * cos_E * dE_dt
    p_y_dot = sw * X_dot + cw * Y_dot
    v_rel = a_au * si * p_y_dot * AU_DAY_TO_MS

    rv_signal = np.zeros((3, ns), dtype=np.float64)
    rv_signal[1] = -f_m * v_rel
    v1 = -0.5 * v_rel
    v2 = 0.5 * v_rel
    rv_signal[2] = (1.0 - l) * v1 + l * v2
    return signal, rv_signal, v_rel


def _scaled_rms(raw, target):
    """Scale a waveform to a target RMS (zeros if degenerate)."""
    rms = float(np.sqrt(np.mean(raw * raw)))
    if not rms > 0.0 or not math.isfinite(rms):
        return np.zeros(raw.shape, dtype=np.float64)
    return raw * (float(target) / rms)


def _activity_background(rng, t_gaia, theta, t_spec):
    """Evaluate the shared two-spot latent model at both epoch grids.

    Returns additive contributions ``(y_add, mag_add, rv_add, width_add)``.
    Parameter sets that leave every spot hidden at all sampled epochs are
    redrawn so the activity is a real (stress-level) shared signal.
    """
    max_attempts = 100
    for attempt in range(max_attempts):
        mag_ptp = _loguniform(rng, *ACTIVITY_MAG_PTP_RANGE)
        pc_rms = _loguniform(rng, *ACTIVITY_PC_RMS_RANGE)
        rv_rms = _loguniform(rng, *ACTIVITY_RV_RMS_RANGE)
        width_rms = _loguniform(rng, *ACTIVITY_WIDTH_RMS_RANGE)

        period = _loguniform(rng, *ACTIVITY_PERIOD_RANGE)
        differential = rng.uniform(*ACTIVITY_DIFFERENTIAL_RANGE) * rng.choice((-1.0, 1.0))
        cos_i = float(rng.uniform(-1.0, 1.0))
        sin_i = math.sqrt(max(0.0, 1.0 - cos_i * cos_i))

        latitude = rng.uniform(
            -math.radians(ACTIVITY_LATITUDE_DEG),
            math.radians(ACTIVITY_LATITUDE_DEG),
            size=2,
        )
        longitude0 = rng.uniform(0.0, 2.0 * math.pi, size=2)
        lifetimes = np.exp(
            rng.uniform(
                math.log(ACTIVITY_LIFETIME_RANGE[0]),
                math.log(ACTIVITY_LIFETIME_RANGE[1]),
                size=2,
            )
        )
        depths = rng.uniform(*ACTIVITY_DEPTH_RANGE, size=2)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=2)
        weights = np.array([1.0, rng.uniform(*ACTIVITY_WEIGHT_RANGE)], dtype=np.float64)

        # Last-resort geometry: equator-on star with equatorial spots, which
        # are guaranteed to rotate across the visible hemisphere.
        if attempt == max_attempts - 1:
            period = 0.5 * (ACTIVITY_PERIOD_RANGE[0] + ACTIVITY_PERIOD_RANGE[1])
            differential = 0.0
            cos_i, sin_i = 0.0, 1.0
            latitude = np.array([0.0, 0.0])
            longitude0 = np.array([0.0, 0.5 * math.pi])
            lifetimes = np.array([100.0, 100.0])
            depths = np.array([0.4, 0.4])
            phases = np.array([0.0, 0.0])

        cos_lat = np.cos(latitude)
        sin_lat = np.sin(latitude)
        # Slight solar-like differential rotation: angular speed decreases
        # with sin^2(latitude).
        angular_factor = 1.0 - differential * sin_lat * sin_lat

        def spot_state(times):
            tt = np.asarray(times, dtype=np.float64)
            phi = (
                longitude0[None, :]
                + (2.0 * math.pi / period) * angular_factor[None, :] * tt[:, None]
            )
            cos_phi = np.cos(phi)
            sin_phi = np.sin(phi)
            # Visibility mu = n_obs . n_spot.
            mu = sin_i * cos_lat[None, :] * cos_phi + cos_i * sin_lat[None, :]
            mu_visible = np.maximum(mu, 0.0)
            # Sky-plane coordinates in stellar radii: X across the equator
            # (rotation-velocity direction), Y along the projected rotation
            # axis.
            x_eq = cos_lat[None, :] * sin_phi
            y_axis = sin_lat[None, :] * sin_i - cos_lat[None, :] * cos_i * cos_phi
            envelope = 1.0 + depths[None, :] * np.sin(
                2.0 * math.pi * tt[:, None] / lifetimes[None, :] + phases[None, :]
            )
            size = weights[None, :] * envelope
            weight = size * mu_visible
            return weight, x_eq, y_axis

        # Gaia-epoch observables: brightness dip and projected photocenter.
        weight_g, x_g, y_g = spot_state(t_gaia)
        dip = np.sum(weight_g, axis=1)
        peak_to_peak = float(np.max(dip) - np.min(dip))
        s_th, c_th = np.sin(theta), np.cos(theta)
        pc_x = -np.sum(weight_g * x_g, axis=1)
        pc_y = -np.sum(weight_g * y_g, axis=1)
        pc_scan = pc_x * s_th + pc_y * c_th
        pc_rms_raw = float(np.sqrt(np.mean(pc_scan * pc_scan)))

        # Spectral-epoch observables: RV centroid shift and second-moment
        # width.
        weight_s, x_s, y_s = spot_state(t_spec)
        rv_raw = -np.sum(weight_s * x_s, axis=1)
        rv_rms_raw = float(np.sqrt(np.mean(rv_raw * rv_raw)))
        # Spot blocking high-|x| (high rotational velocity) regions changes
        # the second moment of the line profile; centre the waveform so it is
        # a width *change* around the intrinsic width.
        width_raw = np.sum(weight_s * (1.0 / 3.0 - x_s * x_s), axis=1)
        width_raw = width_raw - np.mean(width_raw)
        width_rms_raw = float(np.sqrt(np.mean(width_raw * width_raw)))

        if not (
            peak_to_peak > 1e-9 and pc_rms_raw > 1e-9 and rv_rms_raw > 1e-9 and width_rms_raw > 1e-9
        ):
            continue

        mag_add = dip * (mag_ptp / peak_to_peak)
        y_add = pc_scan * (pc_rms / pc_rms_raw)
        rv_add = rv_raw * (rv_rms / rv_rms_raw)
        width_add = width_raw * (width_rms / width_rms_raw)
        return y_add, mag_add, rv_add, width_add

    # The last attempt is guaranteed visible for a non-degenerate time grid;
    # reaching here only happens for pathological single-epoch schedules.
    zeros = np.zeros(t_spec.size, dtype=np.float64)
    return (
        np.zeros(np.asarray(t_gaia).size, dtype=np.float64),
        np.zeros(np.asarray(t_gaia).size, dtype=np.float64),
        zeros,
        zeros.copy(),
    )


def _meta_from_orbit(orb):
    """Return the public metadata dictionary of plain floats."""
    keys = (
        "period",
        "eccentricity",
        "planet_mass_mjup",
        "total_mass_msun",
        "distance_pc",
        "amplitude_mas",
        "cos_i",
        "k_ms",
        "light_fraction",
        "separation_kms_max",
    )
    return {key: float(orb[key]) for key in keys}


def simulate(schedule, rng, background):
    """Simulate the null, dark-planet and luminous-twin triplet.

    Parameters
    ----------
    schedule : array-like, shape (5, N)
        ``[time_days, scan_angle, parallax_factor, y, sigma]``.  Row 3 (``y``)
        is ignored and the input is never mutated.
    rng : numpy.random.Generator
        Random source.  Results are deterministic given its state.
    background : {'quiet', 'activity', 'instrument'}
        Shared astrophysical or instrumental background.  ``quiet`` adds
        nothing; ``instrument`` only perturbs along-scan astrometry; the
        ``activity`` photocenter RMS of 0.03-0.3 mas is an illustrative stress
        assumption, far larger than realistic for nearby dwarfs.

    Returns
    -------
    dict
        Triplet arrays and metadata described in the module docstring.
    """
    source = _validate_schedule(schedule)
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}")

    t = np.asarray(source[0], dtype=np.float64)
    theta = np.asarray(source[1], dtype=np.float64)
    n = t.size
    # Work on a copy with a finite, zeroed y row so the ignored input ordinate
    # can never leak into (or break) the injected noise model.
    work = source.copy()
    work[3] = 0.0

    orb = _draw_orbit(rng)
    t_spec = _seasonal_times(rng, t)
    signal, rv_signal, v_rel = _orbit_signals(t, theta, t_spec, orb)

    # One shared realization of astrometric nuisance and 'mixed' noise.
    injected, _, _ = injections.inject(work, rng, False, "mixed")
    base_y = np.asarray(injected[3], dtype=np.float64).copy()

    # Shared photometric noise: one base level per star plus small per-visit
    # scatter, clipped to the stated 0.5-3 mmag range.
    mag_level = _loguniform(rng, *MAG_ERR_RANGE)
    mag_err = mag_level * np.exp(rng.normal(0.0, MAG_ERR_SCATTER, size=n))
    mag_err = np.clip(mag_err, MAG_ERR_RANGE[0], MAG_ERR_RANGE[1]).astype(np.float64)
    mag = rng.normal(size=n) * mag_err

    # Shared RV noise: reported error plus unreported white jitter.
    rv_err_level = _loguniform(rng, *RV_ERR_RANGE)
    rv_jitter_level = _loguniform(rng, *RV_JITTER_RANGE)
    rv_err = np.full(N_SPECTRA, rv_err_level, dtype=np.float64)
    rv_noise = rng.normal(size=N_SPECTRA) * math.sqrt(
        rv_err_level * rv_err_level + rv_jitter_level * rv_jitter_level
    )

    # Shared intrinsic line width and width noise.
    sigma0 = float(rng.uniform(*SIGMA0_RANGE))
    width_err_level = _loguniform(rng, *WIDTH_ERR_RANGE)
    width_err = np.full(N_SPECTRA, width_err_level, dtype=np.float64)
    width_noise = rng.normal(size=N_SPECTRA) * width_err_level

    l = orb["light_fraction"]
    intrinsic_width = np.empty((3, N_SPECTRA), dtype=np.float64)
    intrinsic_width[0] = sigma0
    intrinsic_width[1] = sigma0
    v1 = -0.5 * v_rel
    v2 = 0.5 * v_rel
    intrinsic_width[2] = np.sqrt(sigma0 * sigma0 + l * (1.0 - l) * (v1 - v2) ** 2)

    y = np.empty((3, n), dtype=np.float64)
    y[0] = base_y
    y[1] = base_y + signal[1]
    y[2] = base_y + signal[2]

    rv = rv_signal + rv_noise[None, :]
    width = intrinsic_width + width_noise[None, :]

    # Backgrounds are drawn after all shared base noise so that, for a given
    # rng state, 'instrument' leaves brightness/RV/width identical to 'quiet'
    # and 'activity' adds only its shared latent contributions.
    if background == "instrument":
        impostor = impostors.mimic(work, rng, "instrument")
        y += impostor[None, :]
    elif background == "activity":
        y_add, mag_add, rv_add, width_add = _activity_background(rng, t, theta, t_spec)
        y += y_add[None, :]
        mag = mag + mag_add
        rv = rv + rv_add[None, :]
        width = width + width_add[None, :]

    return {
        "y": np.asarray(y, dtype=np.float64),
        "mag": np.asarray(mag, dtype=np.float64),
        "mag_err": np.asarray(mag_err, dtype=np.float64),
        "rv_t": np.asarray(t_spec, dtype=np.float64),
        "rv": np.asarray(rv, dtype=np.float64),
        "rv_err": rv_err,
        "width": np.asarray(width, dtype=np.float64),
        "width_err": width_err,
        "signal": np.asarray(signal, dtype=np.float64),
        "rv_signal": np.asarray(rv_signal, dtype=np.float64),
        "meta": _meta_from_orbit(orb),
    }
