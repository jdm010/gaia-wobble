"""Build a planet and a binary that have the same photocentre orbit.

For an unresolved pair the photocentre sits at (f_F - f_m) r_rel from the
barycentre, where f_m is the companion's share of the mass and f_F its share of
the light. A dark planet has f_F = 0 and f_m = 0.003. Two equal stars have
f_m = 0.5, so f_F = 0.497 gives the same offset with opposite-moving stars.

Both systems have a total mass of 1 Msun, P = 900 d, e = 0.35 and a distance of
20 pc. The light fraction is tuned by hand. A main-sequence mass-luminosity
relation would not usually produce it. The match holds only for unresolved
sources of constant brightness.
"""

from __future__ import annotations

import math

import numpy as np

from gaia_wobble.physics import design

# Physical constants (SI / IAU nominal values).
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
M_JUP_MSUN = 0.000954588
AU_M = 1.495978707e11
DAY_S = 86400.0
MAS_PER_ARCSEC = 1000.0

# Shared orbital and observing parameters.
PERIOD_DAYS = 900.0
DISTANCE_PC = 20.0
ECCENTRICITY = 0.35
PHASE_RAD = 0.8
INCLINATION_RAD = 1.05
OMEGA_RAD = 0.6
NODE_RAD = 1.2

# Dark planet twin: a ~3.14 M_Jup non-luminous companion.
DARK_PLANET_PRIMARY_MASS_MSUN = 0.997
DARK_PLANET_COMPANION_MASS_MSUN = 0.003
DARK_PLANET_COMPANION_FLUX_FRACTION = 0.0

# Luminous stellar twin: an equal-mass 0.5 + 0.5 M_sun binary.  Its companion
# flux fraction is tuned to 0.5 - 0.003 = 0.497 so that the photocentre
# coefficient f_F - f_m equals the dark planet's -0.003.
LUMINOUS_PRIMARY_MASS_MSUN = 0.5
LUMINOUS_COMPANION_MASS_MSUN = 0.5
LUMINOUS_COMPANION_FLUX_FRACTION = 0.497

NUISANCE_COEFFICIENTS = (0.0, 0.0, 0.0, 0.0, 0.0)


def _validate_schedule(schedule):
    """Return ``schedule`` as a finite float64 array of shape (5, N)."""
    try:
        arr = np.asarray(schedule, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("schedule must be a numeric (5, n_visits) array") from exc
    if arr.ndim != 2 or arr.shape[0] != 5:
        raise ValueError("schedule must have shape (5, n_visits)")
    if arr.shape[1] == 0:
        raise ValueError("schedule must contain at least one visit")
    if not np.all(np.isfinite(arr)):
        raise ValueError("schedule must contain only finite values")
    return arr


def _relative_semimajor_axis_au(total_mass_msun, period_days):
    """Kepler's third law: relative semimajor axis in AU."""
    period_s = float(period_days) * DAY_S
    total_mass_kg = float(total_mass_msun) * M_SUN_KG
    a_m = (G_SI * total_mass_kg * period_s * period_s / (4.0 * math.pi * math.pi)) ** (1.0 / 3.0)
    return float(a_m / AU_M)


def _relative_angular_semimajor_axis_mas(a_au, distance_pc):
    """Small-angle angular semimajor axis in mas (a_AU / d_pc * 1000)."""
    return float(a_au / float(distance_pc) * MAS_PER_ARCSEC)


def _sky_matrix(inclination, omega, node):
    """Sky-plane projection of the unit relative orbit.

    Maps ``[X, Y]`` (the dimensionless orbit from ``physics.design``) to
    sky components ``[x, y]`` where along-scan displacement is
    ``x * sin(theta) + y * cos(theta)``.  This matches the convention used
    by the existing injections: ``R(node) diag(1, cos i) R(omega)``.
    """
    ci = math.cos(inclination)
    cn, sn = math.cos(node), math.sin(node)
    cw, sw = math.cos(omega), math.sin(omega)
    node_rot = np.array([[cn, -sn], [sn, cn]], dtype=np.float64)
    inc = np.array([[1.0, 0.0], [0.0, ci]], dtype=np.float64)
    omega_rot = np.array([[cw, -sw], [sw, cw]], dtype=np.float64)
    return node_rot @ inc @ omega_rot


def _projected_semimajor_factor(eccentricity):
    """Ratio of apparent projected semimajor axis to intrinsic semimajor axis.

    The sky image of the ellipse ``(cos E - e, sqrt(1-e^2) sin E)`` is the
    image of the unit circle under ``sky_matrix @ diag(1, sqrt(1-e^2))``.
    """
    sky = _sky_matrix(INCLINATION_RAD, OMEGA_RAD, NODE_RAD)
    shape = np.diag([1.0, math.sqrt(max(0.0, 1.0 - eccentricity * eccentricity))])
    transform = sky @ shape
    eigenvalues = np.linalg.eigvalsh(transform @ transform.T)
    return float(math.sqrt(max(0.0, float(eigenvalues[-1]))))


def _twin_parameters(mass1_msun, mass2_msun, companion_flux_fraction):
    """Derive all physical quantities for one twin (plain Python floats)."""
    m1 = float(mass1_msun)
    m2 = float(mass2_msun)
    total = m1 + m2
    f_F = float(companion_flux_fraction)
    f_m = m2 / total

    a_rel_au = _relative_semimajor_axis_au(total, PERIOD_DAYS)
    alpha_rel_mas = _relative_angular_semimajor_axis_mas(a_rel_au, DISTANCE_PC)
    signed_fraction = f_F - f_m
    photocentre_fraction = abs(signed_fraction)

    a_phot_au = photocentre_fraction * a_rel_au
    a_phot_mas = photocentre_fraction * alpha_rel_mas
    a_primary_au = f_m * a_rel_au
    a_secondary_au = (1.0 - f_m) * a_rel_au
    apparent_factor = _projected_semimajor_factor(ECCENTRICITY)

    return {
        "primary_mass_msun": float(m1),
        "companion_mass_msun": float(m2),
        "companion_mass_mjup": float(m2 / M_JUP_MSUN),
        "total_mass_msun": float(total),
        "companion_mass_fraction": float(f_m),
        "primary_flux_fraction": float(1.0 - f_F),
        "companion_flux_fraction": float(f_F),
        "flux_ratio_companion_to_primary": float(f_F / (1.0 - f_F)),
        "photocentre_signed_fraction": float(signed_fraction),
        "photocentre_semimajor_axis_au": float(a_phot_au),
        "photocentre_angular_semimajor_axis_mas": float(a_phot_mas),
        "apparent_projected_semimajor_axis_mas": float(a_phot_mas * apparent_factor),
        "primary_reflex_semimajor_axis_au": float(a_primary_au),
        "primary_reflex_angular_semimajor_axis_mas": float(
            a_primary_au / DISTANCE_PC * MAS_PER_ARCSEC
        ),
        "companion_orbit_semimajor_axis_au": float(a_secondary_au),
        "companion_orbit_angular_semimajor_axis_mas": float(
            a_secondary_au / DISTANCE_PC * MAS_PER_ARCSEC
        ),
        "relative_semimajor_axis_au": float(a_rel_au),
        "relative_angular_semimajor_axis_mas": float(alpha_rel_mas),
        "period_days": float(PERIOD_DAYS),
        "distance_pc": float(DISTANCE_PC),
        "eccentricity": float(ECCENTRICITY),
        "phase_rad": float(PHASE_RAD),
        "inclination_rad": float(INCLINATION_RAD),
        "omega_rad": float(OMEGA_RAD),
        "node_rad": float(NODE_RAD),
    }


def _build_twin(schedule, mass1_msun, mass2_msun, companion_flux_fraction):
    """Compute one twin's dataset and physical parameter dictionary.

    The orbital signal is computed from this system's own masses and flux
    fraction using ``physics.design``.  Both systems share the same zero
    nuisance coefficients, so any difference between the returned datasets
    would be a real physical difference rather than a nuisance mismatch.
    """
    t, theta, pf, sigma = schedule[0], schedule[1], schedule[2], schedule[4]
    params = _twin_parameters(mass1_msun, mass2_msun, companion_flux_fraction)

    # Dimensionless relative orbit from physics.design; columns 5:9 are
    # [X sin(th), X cos(th), Y sin(th), Y cos(th)].
    A = design(
        t,
        theta,
        pf,
        period=PERIOD_DAYS,
        e=ECCENTRICITY,
        phase=PHASE_RAD,
    )
    sky = _sky_matrix(INCLINATION_RAD, OMEGA_RAD, NODE_RAD)
    # Coeff order matches design columns 5:9: [m00, m10, m01, m11].
    orbital_coeff = (
        params["photocentre_signed_fraction"]
        * params["relative_angular_semimajor_axis_mas"]
        * np.asarray(sky.T.reshape(-1), dtype=np.float64)
    )
    coeff = np.concatenate(
        [
            np.asarray(NUISANCE_COEFFICIENTS, dtype=np.float64),
            orbital_coeff,
        ]
    )
    y = A @ coeff

    data = np.array(
        [t, theta, pf, y, sigma],
        dtype=np.float64,
        copy=True,
    )
    return data, params


def twins(schedule):
    """Return a dark-planet twin, a luminous-binary twin, and metadata.

    Parameters
    ----------
    schedule : array-like, shape (5, N)
        Visit geometry with rows ``[time_days, scan_angle, parallax_factor, y,
        sigma]``.  The first three rows and ``sigma`` are copied to both
        outputs; the input ``y`` is ignored and replaced by the noiseless
        photocentre signal with common zero nuisance.

    Returns
    -------
    dark_planet : ndarray, shape (5, N), float64
        Dataset generated for a non-luminous ~3.14 M_Jup companion orbiting
        a 0.997 M_sun primary.
    luminous_companion : ndarray, shape (5, N), float64
        Dataset generated for a luminous 0.5 + 0.5 M_sun binary whose
        companion flux fraction is tuned to 0.497.  Its along-scan values
        match ``dark_planet`` to floating-point precision.
    metadata : dict
        JSON-native physical parameters and shared derived quantities for
        both twins.  All values are plain Python scalars, lists and dicts;
        ``json.dumps(metadata, allow_nan=False)`` succeeds.
    """
    source = _validate_schedule(schedule)

    dark, dark_params = _build_twin(
        source,
        DARK_PLANET_PRIMARY_MASS_MSUN,
        DARK_PLANET_COMPANION_MASS_MSUN,
        DARK_PLANET_COMPANION_FLUX_FRACTION,
    )
    luminous, luminous_params = _build_twin(
        source,
        LUMINOUS_PRIMARY_MASS_MSUN,
        LUMINOUS_COMPANION_MASS_MSUN,
        LUMINOUS_COMPANION_FLUX_FRACTION,
    )

    metadata = {
        "model": "two-body Keplerian photocentre degeneracy",
        "twin_names": ["dark_planet", "luminous_stellar_companion"],
        "n_visits": int(source.shape[1]),
        "nuisance_coefficients": [float(v) for v in NUISANCE_COEFFICIENTS],
        "period_days": float(PERIOD_DAYS),
        "distance_pc": float(DISTANCE_PC),
        "eccentricity": float(ECCENTRICITY),
        "phase_rad": float(PHASE_RAD),
        "inclination_rad": float(INCLINATION_RAD),
        "omega_rad": float(OMEGA_RAD),
        "node_rad": float(NODE_RAD),
        "total_mass_msun": float(DARK_PLANET_PRIMARY_MASS_MSUN + DARK_PLANET_COMPANION_MASS_MSUN),
        "relative_semimajor_axis_au": dark_params["relative_semimajor_axis_au"],
        "relative_angular_semimajor_axis_mas": dark_params["relative_angular_semimajor_axis_mas"],
        "photocentre_angular_semimajor_axis_mas": dark_params[
            "photocentre_angular_semimajor_axis_mas"
        ],
        "dark_planet": dark_params,
        "luminous_stellar_companion": luminous_params,
        "degeneracy": {
            "planet_photocentre_signed_fraction": dark_params["photocentre_signed_fraction"],
            "stellar_photocentre_signed_fraction": luminous_params["photocentre_signed_fraction"],
            "cancelled_fraction_of_stellar_mass_fraction": float(
                1.0
                - abs(luminous_params["photocentre_signed_fraction"])
                / luminous_params["companion_mass_fraction"]
            ),
            "photocentre_semimajor_axis_difference_mas": float(
                dark_params["photocentre_angular_semimajor_axis_mas"]
                - luminous_params["photocentre_angular_semimajor_axis_mas"]
            ),
            "same_period": bool(dark_params["period_days"] == luminous_params["period_days"]),
            "same_distance": bool(dark_params["distance_pc"] == luminous_params["distance_pc"]),
        },
    }
    return dark, luminous, metadata
