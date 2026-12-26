"""Fetch published orbits with complete projection terms for a broader survey."""

from gaia_wobble import catalogue
from gaia_wobble.catalogue import ROOT

catalogue.ROOT = ROOT / "complete"
catalogue.ROOT.mkdir(exist_ok=True)
catalogue.QUERY = """SELECT TOP 400 c.source_id,c.known_system,n.period,n.eccentricity,
n.a_thiele_innes,n.b_thiele_innes,n.f_thiele_innes,n.g_thiele_innes
FROM gaiadr4.gaia_exoplanet_candidates AS c
JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id=c.source_id
WHERE n.period BETWEEN 120 AND 1500 AND n.solution_type LIKE 'Orbital%'
AND n.a_thiele_innes IS NOT NULL"""
print(len(catalogue.candidates()))
