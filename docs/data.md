# Data sources

All files are in `survey/`. Files not listed here are results written by the code.

| File | Source |
|---|---|
| `epochs.npz` | Gaia DR4 epoch astrometry for 43 stars, reduced by `gaia_wobble.ingest` |
| `visits.npz`, `hd.npy` | Gaia DR4 epoch astrometry for seven stars, reduced with simpler filters |
| `targets.csv`, `published.csv` | Gaia DR4 orbital solutions |
| `hd81040_photometry.csv` | Gaia DR4 epoch photometry for HD 81040, as downloaded (not used in the fit) |
| `hd81040_rv.csv` | Radial velocities of HD 81040 from the DACE archive |
| `planet_candidates.json` | Gaia DR4 orbits, masses and transit times for the 1,100 candidates |
| `survey_binaries.json`, `known_outcomes.json`, `geodes_cool.json` | Gaia DR4 data for stars with published answers. `rvs_protocol.md` gives the papers |
| `rvs_controls.csv` | Quiet Gaia DR4 stars used as controls |

The Gaia files come from the [ESA Gaia archive](https://gea.esac.esa.int/archive/). `gaia_wobble/hd81040.py` and `gaia_wobble/catalogue.py` contain the download URLs and queries. The archive queries use `TOP` without a sort order, so a new query can return different stars. The target lists are stored here for that reason.

## Gaia spectra

`gaia_wobble.rvs_fetch` downloads the RVS epoch spectra from the ESA Gaia archive to `data/rvs/`, which is not in the repository. `web/rvs_data.js` holds the averaged line profiles of the four stars on the results page.

## HD 81040 radial velocities

The velocities were downloaded from [DACE](https://dace.unige.ch/radialVelocities/?pattern=HD81040) on 26 December 2026.

- 26 velocities (3 HIRES and 23 ELODIE) are from [Sozzetti et al. 2006](https://arxiv.org/abs/astro-ph/0511679). They match Table 1 of the paper.
- 8 velocities are public SOPHIE pipeline products from November and December 2014. They are not from a published table.

DACE also has a second reduction of the ELODIE and SOPHIE spectra. Those rows were left out so that no spectrum is counted twice.

## Gaia reduction

`gaia_wobble.ingest` follows the [public description](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_intro/ssec_cu4nss_intro_preprocessing.html) of the Gaia non-single-star pipeline. It rejects blended and flagged CCD readings, clips outliers, needs at least five remaining CCDs per visit and removes both visits of any pair less than about 100 minutes apart. Some internal quality flags are not public, so the result is an approximation. `survey/filters.json` has the rejection counts and file hashes.
