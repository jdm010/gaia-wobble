# Gaia Wobble

The Gaia space telescope finds planets by the small wobble they cause in a star's position. Two nearly equal stars in orbit can cause the same wobble. This project uses Gaia's public DR4 spectra to find planet candidates that are really two stars.

[Live results page](https://jdm010.github.io/gaia-wobble/)

![Results page showing a star's orbit, its spectral line split into two peaks, and the line over the whole orbit](docs/images/stars.png)

## Results on real stars

The search covers 1,100 planet and brown dwarf candidates with a mass below 20 Jupiter masses.

- **Known answers.** On 161 stars with published answers, the search flags 68 of 79 binaries and none of the 82 others.
- **Two stars confirmed.** For 64 candidates, a period found in the spectra alone matches the Gaia orbit. Gaia already doubts most of them, and several were already published as binaries.
- **Trusted candidates.** Three of the 64 are candidates that Gaia rates as at least 95% likely to have a dark companion: Gaia-ASOI-00376, Gaia-ASOI-00723 and Gaia-ASOI-00798.
- **How common they are.** About 0.8% of the 595 candidates that Gaia rates at 90% or more are twin binaries (95% range 0.2 to 2.1%).
- **The Gold sample holds up.** The Gaia team's [Gold sample](https://arxiv.org/abs/2612.06171) lists its most secure companions. The search covered 500 of them and confirmed none as a twin binary (95% limit 0.8%). All three trusted binaries are outside it.
- **A neural network did not help.** A network trained on real spectra found 56% of the twin binaries hidden in the spectra of trusted candidates. The model-fitting search found 73% of the same cases, at the same 1% false-alarm rate. Using both together gave 72%, so the results above use the search alone.

These results cover stars up to G_RVS 12, periods of 30 to 2,000 days and nearly equal stars. A star that is not flagged is not a confirmed planet host. The search for earlier reports of the three trusted binaries is incomplete, and none has been checked with a high-resolution spectrum. [docs/rvs_protocol.md](docs/rvs_protocol.md) records every test, including the ones that failed.

## Results in simulation

Before the search on real stars, this project measured which observations separate a planet from a binary with the same motion on the sky. It simulates both on real Gaia schedules and trains a small transformer to classify them.

![Sensor comparison table with detection rates and planet vs binary AUC for six measurement sets](docs/images/sensors.png)

The test set has 1,536 planets, 1,536 binaries and 1,536 single stars, simulated on eight Gaia schedules that were not used for training. "Planets found" counts planets whose companion was detected, whether or not the model called it a planet. "False alarms" counts single stars reported to have a companion. An AUC of 0.5 means the classifier is guessing.

| Measurements | Planets found | False alarms | Planet vs binary AUC |
|---|---:|---:|---:|
| Position | 28.5% | 1.4% | 0.500 |
| Position, brightness | 30.1% | 1.6% | 0.500 |
| Position, velocity | 88.5% | 1.4% | 0.500 |
| Position, brightness, velocity | 89.4% | 1.5% | 0.500 |
| Position, velocity, line width | 88.2% | 1.3% | 0.985 |
| All four | 89.8% | 1.6% | 0.984 |

With all four measurements, the transformer detects the companion and calls it a planet for 87.0% of planets, 4.2% of binaries and 1.2% of single stars.

Velocity data makes orbits much easier to detect but does not help to classify them. The mean velocity of the blended light is the time derivative of the photocentre, so two systems with the same photocentre orbit have the same mean velocity. The stars in a binary move in opposite directions, which broadens their blended spectral lines. Line width is the only simulated measurement that differs.

With all four measurements and similar false-alarm rates, the transformer finds 1,379 planets, a small MLP on summary statistics finds 1,344 and logistic regression finds 1,256.

### HD 81040

The same orbital model was fitted to a real star with a known planet. Gaia positions alone predict a velocity amplitude of 148 m/s. Ground-based spectra give 168 m/s. The joint fit gives a companion mass of 7.6 Jupiter masses (68% interval 7.3 to 7.9), assuming that the companion emits no light and the star has 0.96 ± 0.04 solar masses.

## Limitations of the simulation

- The classifier was trained and tested on simulated signals only. The results do not give a detection rate for real Gaia data.
- Every simulated binary has two equal-mass stars and a light ratio tuned to match a planet. Real binaries are rarely this hard to identify.
- The simulated follow-up uses 24 spectra per star, which would be expensive to obtain.
- The eight test schedules were also used in two earlier experiments in this repository.

[docs/experiments.md](docs/experiments.md) gives the methods, the earlier experiments and the full list of limitations.

## Install

You need Python 3.12 or later. Node 22 is needed only for the JavaScript tests.

```sh
git clone https://github.com/jdm010/gaia-wobble.git
cd gaia-wobble
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Use

To view the results, open `web/index.html` in a browser. The page works offline.

To score the saved networks again, run this command from the repository root. It takes about one minute on a laptop CPU.

```sh
python -m gaia_wobble.fusion --replay
```

| Command | Result |
|---|---|
| `python -m gaia_wobble.fusion` | Trains the sensor networks again and replaces `models/fusion.pt` |
| `python -m gaia_wobble.ablation` | Trains the MLP comparison |
| `python -m gaia_wobble.joint` | Fits HD 81040 |
| `python -m gaia_wobble.rvs_fetch planet_candidates` | Downloads the Gaia spectra to `data/rvs/` |
| `python -m gaia_wobble.rvs_search survey planet_candidates` | Searches the 1,100 candidates |
| `python -m gaia_wobble.rvs_fraction` | Estimates the fraction of twin binaries |
| `python -m gaia_wobble.rvs_net trusted` | Trains and tests the network (about two hours) |
| `python -m gaia_wobble.rvs_page` | Prepares the spectra shown on the page |
| `python -m gaia_wobble.build_page` | Writes the page as one file, `dist/index.html` |

## Test

```sh
python -m unittest discover -s tests
node --test tests/*.cjs
```

## Repository layout

| Path | Contents |
|---|---|
| `gaia_wobble/` | Simulation, orbit fitting, training and scoring |
| `models/` | Trained weights |
| `survey/` | Input data and result tables |
| `web/` | Results page |
| `tests/` | Python and JavaScript tests |
| `docs/` | Methods and data sources |

## Data and licence

The code is available under the [MIT licence](LICENSE). [docs/data.md](docs/data.md) lists the source of each data file.

This work uses data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement.
