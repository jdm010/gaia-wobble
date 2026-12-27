# Gaia Wobble

A star with a companion moves in a small orbit, and the Gaia space telescope can measure that motion. A dark planet and a pair of nearly equal stars can produce the same motion on the sky. This project measures which extra observations separate the two cases. It simulates both systems on real Gaia DR4 observing schedules and trains a small transformer to classify them.

[Live results page](https://jdm010.github.io/gaia-wobble/)

![Gaia Wobble results page showing the title, summary and sensor comparison table with detection rates and planet vs binary AUC for six measurement sets](docs/images/sensors.png)

## Results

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

## Limitations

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
