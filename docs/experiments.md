# Experiments

The experiments are listed with the most recent first. Unless a section says otherwise, all signals are simulated, and only the visit times, scan angles, parallax factors and quoted errors come from Gaia.

Thresholds are set for 2% false alarms on calibration data. Wilson intervals describe repeated simulations on fixed schedules and do not include the uncertainty from choosing different stars.

## Sensor comparison

Code: `fusion.py`, `fusion_sim.py`, `fusion_metrics.py`, `ablation.py`. Scores: `survey/fusion.csv`.

Each trial has three versions with the same noise: a single star, a star with a dark planet of 1 to 13 Jupiter masses, and an equal-mass binary with the same photocentre orbit. Distances are 10 to 60 pc. The 43 schedules are split into 27 for training, 8 for calibration and 8 for testing. During training, sensors are removed at random so that one network can score every sensor set.

| Detector, all sensors | Planets found / 1,536 | False alarms / 1,536 |
|---|---:|---:|
| Transformer | 1,379 | 24 |
| MLP on summary statistics | 1,344 | 27 |
| Logistic regression on summary statistics | 1,256 | 17 |

The transformer finds 8.0 percentage points more planets than logistic regression (95% interval 6.3 to 10.0, from resampling test stars). The MLP closes most of that gap. No interval was calculated for the difference between the transformer and the MLP. Results from three training seeds range from 89.1% to 89.8%. Brightness adds 1.6 points to position alone (0.2 to 3.1).

A binary broadens the blended line by l(1−l)(v₁−v₂)², where l is the light fraction of the second star. The planet vs binary AUC decreases from 0.999 to 0.954 as the line-width error per spectrum increases from 50–150 m/s to 1,200–3,000 m/s.

Limitations:

- The equal mean velocities depend on two assumptions: both instruments see the same light ratio, and the velocity is the first moment of the line. Real pipelines fit line shapes and can give different values.
- Unequal or faint companions were not simulated.
- The simulated position shifts from starspots are much larger than expected for nearby dwarf stars.

## HD 81040

Code: `joint.py`. Data: 58 Gaia visits and 34 radial velocities ([sources](data.md)).

| | Position only | Velocity only | Joint |
|---|---:|---:|---:|
| Period (d) | 1,004 | 1,001 | 1,016 |
| Eccentricity | 0.49 | 0.54 | 0.53 |
| Velocity semi-amplitude (m/s) | 148 | 168 | 160 |

Most of the velocities were measured about 15 years before the Gaia data. At those dates the position-only orbit leaves an RMS of 53 m/s, compared with 109 m/s for a constant velocity. A shift of 49 days reduces the RMS to 25 m/s. The shift is within the period uncertainty. The joint fit is in mild tension with the separate fits (p ≈ 0.14).

The star was chosen because its planet was already known. The classifier was not applied to it.

## False alarms from other signals

Code: `challenge.py`, `impostors.py`. Scores: `survey/challenge.csv`.

This experiment tests whether starspots, instrument errors and wide binaries are mistaken for a 120 to 1,500 day orbit. Each of the 2,048 test pairs has one trial with the orbit and one without it.

| Detector | Orbits found / 2,048 | False alarms / 2,048 | AUC |
|---|---:|---:|---:|
| Transformer trained on these backgrounds | 532 | 39 | 0.730 |
| Transformer trained on noise only | 444 | 36 | 0.716 |
| Periodogram peak, extra terms removed | 185 | 39 | 0.691 |
| Periodogram peak | 167 | 34 | 0.697 |

The first transformer has both new training data and new input features, so the cause of the improvement is not known. With its original threshold, the noise-only transformer flagged 412 of the 2,048 trials without an orbit.

## Noise tests

Code: `transfer.py`, `injections.py`. Scores: `survey/transfer.csv`.

| Detector, mixed noise | Orbits found / 800 | False alarms / 800 | AUC |
|---|---:|---:|---:|
| Transformer | 352 | 13 | 0.812 |
| Transformer, no orbit reconstruction loss | 355 | 13 | 0.813 |
| Periodogram peak | 363 | 14 | 0.788 |
| First transformer (below) | 44 | 13 | 0.678 |

The periodogram peak finds slightly more orbits than the transformer at this threshold. The reconstruction loss has no clear benefit. With high noise the transformer finds 71 of 800 orbits. The results come from one split and one training seed.

## Predicting withheld Gaia visits

Code: `audit.py`, `ingest.py`. Scores: `survey/audit.csv`.

This test uses real measurements of 43 stars. Models are fitted to the earlier visits and then predict the final year. A circular orbit predicts better than both uniform motion and constant acceleration for 29 of 43 stars. The stars were selected from Gaia orbit candidates, so this fraction does not apply to stars in general, and the test does not confirm any companion.

## First transformer

Code: `transformer.py`, `experiment.py`, `calibrate.py`, `schedule_audit.py`. The sandbox on the results page uses this network.

The network has 17,633 parameters and was trained on 2,400 simulated systems with random observing schedules. On 1,000 new systems:

| Detector | Accuracy | Companions found | False alarms |
|---|---:|---:|---:|
| Threshold on fit improvement | 91.5% | 86.4% | 3.4% |
| MLP on summary features | 91.2% | 85.2% | 2.8% |
| Transformer | 89.9% | 87.6% | 7.8% |

After calibration, the network flagged 1.1% of simulated single stars on random schedules and 4.1% on seven Gaia schedules. When extra noise equal to the quoted errors was added, it flagged 44%. Do not use this network on real data.

## Orbit fits and planner

`compare.py` fits circular and eccentric orbits to 400 simulated data sets based on published Gaia orbits. The circular fit recovers the period to within 5% in 234 cases and the eccentric fit in 229. Choosing between them by BIC recovers 240.

`uncertainty.py` samples the period posterior for a circular orbit. The planner on the results page uses these samples to choose follow-up dates by expected information gain. It assumes Gaussian errors and ignores telescope visibility.
