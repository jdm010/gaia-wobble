# Test protocol: recovering the GEODES binaries from Gaia spectra

Written on 27 December 2026, before any RVS spectrum of a target star was downloaded.

**Question.** Can public Gaia RVS epoch spectra identify the binaries that Keck found among 24 cool planet-candidate hosts ([GEODES III](https://arxiv.org/abs/2612.37897), stars C1 to C24)?

**This is not a blind test.** The Keck labels are published and were known when this was written. They were also used to choose light ratios in the simulation. The rules below limit later tuning.

## Rules

1. Choose control stars from Gaia: red dwarfs with similar colour and brightness, RUWE below 1.2 and no non-single-star solution. Do not inspect their line widths.
2. Develop the reduction and the statistic on control stars only. The statistic is the chi-squared gained by a second star that follows the separation predicted by the Gaia orbit.
3. For each target, set the threshold from control stars analysed with that target's orbit and randomly shifted orbital phase. The false-alarm target is 2% per star.
4. Freeze the code and record its checksum below. Then download the targets and score them once.
5. A target with fewer than eight usable transits counts as not found.

## Pass criteria

- At least 18 of 24 targets have eight or more usable transits.
- At least 10 of the 16 Keck binaries are flagged.
- At most 1 of the 8 Keck non-detections is flagged.

Keck non-detections are imperfect negatives, because one observation can miss a binary near zero separation. A flagged non-detection is still counted as a failure here.

If a criterion fails, the result is reported as a failure. Any later change to the method is labelled as made after the test.

## Simulated expectation

`python -m gaia_wobble.rvs_feasibility` uses the real transit times, noise and orbits of the 24 stars. The number of the 16 binaries found is:

| Assumptions | Expected | 90% range | Chance of 10 or more |
|---|---:|---:|---:|
| Clean | 14.2 | 12 to 16 | 100% |
| Realistic | 13.2 | 11 to 15 | 99.8% |
| Harsh | 11.3 | 9 to 13 | 92% |

The simulation assumes that every binary matches its catalogue orbit within the errors and that instrument errors are independent between transits.

## Frozen code

Frozen at 2026-12-27 21:31 UTC, before the target spectra were downloaded. SHA-256:

- `gaia_wobble/rvs_search.py`: `b5ce3fff2cfdb88a9c4a5d37be305ee7e1bfcf0dbde80f1df100b475d283d394`
- `gaia_wobble/rvs_feasibility.py`: `35eca4adbdbcf47900d2515fcc6095012b253e059e816dac58a82d303629fc01`
- `survey/rvs_controls.csv`: `b39f0c7b2649910a9422c941ca8a3dd621a74d05ac4495b25ed900e6f0d7b8a0`
- `survey/geodes_cool.json`: `f462318f22a57af24f4a81a3e59e227fcb132b5d1484fd5137fb510bbd1022ea`
- `survey/rvs_templates.npz`: `3839dcc0a7770091721bac936a4100a61b8aa4658010a4276e0a5e93cc270594`

## Changes made on control stars before freezing

- Controls with a Gaia velocity-constancy p-value below 0.001 were removed. This left 88 of 96. Two of the removed stars had very high scores, which prompted the rule.
- The search range for the star's own velocity was widened from 150 to 350 km/s after one control at 158 km/s was fitted wrongly.
- Each star's score is now reduced by its median score after shuffling the transits. One bright control has a spectrum that no template fits, and it scored highly in any order.

With the frozen code, binaries injected into the control spectra give an expected 11.8 of 16 found.

## Result

Scored once on 27 December 2026 with the frozen code. **The test failed.**

| Criterion | Required | Result | |
|---|---:|---:|---|
| Targets with eight or more usable transits | 18 of 24 | 24 of 24 | Pass |
| Keck binaries flagged | 10 of 16 | 8 of 16 | Fail |
| Keck non-detections flagged | at most 1 of 8 | 1 of 8 (C20) | Pass |

## Corrected analysis, made after the test

The frozen code contained a clock error. Gaia's transit times count from late 2013 on the on-board clock, and the code treated them as counting from 2010. Every predicted orbit was therefore evaluated 1,396.84 days too early. The error was found because several missed binaries scored highly when their orbits were shifted in time. It was then confirmed without using the scores: the wrong clock puts the first transit in 2010, before launch, and the times in Gaia's epoch velocity table differ from the ones used by exactly this amount.

Only the clock constant was changed. The target results had already been seen, so this is not a second independent test.

| | Required | First run | Corrected clock |
|---|---:|---:|---:|
| Keck binaries flagged | 10 of 16 | 8 | 9 |
| Keck non-detections flagged | at most 1 of 8 | 1 | 1 |

The corrected analysis still misses the pass mark. The nine binaries found are C1, C2, C10, C13, C16, C17, C18, C19 and C21. Binaries injected into control spectra with the corrected clock predict 11.9 of 16. `survey/first_test/` holds the corrected values.

The corrected simulation gives:

| Assumptions | Expected | 90% range | Chance of 10 or more |
|---|---:|---:|---:|
| Clean | 13.6 | 12 to 15 | 100.0% |
| Realistic | 12.6 | 11 to 14 | 99.7% |
| Harsh | 10.9 | 9 to 13 | 88.9% |

### Open questions

- **C24** has the best spectra of the sample and a Keck separation of 13 km/s, but it scores zero. The reason is not known.
- **C20** is flagged, but Keck saw one star. Its best match is about a third of an orbit from the catalogue phase, and shuffled transits score nearly as high (31.6 against 34.1). This is not good evidence for a second star.

# Second test: stars with outcomes from other studies

Written on 27 December 2026, before any RVS spectrum of these stars was downloaded.

## Why the method changed

C24 scored zero because the model spectra do not match real stars exactly. On a bright star, that fixed mismatch is much larger than the small changes a second star causes. The search now removes each star's mean spectrum and uses only the changes that follow the orbit. It also compares the twin model with a single star that moves slightly, as a planet host does. The 24 GEODES stars are now development data. They cannot test the new method. On them it flags 10 of 16 Keck binaries and 2 of 8 non-detections (C11 and C20).

## Sample

`survey/known_outcomes.json` lists 28 stars with published spectroscopic outcomes: 15 binaries and 13 hosts of confirmed planets or brown dwarfs, from [Marcussen et al. 2026](https://arxiv.org/abs/2609.08590) and [Marcussen & Albrecht 2023](https://arxiv.org/abs/2305.08623). Every star in the two papers with a firm outcome was considered. Five were excluded because DR4 has no matching source, no RVS source entry or no well-constrained two-body astrometric orbit: BD+35 228, Ross 778, HD 12357, HD 164604 and HD 142.

The published outcomes were known when this was written. The project has used HD 81040 before, but not its RVS spectra.

## Rules

- Controls are quiet stars of similar colour and signal-to-noise, screened as in the first test. The threshold is the 98th percentile of 240 control scores per target.
- The code is frozen by the commit that adds this section. The targets are scored once.

## Pass criteria

- At least 9 of the 15 binaries are flagged. Injected binaries predict 11.1, with a standard deviation of 1.3.
- At most 1 of the 13 planet and brown dwarf hosts is flagged.

## Result

Scored once on 27 December 2026 with the code in commit `410e172`. **The test failed on false alarms.**

| Criterion | Required | Result | |
|---|---:|---:|---|
| Binaries flagged | at least 9 of 15 | 10 of 15 | Pass |
| Planet and brown dwarf hosts flagged | at most 1 of 13 | 2 of 13 | Fail |

The flagged hosts are HD 5433 and HD 132406. The missed binaries are TYC 4730-512-1, 2M1820+68, HD 68638, HD 3221 and BD+35 5080. Scores are in `survey/second_test/`. Binaries are flagged more often than the other stars (one-sided Fisher exact test, p = 0.008), so the scores carry information, but the false-alarm rate is higher than the 2% set on control stars.

## Checks made after the test

These checks used the results above. They are not part of the test.

- **HD 5433** falls from 29 to 0 when one transit is removed. Its velocities also follow the orbit (correlation 0.91), as expected for its brown dwarf.
- **HD 132406** falls from 127 to 82 without its most important transit and to 46 without two. A twin binary would be expected to score about 1,260. The cause of the signal is not known.
- **HD 68638 and HD 3221** score zero, although injected binaries predict high scores for both. The cause is not known.
- **C11** falls from 4 to 1 without one transit, so its flag is not reliable.
- **C20** (Gaia DR4 4856589593427491328) falls from 51 to 40 without one transit and to 30 without two. Its threshold is 4.4. The signal peaks at the catalogue phase and none of 200 random transit orders scored above 24. GEODES III gives a completeness of 0.63 for its single Keck spectrum. C20 is a candidate twin binary. It is not confirmed, because this method also flagged two real companion hosts.

A rule that rejects signals carried by one transit would remove HD 5433 and C11. It has not been tested on new stars.

# Instrument correction, made after both tests

The false alarms led to an instrument effect. HD 132406 had broad lines in every transit from its first five weeks and normal lines afterwards. All control stars show the same change. Until at least 26 September 2014, spectra have 60 to 80 km²/s² of extra line variance. From 6 October 2014 the excess is below 10 km²/s². The step is probably a refocus of the telescope, but this was not checked against the mission log. Two equal stars separated by 20 km/s add 100 km²/s². There are also smaller drifts, and offsets between the two telescopes and the CCD rows.

The search now drops transits before the step, subtracts the remaining change measured on control stars, and adds a noise floor of 0.8% per pixel. `survey/rvs_line_width.json` holds the measured correction.

Both samples were used to find this problem, so the results below are development results, not a test.

| | Binaries flagged | Other stars flagged |
|---|---:|---:|
| GEODES cool stars | 10 of 16 | 1 of 8 (C20) |
| Stars from other studies | 11 of 15 | 1 of 13 (2M0809+07, 4.13 against a threshold of 4.01) |

HD 132406, HD 5433 and C11 now score zero. HD 3221 cannot be tested in this way, because its lines are too broad. HD 68638 still scores zero at its catalogue orbit, and the cause is not known.

# Prediction for Gaia-ASOI-04125 (C20)

Recorded on 27 December 2026. Gaia DR4 4856589593427491328 is a published planet candidate with a period of 60.5 days and a mass of 12.4 Jupiter masses if the companion is dark. The RVS spectra suggest that it is a twin binary instead:

- The score is 56 against a threshold of 3.9. It is 46 without its most important transit and 31 without three.
- Line variance rises with the square of the predicted separation, with slope 0.089 ± 0.011. A single star gives 0 and two equal stars give 0.25 at most. The confirmed binaries C2 and C24 give 0.100 and 0.096.
- Keck saw one set of lines on 9 December 2026. The orbit predicts a separation of only 6 km/s on that night (68% range 2 to 14).

**If it is a twin binary, a high-resolution spectrum should show two sets of lines about 25 km/s apart around 22 January 2027** (68% range 19 to 34 km/s, 97% chance of more than 10 km/s) and about 31 km/s apart around 26 February 2027. A single, narrow set of lines on both dates would refute the prediction.

# Third test: 161 new stars

Written on 28 December 2026, before any spectra of these stars were downloaded. The published classes were known. The sample is in `survey/survey_binaries.json`.

## Sample

No star was used in the first two tests or as a control.

- **79 binaries.** Double-lined stars from APOGEE (Kounkel et al. 2021, 53 stars) and GALAH (Traven et al. 2020, 26 stars), matched within 2″ to Gaia companion candidates. The published line separation must be at most 1.1 times the largest separation that the Gaia orbit allows (95th percentile).
- **82 other stars.** 34 warm stars that GEODES III reports as single, and 48 hosts of known planets.
- **All stars.** A DR4 orbit with complete errors, a period of 30 to 2,000 days, a dark-companion mass of at most 100 Jupiter masses where one is given, G_RVS of at most 12, BP−RP of 0.65 to 3.3, at least 12 RVS transits, and a total signal-to-noise of at most 900.

Some labels may be wrong. The two stars seen by APOGEE or GALAH can be the inner pair of a triple, which would not follow the Gaia orbit. A star reported as single can be a binary that was observed when its lines overlapped.

## Rules

- The instrument correction is applied, and transits before 21 October 2014 are dropped.
- The threshold is the 98th percentile of 240 control scores per target, and never less than 6.
- A star is flagged only if its score stays above the threshold after any one transit is left out.
- The code is frozen by the commit that adds this section. The targets are scored once.

## Pass criteria

- At least 40 of the 79 binaries are flagged. Binaries injected into control spectra predict 71.0, with a standard deviation of 2.3 (`survey/rvs_survey_binaries_controls.csv`). That prediction does not include the leave-one-out rule or wrong labels, so the criterion is set much lower.
- At most 4 of the 82 other stars are flagged. A method with a 2% false-alarm rate passes this 98% of the time, and one with a 10% rate passes 8% of the time.

Stars with no usable spectra count as not flagged.

## Result

Scored once on 28 December 2026 with the code in commit `f2d0c76`. **The test passed.**

| Criterion | Required | Result | |
|---|---:|---:|---|
| Binaries flagged | at least 40 of 79 | 68 of 79 | Pass |
| Other stars flagged | at most 4 of 82 | 0 of 82 | Pass |

The binaries flagged are 47 of 53 from APOGEE and 21 of 26 from GALAH. The recovery rate is 86% (95% interval 76 to 93%). With no false alarms in 82 stars, the false-alarm rate is below 3.6% at 95% confidence. Scores are in `survey/rvs_survey_binaries_targets.csv`.

## Limits

These points were worked out after the test.

- The two groups differ. The binaries are fainter and redder: their median BP−RP is 1.65, and most of the other stars are bluer than 1.0. Among stars with BP−RP of 0.7 to 1.3 and signal-to-noise of 30 to 200, 19 of 20 binaries and 0 of 23 other stars are flagged. The false-alarm rate for red stars is less well tested.
- The binaries were already seen as double-lined by another survey, and their published separations agree with the Gaia orbit. A random twin binary would be harder to find.
- Only 6 of the binaries have a dark-companion mass below 20 Jupiter masses, and 3 of them are flagged. The recovery rate for planet candidates is uncertain.
- One single star, PDS 70, passed its threshold (30.3 against 11.6) and was rejected by the leave-one-out rule. It is a young, active star.

# Search of Gaia companion candidates

Written on 28 December 2026, after the third test passed and before any spectra of these stars were downloaded.

## Sample

The sample starts from the 3,987 stars in Gaia's strict sample with a dark-companion mass below 20 Jupiter masses. It keeps stars inside the limits of the third test that no earlier step used. It also drops stars far above the main sequence (M_G < 3 + 2 (BP−RP − 0.65)), because the mass scale is for dwarfs. This leaves 1,100 stars, listed in `survey/planet_candidates.json`. Most of the others are too faint (G_RVS above 12). For 680 of the 1,100, Gaia gives a probability of at least 0.5 that the companion is dark.

## Rules

- The method, thresholds and leave-one-out rule are those of the third test.
- **Decoys.** Each star is also scored with its orbit moved by a random 0.25 to 0.75 of a period. Decoy flags estimate how many flags come from the star or the instrument instead of the orbit. Real binaries can also raise decoy flags, so the estimate is probably too high.
- Each star is scored once, and every score is published, including those that are not flagged.

## What will be reported

- The number flagged and the number of decoys flagged. If decoy flags exceed a quarter of the flags, the list will not be presented as a list of binaries.
- The same counts for stars with a dark-companion probability of at least 0.5 and a mass below 13 Jupiter masses, which are the most planet-like candidates.
- A flagged star is a *candidate twin binary*. It needs a high-resolution spectrum to confirm it.
- A star that is not flagged is not a confirmed planet host. The injected binaries give the chance of a miss for each star.

**Correction before scoring, 29 December 2026.** The first run stopped before scoring any star, because the sample file had no transit times. They were added from Gaia's transit table. The stars, orbits, code and rules did not change. A trial of the first 12 stars then checked that the search runs, and its scores were not looked at.

**Additions during scoring, 29 December 2026.** An outside review suggested these changes. They were written while the search was running, before any score was looked at. The method and the flags do not change.

- **Second decoy.** A shift near half a period can reproduce the separations of a near-circular orbit, so some decoys resemble the real orbit. The squared separations of the decoy and the real orbit have a correlation above 0.5 for 51 of the 1,100 stars. After the search, each star will also be scored with its orbit moved by exactly a quarter of a period, which leaves 5 such stars. Both decoy counts will be reported. The limit of a quarter applies to the second decoy, and the result under the original decoy will be stated beside it.
- **Colour.** Flags and decoy flags will be reported separately for stars with BP−RP above and below 1.5. The third test had only 7 single stars redder than 1.5, and this search has many more.
- **Gaia's own double-line results.** Flags will be compared with Gaia's Line Integral Analysis orbits (`rvs_two_body_orbit`) and its double-lined fraction. These list 8 of the 1,100 stars. In the third test they list 26 of the 79 binaries, and this method flagged 68.

## Result

All 1,100 stars were scored on 29 December 2026. The method flags **141 stars**.

| Group | Stars | Flagged | First decoy | Second decoy | Injected binaries found |
|---|---:|---:|---:|---:|---:|
| All | 1,100 | 141 | 40 | 31 | 66% |
| Dark probability below 0.5 | 407 | 132 | 36 | 28 | 60% |
| Dark probability at least 0.5 | 680 | 9 | 3 | 3 | 70% |
| ... and below 13 Jupiter masses | 590 | 3 | 1 | 2 | 68% |
| BP−RP up to 1.5 | 674 | 48 | 17 | 12 | 77% |
| BP−RP above 1.5 | 426 | 93 | 23 | 19 | 49% |

Gaia gives no dark probability for 13 stars, and none of them is flagged.

**Decoy limit.** Decoy flags may be at most a quarter of the flags. The second decoy gives 31 of 141 (22%) and meets the limit. The first decoy, which was the original rule, gives 40 of 141 (28%) and does not. The change of decoy was recorded during scoring, before any score was looked at. Of the stars with decoy flags, 34 of 40 and 24 of 31 are also flagged on their real orbit, so many of these flags probably come from real binaries.

**Agreement with brightness.** Gaia's dark probability compares a star's brightness with the main sequence. It does not use the spectra. The flagged share falls steadily as that probability rises:

| Dark probability | Stars | Flagged |
|---|---:|---:|
| 0 to 0.05 | 170 | 41% |
| 0.05 to 0.2 | 170 | 29% |
| 0.2 to 0.5 | 67 | 18% |
| 0.5 to 0.9 | 85 | 7% |
| 0.9 to 1 | 595 | 0.5% |

The difference is not caused by colour alone. For BP−RP of 1.5 to 2.2, 44 of 124 stars with a low probability are flagged and 2 of 121 with a high one, with the same share of injected binaries found (50% and 49%).

**Gaia's own double-line results** list 8 of the 1,100 stars, and 5 of those are flagged. The other 136 flagged stars are not in them.

## What this does and does not show

- The 141 stars are candidate twin binaries. None has been confirmed with a high-resolution spectrum.
- Most were already doubtful from their brightness. The spectra add separate evidence that follows the orbit.
- In the most planet-like group, 3 flags against 1 and 2 decoy flags is no evidence of an excess. These three stars should not be called binaries on this evidence.
- The flagged shares are not contamination rates. They are not corrected for missed binaries or false alarms.

Scores are in `survey/rvs_planet_candidates_survey.csv` and `survey/rvs_planet_candidates_quarter.csv`.

# Check against archived high-resolution spectra

Written on 29 December 2026, after finding these observations in the ESO archive and before opening any of the spectra. ESO programme 114.2758 observed candidate planets around cool stars with HARPS and NIRPS. It covers four flagged stars and one star that was scored and not flagged (S811). FEROS and X-shooter spectra exist for a fifth flagged star.

If the companion is a star of similar mass, the orbit predicts these line separations in km/s:

| Star | Gaia DR4 source | Flagged | Night | Median | 68% range | 95% range |
|---|---|---|---|---:|---:|---:|
| S661 | 4842246017566495232 | Yes | 2 Nov 2024 | 17 | 14 to 19 | 12 to 22 |
| S689 | 4983571882081864960 | Yes | 3 Oct 2024 | 12 | 8 to 16 | 5 to 20 |
| S706 | 5052449001298518528 | Yes | 2 Nov 2024 | 11 | 7 to 15 | 3 to 18 |
| S713 | 5085864568417061120 | Yes | 4 Oct 2024 | 15 | 13 to 17 | 11 to 20 |
| S1012 | 6647631019317444480 | Yes | 9 Jun 2004 | 25 | 9 to 39 | 2 to 51 |
| S1012 | 6647631019317444480 | Yes | 16 Oct 2013 | 32 | 20 to 42 | 7 to 53 |
| S811 | 5486916932205092352 | No | 10 Dec 2024 | 11 | 9 to 13 | 7 to 15 |

**Rule.** A star counts as double-lined if its cross-correlation with a cool-star spectrum has two peaks at least 4 km/s apart, and the second peak is at least 0.3 of the first and at least five times the noise. The prediction holds if the separation is also inside the 95% range. One narrow peak refutes the flag, unless the 95% range allows a separation too small to resolve.

## Result

Four of the six stars match the prediction and one flagged star does not match the rule. The sixth, S1012, is discussed below.

| Star | Flagged | Night | Predicted (95%) | Measured, km/s | Second peak | Outcome |
|---|---|---|---:|---:|---:|---|
| S689 | Yes | 3 Oct 2024 | 5 to 20 | 13.8 | 0.86 | Prediction holds |
| S706 | Yes | 2 Nov 2024 | 3 to 18 | 12.9 | 0.78 | Prediction holds |
| S713 | Yes | 4 Oct 2024 | 11 to 20 | 16.5 | 0.86 | Prediction holds |
| S811 | No | 10 Dec 2024 | 7 to 15 | 10.8 | 0.89 | Binary, missed by the search |
| S661 | Yes | 2 Nov 2024 | 12 to 22 | 9.9 (blended) | 0.88 | Rule not met |

- S661 shows two blended peaks. A two-star fit is much better than a one-star fit, but the peaks are not separate and the fitted separation is below the predicted range.
- S811 had one narrow peak on 30 October 2024, when the orbit predicts 3 km/s, and two in December. Only 15% of injected binaries would have been found in its RVS data.
- The eight single stars used as a check, including seven that the programme observed eight times or more, each show one peak.
- **Change of method.** The first attempt used one star as the template, and residual absorption from the Earth's atmosphere gave false peaks. The final template is the median of seven stars, with atmospheric lines masked. This was decided after seeing the first attempt.
- **S1012** was measured by autocorrelation, not by the registered cross-correlation, because no suitable FEROS or X-shooter template was at hand. Its lines repeat at 17 to 19 km/s in 2004 (four wavelength ranges) and at 33 to 35 km/s in 2013 (three ranges). The orbit predicts 25 (9 to 39) and 32 (20 to 42) km/s. This suggests a binary, but it does not count as a pass.

## Published results for the scored stars

After this check, the scored stars were compared with published follow-up. These labels were not used to choose or score any star.

- **S661, S689, S706, S713 and S811 were already published as double-lined** by the team that took the NIRPS spectra ([Kalinowski et al. 2026](https://arxiv.org/abs/2611.41859)). They are not discoveries of this project. The search sample should have listed them as stars with known outcomes.
- **Published binaries:** 7 of the 1,100 stars are published as double-lined, by that team or by [Stefánsson et al. 2024](https://arxiv.org/abs/2410.05654). The search flags 4 (S661, S689, S706, S713) and misses 3 (S350, S811, S1025). S350 passed the threshold but failed the leave-one-out rule.
- **Published dark companions:** the Gaia DR4 planet catalogue paper ([Sozzetti et al. 2026](https://arxiv.org/abs/2612.15775)) lists 18 of the 1,100 stars as validated or single-lined with HARPS-N. The search flags none of them.

S661 is one of the three flagged stars in the most planet-like group. The search alone gave no evidence of an excess in that group, but this star is a published binary.

**Binary catalogues.** All 1,100 stars were then searched for in APOGEE, GALAH, LAMOST, Gaia-ESO, RAVE and SB9 lists of double-lined stars, as far as the VizieR mirror at Harvard holds them. Three more stars have a published double-lined entry:

- S605 (APOGEE and LAMOST) and S1058 (APOGEE) are flagged.
- S1019 (LAMOST) is not flagged. It has a dark probability of 1.0.

With these, 10 of the 1,100 stars are published as double-lined, and the search flags 6. This is not a clean recovery rate, because the third test had already used most APOGEE and GALAH binaries, and they were left out of the search. S1012 is in none of these lists.

Some flagged stars have a known neighbour within an arcsecond in the Washington Double Star catalogue (S186, S617 and S732). Light from a neighbour could affect their spectra, so they need separate checks.

# S1012 is a twin binary

Written on 29 December 2026, after the archive check. This is a detailed study of one star, not a registered test.

S1012 is Gaia DR4 6647631019317444480, also called NLTT 45832, GJ 700 B and HD 164427 B. If its companion were dark, the Gaia orbit would give a brown dwarf of 17.6 Jupiter masses. The spectra show two stars of similar brightness.

- **FEROS, 9 June 2004.** Two-star fits with nine single M dwarfs as templates, in six wavelength ranges, give a separation of 18.7 ± 0.2 km/s in all three exposures. The second star reduces the residuals by about 40%. The same fit to five single M dwarfs reduces them by 0 to 2%.
- **X-shooter, 16 October 2013.** The separation is 34.9 ± 1.1 km/s.
- **Gaia RVS.** A fit to each of 23 spectra gives separations from about 0 to 57 km/s. Values below about 12 km/s are blended and uncertain.
- **Period.** A search from 20 to 400 days that uses only the RVS separations finds 45.46 ± 0.03 days. The astrometric period is 45.51 ± 0.09 days. The next separate period, 28.6 days, fits much worse (chi-squared of 56 against 26 on the search grid, and 8 after refinement).
- **Prediction.** The RVS orbit alone predicts 16 (7 to 27) km/s for the FEROS night and 33 (29 to 37) km/s for the X-shooter night. Both measurements agree.
- **Masses.** The fit to all data has a relative velocity amplitude of 47.8 km/s and an eccentricity of 0.37, which gives a total mass times sin³i of 0.41 solar masses. Two stars of 0.4 solar masses, as expected from the colour, need an inclination of about 53°. The astrometric value is 45 ± 12°.

S1012 lies 29″ from HD 164427, a G-type star with the same parallax and proper motion. The mean velocity of S1012 is about 6.3 km/s, assuming equal masses. The Multiple Star Catalog gives 5.9 km/s for HD 164427. That star has a known companion with a period of 108.5 days, so the system appears to be **quadruple**, with two close pairs.

**Is it new?** The Multiple Star Catalog lists S1012 as a single companion. The Washington Double Star catalogue lists only the wide pair. Gaia DR4 does not list it as double-lined and gives it a dark probability of 0.06, so Gaia already doubted the brown dwarf. It has no Gaia exoplanet candidate number. No paper reporting two stars was found, but SIMBAD was unavailable, so this search is incomplete.

The separations are in `survey/s1012_separations.csv`.

# Periods from the spectra alone

Written on 29 December 2026, before this method was run on the 1,100 candidates, except for S1012, which was used to develop it.

The flags use the astrometric orbit. This test does not. `gaia_wobble/rvs_period.py` fits every trial period from 25 to 2,000 days to the line separations in the RVS spectra. The astrometric period is only compared with the answer.

- **Gain** is the chi-squared improvement of the best orbit over a constant line separation.
- **Margin** is the chi-squared difference between the best period and the next separate one.
- A **match** means that the best frequency is within 1/T of the astrometric frequency, where T is the time span of the spectra. The chance of a random match is given for each star, and is about 2 to 4%.

On the stars of the third test, which are development data here, the period matches for 56 of 79 binaries (2 expected by chance) and 1 of 82 other stars (2 expected). With a gain and a margin of at least 10, it matches for 39 of 39 binaries, and no other star reaches that level.

## Rules for the 1,100 candidates

- **Passes** if at least half of the 140 flagged stars other than S1012 match, and at least 90% of all stars with a gain and margin of at least 10 match.
- A star is **period-confirmed** if it matches with a gain and margin of at least 10. This applies to stars that are not flagged too.
- For stars with a dark probability of at least 0.9, the number of matches is compared with the number expected by chance.
- Strong periods that differ from the astrometric period are listed. They could be close pairs in triple systems.

## Result

Run once on 30 December 2026 with the code in commit `17596f7`. **The test passed.**

| Criterion | Required | Result |
|---|---:|---:|
| Flagged stars with a matching period, without S1012 | at least 70 of 140 | 92 of 140 (3.8 expected by chance) |
| Strong periods that match | at least 90% | 63 of 68 (93%) |

With S1012, **64 stars are period-confirmed**. Five of them were not flagged (S20, S213, S489, S575, S1069).

**Check made after the test.** One star that moves could imitate a changing separation. For all 64 stars, two stars on an orbit fit better than one star with a free velocity in every spectrum, and better than one star with constant broad lines.

**Candidates that Gaia rates as dark.** Three of the 64 have a Gaia dark probability above 0.95 and are in Gaia's exoplanet candidate list:

| Star | Gaia DR4 source | Name | Dark probability | Mass if dark (Jupiter) | Gaia period | RVS period |
|---|---|---|---:|---:|---:|---:|
| S229 | 2130996264984634752 | Gaia-ASOI-00376 | 0.956 | 6.2 | 403.6 | 408.4 |
| S725 | 5153523497465264000 | Gaia-ASOI-00723 | 0.982 | 13.5 | 267.0 | 267.8 |
| S489 | 3768608303572724096 | Gaia-ASOI-00798 | 0.960 | 18.3 | 90.1 | 90.3 |

In S229 and S725 the separations also follow the size and phase that the Gaia orbit predicts, and the midpoint of the two stars stays still. In S489 the period agrees but the separations do not follow the catalogue orbit, so its other orbital elements may be wrong. The brightness test does not find these binaries. None of the three has been observed at high resolution as far as is known, but SIMBAD could not be searched.

**Stars that Gaia rates as dark and that are not flagged.** Of 592 stars with a dark probability of at least 0.9, 12 match and 14.1 are expected by chance. The spectra show no sign of a hidden group of twin binaries there.

**Strong periods that differ.** S87 is near twice the astrometric period and S436 near one third. S14 (222 days), S64 (244 days) and S314 (25.6 days, at the edge of the search) have no simple ratio. These have not been explained. S64 and S14 show large velocity changes of a single set of lines, so they may not be twins.

# How many trusted candidates are twin binaries?

Written on 30 December 2026, before the hidden-twin test was run on these stars. The three binaries found among them were already known.

**Correction.** The entry above said that the orbital elements of S489 may be wrong. A full fit to its spectra gives an eccentricity of 0.21 ± 0.03, against 0.49 ± 0.30 from Gaia, and a similar time of periastron. The two orbits agree within the Gaia errors. The fits for S229 and S725 also agree with Gaia.

## Method

- **Sample.** The 595 of the 1,100 stars with a Gaia dark probability of at least 0.9.
- **Found.** Period-confirmed stars: a matching period with a gain and margin of at least 10. There are 3 (S229, S489 and S725).
- **Missed.** `gaia_wobble/rvs_completeness.py` hides 4 twin binaries in the real spectra of each star. The orbit is drawn from the Gaia errors. The mass ratio is the near-equal one that gives the same photocentre orbit (0.97 to 1.0). The same search then looks for them.
- **Answer.** The fraction of twins is the number found divided by the sum of the recovery rates. The 95% range uses a binomial likelihood and a Jeffreys prior. The result will also be given for BP−RP up to 1.5 and above 1.5.

## Check of the method

The same test was run on the orbits of the 79 binaries of the third test, with twins hidden in control stars. It predicts 33.8 ± 3.0 recoveries. The real number is 39. A first version that used model spectra predicted only 19.5, because its lines were less sharp than real ones. The present version uses the star's own mean spectrum.

## Result

**The estimate in this section has been replaced.** See the correction below.

Run once on 30 December 2026 with the code in commit `32d0c06`. The search recovers 769 of 2,380 hidden twins.

| Trusted candidates | Stars | Found | Recovery | Twin fraction | 95% range |
|---|---:|---:|---:|---:|---:|
| **All** | 595 | 3 | 32% | **1.6%** | 0.4 to 4.2% |
| BP−RP up to 1.5 | 486 | 0 | 35% | 0% | 0 to 1.5% |
| BP−RP above 1.5 | 109 | 3 | 19% | 15% | 4 to 40% |

**About 1.6% of these trusted candidates are twin binaries, which is about 9 of 595 (3 to 25).** Three are identified, so about 6 more may be hidden in the list. They seem to be concentrated among the redder stars, but that rests on three stars.

## Limits

- The result applies to stars inside the limits of this search: G_RVS up to 12, periods of 30 to 2,000 days and masses below 20 Jupiter masses if dark. It does not cover the fainter candidates, which are the majority.
- No hidden twin was recovered in 308 of the 595 stars, mostly because their orbits are slow or their spectra are noisy. The fraction assumes that twins are equally common in those stars.
- Blue and red stars differ. Adding the two groups separately gives about 16 twins instead of 9, within the range above.
- In the check on known binaries the recovery was slightly underestimated (33.8 against 39). If the same holds here, the true fraction is slightly lower.
- Only near-equal twins are counted. Other false positives, such as blends with a third star, are not.

## Correction: use both searches

Written on 30 December 2026, after the result above was known. An outside review pointed out that the search for a period from the spectra alone is less sensitive than the search on the Gaia orbit, which had already been run on the same 595 stars. The estimate above ignored it.

The orbit search found 71% of the binaries injected for these stars. The same kind of injection predicted 71.0 flags for the 79 known binaries of the third test, and the real number was 68. `python -m gaia_wobble.rvs_fraction` gives the table:

| Trusted candidates | Stars | Confirmed | Recovery | Twin fraction | 95% range |
|---|---:|---:|---:|---:|---:|
| **All** | 595 | 3 | 72% | **0.7%** | 0.2 to 1.9% |
| BP−RP up to 1.5 | 486 | 0 | 76% | 0% | 0 to 0.7% |
| BP−RP above 1.5 | 109 | 3 | 53% | 5.2% | 1.5 to 14% |

**About 0.7% of these trusted candidates are twin binaries, which is about 4 of 595 (1 to 11).** This replaces the earlier 1.6%. The two ranges overlap.

- Recovery is the higher of the two rates for each star. The true rate for either search is at least that, so the fractions may be slightly high for this reason.
- The two rates come from different injections: model spectra for the orbit search and the star's own mean spectrum for the period search.
- S720 is flagged by the orbit search only. Its spectra do not show the Gaia period, and its score is low (13.8, or 6.9 without its best transit). It is not counted. Counting it would give 0.9% (0.3 to 2.2%).
- This choice of method was made after seeing the results. It was not registered in advance.
- The other limits above still apply.

# A trained network on real spectra

Written on 30 December 2026, before the network was run on any trusted candidate or on the stars of the third test. It was developed on control stars only.

## Method

- **Input.** The residual line profile of each transit is placed in an image by the separation that the Gaia orbit predicts. A twin binary draws a cross in this image. The network scores 24 images, one for each orbit drawn from the Gaia errors.
- **Training.** Real spectra of single stars, with twins hidden in half of the cases. Each trusted star is tested by networks that were not trained on it (five folds). S229, S489, S725 and S720 are left out.
- **Combined score.** A logistic regression joins the network with the score of the existing orbit search. It is fitted on training stars that the network has not seen.
- **Test.** Both methods score the same cases: 8 hidden twins and 8 single stars for each trusted star. Recovery is compared at a 1% false-alarm rate.

In development, 115 control stars were used for training and 57 for testing. At 1% false alarms the network found 59% and the existing search 67%. A combined score gave no clear gain (+2 points, 95% range −4 to +8). The final test has about four times as many training stars.

## Pass criteria

The combined score replaces the existing search only if all of these hold:

- it finds more hidden twins than the existing search, and the 95% range of the difference is above zero (bootstrap over stars),
- it does not find fewer among stars with BP−RP above 1.5,
- on the third-test stars it flags at least 68 of 79 binaries and at most 1 of 82 others.

The existing search is given its better result of two: one threshold for all stars, or a threshold for each star. The network alone is reported in the same way. The test is run once. If it fails, the existing search stays.

## Result

Run once on 30 December 2026 with the code in commit `e567933`. **The network fails, and the existing search stays.** The test used 591 trusted stars, with 4,728 hidden twins and 4,728 single stars.

| Hidden twins found at 1% false alarms | All | BP−RP up to 1.5 | BP−RP above 1.5 |
|---|---:|---:|---:|
| **Existing search** | **72.8%** | 75.2% | 62.0% |
| Network | 55.9% | 58.6% | 43.2% |
| Network and search combined | 71.7% | 74.0% | 61.1% |

| Criterion | Required | Result | |
|---|---|---:|---|
| Combined score against the search | gain with a 95% range above zero | −1.1 points (−2.3 to +0.6) | Fail |
| The same for BP−RP above 1.5 | no loss | −0.9 points | Fail |
| Third-test binaries flagged | at least 68 of 79 | 68 | Pass |
| Third-test others flagged | at most 1 of 82 | 1 | Pass |

- One threshold for all stars was the better result for the existing search. With a threshold for each star it finds 68.8%.
- The test also checks the recovery used for the corrected twin fraction. That was 71%, from model spectra. Twins made from the star's own spectrum give 73%.
- On the third-test stars the network alone ranks binaries about as well as the search (AUC 0.985 and 0.976). This was not a registered comparison, and most of those binaries are easy.
- A larger network or more training data might do better. This test does not rule that out.

Scores are in `survey/rvs_net_trusted.csv` and `survey/rvs_net_known.csv`. The trained weights are not stored.

# Where the trusted binaries are

Written on 30 December 2026, after all results above were known. This is an exploratory result, not a registered test.

The Gaia team selected a Gold sample of 1,800 companions ([arXiv:2612.06171](https://arxiv.org/abs/2612.06171)). It calls the 566 with a mass below 13 Jupiter masses as good as confirmed, because the twin-binary scenario can essentially be ruled out. That judgement rests on the brightness of the star for its colour and metallicity. The spectra give a separate check. `python -m gaia_wobble.rvs_fraction` gives the table, and the flags are in `survey/gaia_samples.csv`.

| Trusted candidates below 20 Jupiter masses | Stars | Confirmed | Twin fraction | 95% range |
|---|---:|---:|---:|---:|
| Gold sample | 500 | 0 | 0% | 0 to 0.7% |
| Not in the Gold sample | 95 | 3 | 4.1% | 1.2 to 11% |
| Metallicity used in the Gaia rating | 573 | 0 | 0% | 0 to 0.6% |
| Metallicity not used | 22 | 3 | 26% | 8 to 61% |

- **The Gold sample holds up.** 454 of the 566 companions below 13 Jupiter masses were searched, and none is a confirmed twin (95% limit 0.8%). S720 is a Gold star that the orbit search flags, but its spectra do not support a binary.
- **All three trusted binaries were rated without a metallicity.** The chance of this if metallicity did not matter is about 4 in 100,000 (Fisher exact test). The test was chosen after seeing the result, so this number is too optimistic.
- **A likely reason.** Metal-poor stars are fainter at a given colour. A metal-poor pair can therefore look like one normal star. Gaia gives a low metallicity for S489 (−0.94) and S725 (−0.60), but these values did not pass its quality limits.
- The group of 22 is small. Most of its stars are red, but no binary was found among the 91 red stars that were rated with a metallicity.

## Search for earlier reports

SIMBAD was available again on 30 December 2026. It lists 24 papers for S489 (Ross 445), 7 for S725 (PM J02570-1627) and 2 for S229 (UCAC4 691-064099). None of the titles reports a binary, and the full papers were not all read. The ESO, Keck HIRES, CADC, GALAH and LAMOST archives hold no spectrum of them. RAVE and VizieR were not available. The binaries therefore still rest on Gaia spectra alone.

Zhang ([arXiv:2612.45131](https://arxiv.org/abs/2612.45131)) already uses line shifts and line widths from Gaia epoch spectra of 21,554 stars to separate planets from twins. That paper does not name these three stars.

# Recovery measured again

Written on 31 December 2026, after the results above were known. The 72% recovery behind the 0.7% fraction came from injections that left out the leave-one-out rule. `python -m gaia_wobble.rvs_completeness orbit` hides 4 twins in each trusted star's own spectra and applies the complete rule. The orbit search then finds 63%, against 74% without leave-one-out. `python -m gaia_wobble.rvs_fraction` gives the corrected table:

| Trusted candidates | Stars | Confirmed | Recovery | Twin fraction | 95% range |
|---|---:|---:|---:|---:|---:|
| **All** | 595 | 3 | 64% | **0.8%** | 0.2 to 2.1% |
| BP−RP up to 1.5 | 486 | 0 | 68% | 0% | 0 to 0.8% |
| BP−RP above 1.5 | 109 | 3 | 44% | 6.3% | 1.8 to 16% |
| Gold sample | 500 | 0 | 63% | 0% | 0 to 0.8% |
| Not in the Gold sample | 95 | 3 | 69% | 4.6% | 1.3 to 12% |
| Metallicity used in the Gaia rating | 573 | 0 | 65% | 0% | 0 to 0.7% |
| Metallicity not used | 22 | 3 | 23% | 60% | 17 to 97% |

These numbers replace the ones in the two sections above. The limit for the 454 Gold companions below 13 Jupiter masses becomes 0.9%. The last row changes most, because most of those 22 stars are faint. It rests on three stars in a group that was chosen after the result was known.

# Test on stars rated without a metallicity

Written on 31 December 2026, before the spectra of these stars were downloaded or scored.

**Sample.** 36 trusted candidates below 20 Jupiter masses were rated without a metallicity and not searched. 31 of them meet the limits of the main search, apart from its brightness limit. Two have no RVS data and three have periods outside 30 to 2,000 days. The list is in `survey/faint_candidates.json`, which also holds 40 stars rated with a metallicity that are not used here.

**Sensitivity.** `python -m gaia_wobble.rvs_faint controls` hides twins in control stars with noise added to match each candidate. If all 31 were twins, 2.5 would be found. Only S1136 (80%) and S1138 (68%) have a recovery above 23%.

**Decision reversed.** The test was first dropped, because a twin fraction of 26% would give no detection about half of the time. The corrected recovery puts that fraction near 60%. No candidate had been scored at either point.

**Rules.**

- The main test uses S1136 and S1138 only. The search and thresholds are those in `survey/rvs_faint_controls.csv`, and each star is scored once.
- **Supported** if at least one of the two is flagged. The chance is 69% for a twin fraction of 60%, 35% for 26%, and at most about 5% for 0.8%, including false alarms.
- **Not supported** if neither is flagged. This does not rule the idea out, because it happens 31% of the time at a fraction of 60%.
- The other 29 stars are also scored and published. Up to 0.6 false alarms are expected among them, so a flag there is not counted.
- For a flagged star, the decoy orbit and the period from the spectra alone are reported.

## Result

Run once on 31 December 2026 with the code in commit `17aeaec`. **The idea is not supported.** Neither S1136 nor S1138 is flagged. Both score 0.0, against thresholds of 6.85 and 6.57, and their spectra show no period that matches Gaia.

None of the other 29 stars is flagged either, and there are no decoy flags. This adds little, because the search would find fewer than 1.1 twins among them if all were twins.

All 53 searched stars without a metallicity together give 3 confirmed twins and a fraction of 40% (11% to 89%). This includes the 3 stars that suggested the idea, so it is too high if that was chance. Whether twins are common in this group remains open. Scores are in `survey/rvs_faint_targets.csv`.
