# RiverMAE

Self-supervised masked transformer for HEC-RAS river cross-sections.

**Research question:** can one transformer, pretrained by hiding parts of river
cross-sections, fill in missing sections, find survey errors and detect bank
stations better than simple methods, on rivers it has never seen?

**Status:** Phases 4 (the transformer), 5 (uncertainty) and 6 (survey errors) are done on
terrain-based data, with one seed. For missing sections, the model is a little better than
linear interpolation. Its 90% ranges cover 87 to 88% on a new watershed. For survey errors,
simple rules are as good or better. Phase 7 (bank detection) stopped after its first check,
because the bank labels were very likely made by software. Surveyed data is still missing.

## Results

| Task | Baselines | RiverMAE |
|---|---|---|
| A. Generate a missing section | See below | See below |
| B. Find survey errors | See below (best) | See below |
| C. Detect bank stations | Not measured, labels are not usable | Not measured, labels are not usable |

### Task A: one hidden section

180 test rivers, 3018 sections. Lower is better. Brackets show 95% intervals from a
bootstrap over rivers. Full tables: [test](results/phase4_model_test.md),
[validation](results/phase4_model_validation.md).

| Method | Elevation RMSE (m), mean | Lowest bed error (m), mean | Conveyance error (share), median |
|---|---|---|---|
| Copy the nearest section | 1.86 [1.73, 2.01] | 0.99 [0.91, 1.07] | 1.27 [1.14, 1.37] |
| Linear interpolation | 1.25 [1.15, 1.35] | 0.41 [0.38, 0.44] | 0.33 [0.30, 0.37] |
| Linear, lowest points matched | 1.25 [1.16, 1.36] | 0.33 [0.30, 0.36] | 0.33 [0.31, 0.38] |
| PCA + Gaussian process | 1.36 [1.25, 1.49] | 0.41 [0.37, 0.46] | 0.36 [0.34, 0.40] |
| **RiverMAE** (one seed) | 1.18 [1.09, 1.28] | 0.33 [0.30, 0.36] | 0.32 [0.29, 0.34] |

The brackets overlap because rivers differ a lot. Comparing every river with itself is
fairer: RiverMAE is 0.070 m [0.058, 0.082] better than linear interpolation in elevation,
about 6%. At the bed it is only 0.005 m [0.001, 0.009] better than linear interpolation
with the lowest points matched, which has no practical value. With two or three hidden
sections, some of the area and conveyance differences are ties.

![RiverMAE and the baselines on the test rivers](results/phase4_model_test.png)

**The test rivers were used twice.** The first version predicted beds that were too high
([its results](results/phase4_first_version_test.md)). The cause was found on validation
rivers and fixed with a separate output for the lowest level, which was planned from the
start but missing. The test rivers were then scored again.

These sections come from terrain data with a channel drawn by software, so the results
are about the shape of the terrain, not about real riverbeds.

## How the model works

1. Nine neighbouring sections form a window. Each section becomes 64 points and 4 widths.
   These points alone cost 0.075 m of RMSE, so they do not limit the result.
2. The hidden numbers are deleted. Only then are the slope of the river and the scale
   computed, so they cannot contain the answer. A test replaces hidden numbers by NaN and
   checks that nothing changes.
3. Points are grouped into patches of 8. The encoder reads the visible patches only, and a
   small decoder fills in the hidden ones. The model has about 2.3 million parameters.
4. The output is a correction to linear interpolation. An untrained model is therefore
   exactly as good as linear interpolation, and training can only move away from it.
5. Hidden patches are also told how high the visible neighbours are at the same distance in
   metres from the channel.

![Training history](results/phase4_training.png)

### Which parts are needed

Compared on validation rivers, one seed ([numbers](results/phase4_model_validation.md)):

| Change | Elevation RMSE, one hidden section |
|---|---|
| Hide whole sections only, no stretches or random patches | 0.009 m [0.006, 0.011] better |
| No distance along the river | Not measured yet |
| No view at equal metres from the channel | Not measured yet |
| 50% and 25% of the training rivers | Not measured yet |

Mixing three ways of hiding did not help this task. The main model still uses the mix,
because error detection needs a model that can fill in parts of a section.

### Where it fails

![Ten worst sections](results/phase4_worst.png)

The worst sections lie in high valleys and look unlike both neighbours: a side of the
valley ends much higher or further away than the neighbours suggest. Linear interpolation
fails on the same sections (85% of the worst 5% are shared), so the information is mostly
missing from the neighbours. Numbers: [phase4_worst.json](results/phase4_worst.json).

## How sure is the model?

Every prediction comes with a range that should contain the truth at 90% of the places.
Its size is set on 609 calibration rivers and checked on the 180 test rivers
([all numbers](results/phase5_uncertainty.md)). One section hidden:

| Method | Truth inside the range | Mean width (m) | Rivers with less than 80% inside |
|---|---|---|---|
| **RiverMAE**, calibrated | 87.3% [86.3, 88.4] | 3.48 | 13.3% |
| RiverMAE, same width everywhere | 82.5% [80.4, 84.4] | 2.99 | 38.3% |
| Gaussian process, its own ranges | 88.6% [86.8, 90.3] | 4.48 | 22.8% |
| Gaussian process, calibrated | 81.2% [78.9, 83.5] | 3.38 | 40.6% |

![Coverage of the ranges](results/phase5_coverage.png)

**The target of 90% is missed.** The method assumes that new rivers are like the
calibration rivers. Within one watershed that holds, and 90.3% is covered. The test
watershed is different, and the average error there is 0.91 m instead of 0.65 m.

What the guarantee says: for a random place in a random section of a new river *of the same
kind*, the chance to be inside is at least 90%. It does not promise 90% for each river, for
each section, or for another region. A range for a whole section at once is much wider:
7.94 m, and 83.5% of the test sections lie completely inside.

![Examples of ranges](results/phase5_examples.png)

## Task B: finding mistakes in surveys

**All mistakes here are synthetic.** They were put into 3018 clean test sections on
purpose. Limits were chosen on validation rivers for 5 false alarms per 100 clean sections.
The table shows the share of mistakes found ([all numbers](results/phase6_survey_errors.md)).

| Mistake | Spike rule | Linear interpolation | RiverMAE |
|---|---|---|---|
| Wrong digit | **55.6%** | 44.3% | 47.0% |
| Swapped digits | **64.4%** | 48.2% | 54.3% |
| Missing decimal point | 100% | 100% | 100% |
| Whole section shifted | does not apply | 52.4% | 51.1% (tie) |
| Feet and metres mixed up | does not apply | 100% | 100% |
| False alarms per 100 clean sections, single values | **2.6** | 7.7 | 7.1 |

![Precision and recall](results/phase6_survey_errors.png)

**A simple rule beats the transformer at finding mistyped values.** The spike rule compares
a point with the two points beside it and needs no model. RiverMAE is better than linear
interpolation there, but for shifted sections it is only a tie. The tool should therefore
use the spike rule for single values and linear interpolation for shifted sections.

No method finds a single wrong value below 0.5 m, and the overall numbers depend on how many
mistakes are that small. The points here lie close together, because they come from terrain
data. In a real survey with few points, the spike rule may be weaker. Not measured yet.
The checks only flag. They never change a value.

## Task C: why there is no bank detection result

The bank stations in the Texas files were very likely set by software, not by a person
looking at the river ([evidence](results/phase7_bank_labels.md)):

- In 84.8% of 44860 sections, one water level explains both banks. If one bank is moved by
  1 to 3 points, this drops to 23.1%.
- The level fits the computed 10-year flood: the median difference is 0.02 m. In 37.4% of
  the sections, both banks are exactly the edge of that flood. For the 25-year flood it is 8.2%.
- The channel itself is not measured either. All 39812 sections that come with a model
  description say "Field data contains a calculated trapezoidal channel".

![Banks at the edge of a computed flood](results/phase7_bank_labels.png)

A model trained on these labels would learn to guess a flood level. A good score would look
like bank detection and would not be. Task C needs sections with banks placed by a
surveyor. The same limit applies to the lowest bed level in Task A: it measures how
well a method copies a calculated channel.

## Geometry code checked on real files

One FEMA watershed in Texas (HUC8 12090301), from
[results/phase1_checks.json](results/phase1_checks.json):

| Check | Result |
|---|---|
| Files identical after reading and writing | 2455 of 2455 |
| Cross-sections read | 45847 (includes 76 leftover backup files) |
| Flow area within 1% of HEC-RAS | 99.8% of 248100 rows |
| Conveyance within 1% of HEC-RAS | 96.0% of 248100 rows |

The comparison leaves out sections with ineffective areas, obstructions or levees,
and rows with a slope below 0.0001. These files contain no bridges, so keeping
bridges unchanged is tested only on a small synthetic file.

## Data

See the [data report](results/phase2_data_report.md). Rivers are split by watershed, and
[data/splits.csv](data/splits.csv) lists the split of every river. In the Texas data the
bottom of the channel looks drawn by software, so it cannot show how well a method
predicts a real riverbed.

![Six training cross-sections](results/phase2_six_sections.png)

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest
```

To repeat the work on real files, download the archive listed in
[data/MANIFEST.csv](data/MANIFEST.csv) into `data/raw/ble_12090301/`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\check_geometry.py data\raw\ble_12090301\12090301_Models.zip
.\.venv\Scripts\python.exe scripts\build_dataset.py
.\.venv\Scripts\python.exe scripts\run_baselines.py validation
.\.venv\Scripts\python.exe scripts\run_baselines.py test
.\.venv\Scripts\python.exe scripts\plot_baselines.py
.\.venv\Scripts\python.exe scripts\train_mae.py overfit
.\.venv\Scripts\python.exe scripts\train_mae.py main
.\.venv\Scripts\python.exe scripts\train_mae.py ablations
.\.venv\Scripts\python.exe scripts\run_model.py validation
.\.venv\Scripts\python.exe scripts\run_model.py test
.\.venv\Scripts\python.exe scripts\plot_model.py
.\.venv\Scripts\python.exe scripts\run_uncertainty.py
.\.venv\Scripts\python.exe scripts\plot_uncertainty.py
.\.venv\Scripts\python.exe scripts\run_survey_errors.py
.\.venv\Scripts\python.exe scripts\plot_survey_errors.py
.\.venv\Scripts\python.exe scripts\check_banks.py data\raw\ble_12090301\12090301_Models.zip
```
