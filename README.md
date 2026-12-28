# RiverMAE

River models in HEC-RAS are built from surveyed cross-sections, and some of them are often
missing. The usual answer is to interpolate linearly between the neighbours, which ignores
everything else that is known about the river. This project asks whether a small transformer,
trained by hiding parts of cross-sections, does better on rivers it has never seen.

**Short answer:** a little. Its elevation error is 6% lower than that of linear
interpolation. For finding survey mistakes, a simple rule is better than the transformer.

![RiverMAE and the baselines on the test rivers](results/phase4_model_test.png)

## Main results

One hidden section, 180 test rivers from a watershed that was not used for training,
3018 sections, one seed. Lower is better. Brackets: 95% interval over rivers.

| Method | Elevation RMSE (m) | Lowest bed error (m) | Conveyance error (%) |
|---|---|---|---|
| Copy the nearest section | 1.86 [1.73, 2.01] | 0.99 [0.91, 1.07] | 127 [114, 137] |
| Linear interpolation | 1.25 [1.15, 1.35] | 0.41 [0.38, 0.44] | 33 [30, 37] |
| Linear, lowest points matched | 1.25 [1.16, 1.36] | 0.33 [0.30, 0.36] | 33 [31, 38] |
| PCA + Gaussian process | 1.36 [1.25, 1.49] | 0.41 [0.37, 0.46] | 36 [34, 40] |
| **RiverMAE** | 1.18 [1.09, 1.28] | 0.33 [0.30, 0.36] | 32 [29, 34] |

Elevation and bed errors are means over rivers, conveyance errors are medians at half depth.
Each river compared with itself: RiverMAE is 0.070 m [0.058, 0.082] better than
linear interpolation. At the bed it is 0.005 m better than the best baseline, which has no
practical value. With 2 or 3 hidden sections, some hydraulic differences are ties
([all tables](results/phase4_model_test.md)).

**The test rivers were used twice.** The first version predicted beds that were too high
(0.42 m error, [its results](results/phase4_first_version_test.md)). The cause was found on
validation rivers and fixed with a separate output for the lowest level. That output was planned
from the start, but missing.

| Question | Answer | Details |
|---|---|---|
| A. Generate a missing section? | 6% better than linear interpolation | [numbers](results/phase4_model_test.md) |
| Can its 90% ranges be trusted? | 87.3% covered in a new watershed, 90.3% in a known one | [numbers](results/phase5_uncertainty.md) |
| B. Find survey mistakes? | A simple rule is better | [numbers](results/phase6_survey_errors.md) |
| C. Detect bank stations? | Not measured: the labels were very likely made by software | [evidence](results/phase7_bank_labels.md) |

The [report](report/report.pdf) explains everything on 4 pages.

## How it works

1. **Read.** Nine neighbouring sections form a window. Each becomes 64 points and 4 widths. These
   points alone cost 0.075 m of RMSE, so they do not limit the result.
2. **Hide.** Hidden numbers are deleted first. Only then are the slope of the river and the scale
   computed. A test replaces hidden numbers by NaN and checks that no prediction changes.
3. **Fill in.** The encoder of the transformer reads the visible patches only, and a small decoder
   fills in the hidden ones (2.3 million parameters). The output is a correction to linear
   interpolation, so an untrained model equals linear interpolation.
4. **Add a range.** Split conformal prediction sets the size of the ranges on 609
   calibration rivers. Each river has the same weight, because its sections are not independent.
5. **Check.** Whole watersheds are kept apart, and intervals come from drawing whole rivers.

### Ranges

| Method | Truth inside (%) | Mean width (m) | Rivers with less than 80% inside |
|---|---|---|---|
| **RiverMAE**, calibrated | 87.3 [86.3, 88.4] | 3.48 | 13% |
| RiverMAE, same width everywhere | 82.5 [80.4, 84.4] | 2.99 | 38% |
| Gaussian process, its own ranges | 88.6 [86.8, 90.3] | 4.48 | 23% |
| Gaussian process, calibrated | 81.2 [78.9, 83.5] | 3.38 | 41% |

The target was 90%. It is missed on the test rivers, because the method assumes new rivers that are
like the calibration rivers. The test watershed is different: the mean error is 0.91 m there and
0.65 m at home.

![Examples of ranges](results/phase5_examples.png)

### Survey mistakes

All mistakes are **synthetic** and were put into clean test sections. Share found:

| Synthetic mistake | Spike rule | Linear interpolation | RiverMAE |
|---|---|---|---|
| Wrong digit | 56% | 44% | 47% |
| Swapped digits | 64% | 48% | 54% |
| Missing decimal point | 100% | 100% | 100% |
| Level shift | - | 52% | 51% |
| Feet and metres | - | 100% | 100% |
| False alarms per 100 clean sections, single values | 2.6 | 7.7 | 7.1 |

The spike rule compares a point with the two points beside it. The checks only flag, they never
change a value.

### Where it fails

![Ten worst sections](results/phase4_worst.png)

The worst sections lie in high valleys and look unlike both neighbours. Linear interpolation fails on
the same ones: 85% of the worst 5% are shared.

### Which parts are needed

Hiding only whole sections during training was 0.009 m better on validation rivers than the mix of
three ways that the main model uses. Not measured yet: the effect of the distance along the river, of
the view at equal metres from the channel, and of fewer training rivers, and the spread over 3 seeds.

## The tool

A small app for the browser that runs on your own computer:

1. **Check:** simple rules flag suspicious values and sections. They never change a value.
2. **Surveys:** read surveyed sections from Excel, and compare them with the file.
3. **Missing sections:** the model suggests sections where the distance is long, with a 90% range.
4. **Save:** you accept or reject every suggestion. Only accepted ones are written, into a **new**
   file, together with a log of all decisions.

Generated sections carry the text "GENERATED BY RIVERMAE. NOT SURVEYED. CHECK BEFORE USE." in their
description. The tool uses the model for missing sections only, because the simple rules were as good or
better at finding mistakes. Missing bank stations are flagged, not guessed.

The app runs without PyTorch. The exported model gives the same results as PyTorch within 1 mm on
16863 predictions, and needs 6 ms per gap on the processor
([numbers](results/phase8_onnx.json)).

The Excel sheet needs one row per point, with the columns `River`, `Reach`, `River Station`, `Station`
and `Elevation`, in the units of the geometry file. `Left Bank` and `Right Bank` are optional for
sections that are already in the file.

**Not measured yet:** no output file has been opened in HEC-RAS so far. The steps are in the
[checklist](report/hecras_checklist.md).

## How to run it

Windows PowerShell, Python 3.11. Training takes about 35 minutes on 2 processor cores.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pytest
```

Download the archive listed in [data/MANIFEST.csv](data/MANIFEST.csv) into
`data/raw/ble_12090301/`. Then, in this order:

```powershell
$py = ".\.venv\Scripts\python.exe"
$zip = "data\raw\ble_12090301\12090301_Models.zip"
& $py scripts\check_geometry.py $zip
& $py scripts\build_dataset.py
& $py scripts\run_baselines.py validation
& $py scripts\run_baselines.py test
& $py scripts\train_mae.py overfit
& $py scripts\train_mae.py main
& $py scripts\train_mae.py ablations
& $py scripts\run_model.py validation
& $py scripts\run_model.py test
& $py scripts\plot_model.py
& $py scripts\run_uncertainty.py
& $py scripts\plot_uncertainty.py
& $py scripts\run_survey_errors.py
& $py scripts\plot_survey_errors.py
& $py scripts\check_banks.py $zip
& $py -m pip install onnx onnxscript
& $py scripts\export_onnx.py
& $py -m pip install reportlab
& $py scripts\build_report.py
```

Start the tool with `& $py -m streamlit run rivermae\app\main.py`. It needs the exported model.

`build_report.py` writes this file and the report. Do not edit them by hand: change the templates in
`report/`.

## Data and licences

- **Source:** FEMA Base Level Engineering models for the Lower Colorado-Cummins watershed in Texas
  (HUC8 12090301), from the [estBFE Viewer](https://webapps.usgs.gov/infrm/estBFE/). After cleaning:
  2329 rivers and 38349 sections ([data report](results/phase2_data_report.md)).
- **Terms:** FEMA offers the data to the public for free download. No licence text was found, so the
  models are not included here. Read the disclaimer of the viewer before you use them.
- **Geometry code:** 2455 of 2455 files are identical after reading and writing. Flow area
  agrees with HEC-RAS within 1% for 99.8% of 248100 rows, conveyance for
  96.0% ([checks](results/phase1_checks.json)).
- **Libraries:** only free and open-source ones.

## Limitations

- **All rivers are in one region of Texas.** Nothing here was tested on Indian rivers, or on any other
  region.
- **The sections come from terrain data, not from surveys.** They may miss the riverbed under water.
- **The channel is calculated.** All 39812 sections with a model description say that it is a
  calculated trapezoid. The bed error shows how well a method copies that shape.
- **The bank stations follow a computed 10-year flood.** They also decide which parts of two sections
  are matched with each other, for all methods.
- **One seed.** The spread over seeds is not measured yet.
- **Survey mistakes are synthetic,** and the points lie closer together than in many field surveys.
- **Generated sections do not replace a survey.** They are suggestions for an engineer to check.

## Differences from my earlier internship tool

My earlier tool updated HEC-RAS geometry files from an Excel survey with fixed rules. This project is
written from scratch, and contains no code or data from that work.

| | Earlier tool | This project |
|---|---|---|
| Missing section | Copies the nearest section | Predicts it from up to 8 neighbours, with a range |
| Reach lengths of a new section | Copied, so the river became longer | The distance is split between both sections |
| Order of stations | Not really checked | Checked, equal stations allowed |
| Missing bank stations | First and last point, silently | Flagged for review |
| Survey mistakes | Not checked | Flagged, never changed |
| Result file | Updates the file, after a backup | Always a new file, with a log of decisions |
| Evidence | None | Tested on unseen rivers against baselines |

The multi-row "WRD" Excel layout of the earlier tool is not supported.
