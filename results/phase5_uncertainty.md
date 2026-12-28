# Ranges around the predictions

Made by `scripts/run_uncertainty.py`. Do not edit by hand. Each river counts once.
Target: 90% covered. Calibrated on 609 calibration rivers, checked on 180 test rivers.

## Share of places inside the range (mean over test rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| RiverMAE, calibrated | 0.873 [0.863, 0.884] | 0.876 [0.863, 0.887] | 0.884 [0.872, 0.895] |
| RiverMAE, calibrated, same width everywhere | 0.825 [0.804, 0.844] | 0.818 [0.797, 0.839] | 0.814 [0.792, 0.835] |
| Gaussian process, calibrated | 0.812 [0.789, 0.835] | 0.809 [0.784, 0.832] | 0.802 [0.776, 0.827] |
| Gaussian process, its own ranges | 0.886 [0.868, 0.903] | 0.876 [0.856, 0.894] | 0.858 [0.835, 0.880] |

## Mean width of the range in metres, top to bottom

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| RiverMAE, calibrated | 3.48 [3.27, 3.71] | 3.96 [3.72, 4.22] | 4.45 [4.18, 4.74] |
| RiverMAE, calibrated, same width everywhere | 2.99 [2.99, 2.99] | 3.25 [3.25, 3.25] | 3.51 [3.51, 3.51] |
| Gaussian process, calibrated | 3.38 [3.35, 3.42] | 3.69 [3.65, 3.73] | 4.00 [3.95, 4.04] |
| Gaussian process, its own ranges | 4.48 [4.44, 4.52] | 4.70 [4.65, 4.75] | 4.86 [4.81, 4.92] |

## Why the test rivers miss the target

| Hidden | Covered, same watershed | Covered, test watershed | Mean error, calibration (m) | Mean error, test (m) |
|---|---|---|---|---|
| 1 | 0.903 | 0.873 | 0.65 | 0.91 |
| 2 | 0.904 | 0.876 | 0.72 | 1.01 |
| 3 | 0.903 | 0.884 | 0.77 | 1.10 |

Same watershed: calibrated on half of the calibration rivers, checked on the
other half, 50 times. The guarantee needs new rivers that are like the calibration
rivers. The test rivers lie in another watershed, and the errors there are larger.

## Single rivers

The average is not a promise for every river.

| Method | Hidden | Rivers with less than 80% covered | Worst tenth: covered below |
|---|---|---|---|
| RiverMAE, calibrated | 1 | 13.3% | 0.778 |
| RiverMAE, calibrated | 2 | 12.6% | 0.794 |
| RiverMAE, calibrated | 3 | 10.8% | 0.792 |
| RiverMAE, calibrated, same width everywhere | 1 | 38.3% | 0.624 |
| RiverMAE, calibrated, same width everywhere | 2 | 38.3% | 0.630 |
| RiverMAE, calibrated, same width everywhere | 3 | 39.8% | 0.589 |
| Gaussian process, calibrated | 1 | 40.6% | 0.611 |
| Gaussian process, calibrated | 2 | 39.4% | 0.591 |
| Gaussian process, calibrated | 3 | 42.2% | 0.547 |
| Gaussian process, its own ranges | 1 | 22.8% | 0.732 |
| Gaussian process, its own ranges | 2 | 25.1% | 0.705 |
| Gaussian process, its own ranges | 3 | 28.3% | 0.655 |

## Coverage by height of the river (RiverMAE, thirds of the test rivers)

| Hidden | Flat | Medium | High |
|---|---|---|---|
| 1 | 0.897 [0.880, 0.914] | 0.870 [0.853, 0.888] | 0.851 [0.835, 0.867] |
| 2 | 0.884 [0.862, 0.907] | 0.877 [0.854, 0.898] | 0.866 [0.850, 0.881] |
| 3 | 0.903 [0.880, 0.923] | 0.884 [0.864, 0.902] | 0.864 [0.844, 0.882] |

## Ranges that contain a whole section, at all 200 places at once

| Method | Hidden | Sections completely inside | Mean width (m) |
|---|---|---|---|
| RiverMAE, calibrated | 1 | 0.835 [0.812, 0.857] | 7.94 [7.45, 8.44] |
| RiverMAE, calibrated | 2 | 0.854 [0.830, 0.877] | 8.81 [8.27, 9.38] |
| RiverMAE, calibrated | 3 | 0.873 [0.853, 0.893] | 9.65 [9.05, 10.29] |
| Gaussian process, calibrated | 1 | 0.787 [0.749, 0.824] | 8.23 [8.15, 8.31] |
| Gaussian process, calibrated | 2 | 0.793 [0.756, 0.829] | 8.67 [8.58, 8.76] |
| Gaussian process, calibrated | 3 | 0.785 [0.745, 0.824] | 9.04 [8.93, 9.15] |

## Choice of the shape, on validation rivers only

| Shape | Hidden | Covered | Mean width (m) |
|---|---|---|---|
| constant | 1 | 0.907 | 3.59 |
| scale_and_place | 1 | 0.908 | 3.55 |
| scale_place_and_disagreement | 1 | 0.909 | 3.52 |
| constant | 2 | 0.908 | 3.91 |
| scale_and_place | 2 | 0.908 | 3.86 |
| scale_place_and_disagreement | 2 | 0.909 | 3.87 |
| constant | 3 | 0.909 | 4.18 |
| scale_and_place | 3 | 0.910 | 4.13 |
| scale_place_and_disagreement | 3 | 0.909 | 4.09 |
