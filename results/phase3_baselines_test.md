# Baselines on the test rivers

Made by `scripts/run_baselines.py`. Do not edit by hand. Each river counts once.
95% intervals in brackets, from drawing whole rivers again. Lower is better.
Area and conveyance errors are shares: 0.30 means 30% off, at half of the full depth.

## rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 1.252 [1.155, 1.355] | 1.389 [1.272, 1.519] | 1.497 [1.391, 1.612] |
| linear_lowest | 1.254 [1.157, 1.356] | 1.390 [1.273, 1.521] | 1.498 [1.391, 1.614] |
| nearest | 1.863 [1.727, 2.008] | 2.051 [1.905, 2.207] | 2.307 [2.160, 2.482] |
| pca_gp | 1.364 [1.248, 1.486] | 1.487 [1.362, 1.630] | 1.619 [1.493, 1.765] |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.674 [0.626, 0.726] | 0.774 [0.707, 0.846] | 0.853 [0.778, 0.934] |
| linear_lowest | 0.683 [0.634, 0.734] | 0.783 [0.714, 0.856] | 0.858 [0.782, 0.939] |
| nearest | 1.288 [1.209, 1.369] | 1.466 [1.373, 1.561] | 1.747 [1.637, 1.874] |
| pca_gp | 0.798 [0.726, 0.874] | 0.910 [0.817, 1.010] | 1.009 [0.911, 1.120] |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.412 [0.382, 0.443] | 0.501 [0.448, 0.558] | 0.596 [0.523, 0.679] |
| linear_lowest | 0.333 [0.304, 0.365] | 0.439 [0.384, 0.498] | 0.546 [0.473, 0.630] |
| nearest | 0.988 [0.909, 1.067] | 1.186 [1.093, 1.282] | 1.509 [1.388, 1.641] |
| pca_gp | 0.410 [0.368, 0.456] | 0.544 [0.475, 0.618] | 0.660 [0.574, 0.749] |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.281 [0.262, 0.304] | 0.317 [0.278, 0.353] | 0.381 [0.339, 0.440] |
| linear_lowest | 0.281 [0.263, 0.310] | 0.318 [0.290, 0.360] | 0.380 [0.344, 0.440] |
| nearest | 0.904 [0.818, 0.972] | 1.108 [1.027, 1.229] | 1.444 [1.212, 1.581] |
| pca_gp | 0.328 [0.304, 0.347] | 0.353 [0.336, 0.381] | 0.410 [0.379, 0.462] |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.328 [0.302, 0.373] | 0.362 [0.343, 0.418] | 0.457 [0.397, 0.499] |
| linear_lowest | 0.332 [0.306, 0.376] | 0.365 [0.346, 0.417] | 0.451 [0.393, 0.492] |
| nearest | 1.275 [1.135, 1.367] | 1.587 [1.377, 1.760] | 2.281 [2.038, 2.497] |
| pca_gp | 0.363 [0.345, 0.402] | 0.419 [0.387, 0.447] | 0.465 [0.434, 0.556] |

## Difference from linear, on the same rivers

Below zero is better than linear. If the interval includes 0, it is a tie.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| nearest | rmse_m (mean) | +0.610 [+0.547, +0.683] | +0.662 [+0.594, +0.732] | +0.810 [+0.725, +0.911] |
| nearest | channel_rmse_m (mean) | +0.613 [+0.551, +0.675] | +0.692 [+0.618, +0.767] | +0.894 [+0.808, +0.995] |
| nearest | bed_error_m (mean) | +0.576 [+0.498, +0.649] | +0.685 [+0.607, +0.768] | +0.913 [+0.813, +1.020] |
| nearest | area_error_50% (median) | +0.558 [+0.507, +0.630] | +0.712 [+0.634, +0.853] | +0.936 [+0.791, +1.109] |
| nearest | conveyance_error_50% (median) | +0.830 [+0.729, +0.940] | +1.103 [+0.919, +1.325] | +1.488 [+1.309, +1.871] |
| linear_lowest | rmse_m (mean) | +0.001 [+0.001, +0.002] | +0.001 [+0.001, +0.002] | +0.001 [+0.000, +0.001] |
| linear_lowest | channel_rmse_m (mean) | +0.009 [+0.005, +0.013] | +0.009 [+0.005, +0.013] | +0.005 [+0.000, +0.009] |
| linear_lowest | bed_error_m (mean) | -0.079 [-0.097, -0.063] | -0.063 [-0.078, -0.049] | -0.050 [-0.063, -0.037] |
| linear_lowest | area_error_50% (median) | +0.001 [-0.000, +0.001] | +0.001 [-0.000, +0.002] | -0.000 [-0.001, +0.000] |
| linear_lowest | conveyance_error_50% (median) | +0.001 [-0.001, +0.001] | +0.002 [-0.000, +0.003] | -0.000 [-0.000, +0.001] |
| pca_gp | rmse_m (mean) | +0.112 [+0.072, +0.156] | +0.098 [+0.056, +0.141] | +0.122 [+0.071, +0.177] |
| pca_gp | channel_rmse_m (mean) | +0.123 [+0.080, +0.177] | +0.136 [+0.088, +0.188] | +0.156 [+0.098, +0.220] |
| pca_gp | bed_error_m (mean) | -0.002 [-0.031, +0.027] | +0.042 [+0.011, +0.076] | +0.064 [+0.029, +0.101] |
| pca_gp | area_error_50% (median) | +0.022 [+0.005, +0.033] | +0.030 [+0.013, +0.040] | +0.027 [+0.015, +0.043] |
| pca_gp | conveyance_error_50% (median) | +0.013 [+0.002, +0.033] | +0.033 [+0.016, +0.049] | +0.023 [+0.009, +0.058] |

## Uncertainty of the Gaussian process (target: 0.90 covered)

| Hidden | Covered | Mean width of the range (m) |
|---|---|---|
| 1 | 0.886 | 4.48 |
| 2 | 0.876 | 4.70 |
| 3 | 0.858 | 4.86 |
