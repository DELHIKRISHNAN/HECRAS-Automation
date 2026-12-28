# RiverMAE against the baselines on the test rivers

Made by `scripts/run_model.py`. Do not edit by hand. Each river counts once.
95% intervals in brackets, from drawing whole rivers again. Lower is better.

## rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.863 [1.727, 2.008] | 2.051 [1.905, 2.207] | 2.307 [2.160, 2.482] |
| linear | 1.252 [1.155, 1.355] | 1.389 [1.272, 1.519] | 1.497 [1.391, 1.612] |
| linear_lowest | 1.254 [1.157, 1.356] | 1.390 [1.273, 1.521] | 1.498 [1.391, 1.614] |
| pca_gp | 1.364 [1.248, 1.486] | 1.487 [1.362, 1.630] | 1.619 [1.493, 1.765] |
| main_42 | 1.179 [1.087, 1.276] | 1.296 [1.189, 1.418] | 1.404 [1.303, 1.516] |
| best possible with 64 points | 0.075 | | |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.288 [1.209, 1.369] | 1.466 [1.373, 1.561] | 1.747 [1.637, 1.874] |
| linear | 0.674 [0.626, 0.726] | 0.774 [0.707, 0.846] | 0.853 [0.778, 0.934] |
| linear_lowest | 0.683 [0.634, 0.734] | 0.783 [0.714, 0.856] | 0.858 [0.782, 0.939] |
| pca_gp | 0.798 [0.726, 0.874] | 0.910 [0.817, 1.010] | 1.009 [0.911, 1.120] |
| main_42 | 0.637 [0.591, 0.684] | 0.733 [0.669, 0.799] | 0.799 [0.729, 0.874] |
| best possible with 64 points | 0.031 | | |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.988 [0.909, 1.067] | 1.186 [1.093, 1.282] | 1.509 [1.388, 1.641] |
| linear | 0.412 [0.382, 0.443] | 0.501 [0.448, 0.558] | 0.596 [0.523, 0.679] |
| linear_lowest | 0.333 [0.304, 0.365] | 0.439 [0.384, 0.498] | 0.546 [0.473, 0.630] |
| pca_gp | 0.410 [0.368, 0.456] | 0.544 [0.475, 0.618] | 0.660 [0.574, 0.749] |
| main_42 | 0.423 [0.392, 0.456] | 0.538 [0.484, 0.596] | 0.637 [0.562, 0.719] |
| best possible with 64 points | 0.000 | | |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.904 [0.818, 0.972] | 1.108 [1.027, 1.229] | 1.444 [1.212, 1.581] |
| linear | 0.281 [0.262, 0.304] | 0.317 [0.278, 0.353] | 0.381 [0.339, 0.440] |
| linear_lowest | 0.281 [0.263, 0.310] | 0.318 [0.290, 0.360] | 0.380 [0.344, 0.440] |
| pca_gp | 0.328 [0.304, 0.347] | 0.353 [0.336, 0.381] | 0.410 [0.379, 0.462] |
| main_42 | 0.268 [0.248, 0.301] | 0.300 [0.282, 0.333] | 0.357 [0.328, 0.403] |
| best possible with 64 points | 0.010 | | |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.275 [1.135, 1.367] | 1.587 [1.377, 1.760] | 2.281 [2.038, 2.497] |
| linear | 0.328 [0.302, 0.373] | 0.362 [0.343, 0.418] | 0.457 [0.397, 0.499] |
| linear_lowest | 0.332 [0.306, 0.376] | 0.365 [0.346, 0.417] | 0.451 [0.393, 0.492] |
| pca_gp | 0.363 [0.345, 0.402] | 0.419 [0.387, 0.447] | 0.465 [0.434, 0.556] |
| main_42 | 0.308 [0.287, 0.339] | 0.361 [0.340, 0.391] | 0.434 [0.381, 0.494] |
| best possible with 64 points | 0.011 | | |

## Paired difference from linear, on the same rivers

Below zero is better than linear. A tie means that the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.074 [-0.087, -0.060] better | -0.092 [-0.111, -0.075] better | -0.093 [-0.116, -0.071] better |
| main_42 | channel_rmse_m (mean) | -0.038 [-0.047, -0.029] better | -0.042 [-0.054, -0.029] better | -0.054 [-0.070, -0.038] better |
| main_42 | bed_error_m (mean) | +0.011 [+0.001, +0.021] worse | +0.037 [+0.020, +0.054] worse | +0.041 [+0.019, +0.063] worse |
| main_42 | area_error_50% (median) | -0.008 [-0.014, -0.004] better | -0.005 [-0.014, +0.000] tie | -0.003 [-0.012, +0.005] tie |
| main_42 | conveyance_error_50% (median) | -0.010 [-0.017, -0.005] better | -0.001 [-0.017, +0.005] tie | -0.010 [-0.019, -0.001] better |

Trained with one seed only. The spread over seeds is not measured yet.
