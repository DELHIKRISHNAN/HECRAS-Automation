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
| main_42 | 1.183 [1.093, 1.280] | 1.300 [1.192, 1.422] | 1.407 [1.304, 1.519] |
| best possible with 64 points | 0.075 | | |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.288 [1.209, 1.369] | 1.466 [1.373, 1.561] | 1.747 [1.637, 1.874] |
| linear | 0.674 [0.626, 0.726] | 0.774 [0.707, 0.846] | 0.853 [0.778, 0.934] |
| linear_lowest | 0.683 [0.634, 0.734] | 0.783 [0.714, 0.856] | 0.858 [0.782, 0.939] |
| pca_gp | 0.798 [0.726, 0.874] | 0.910 [0.817, 1.010] | 1.009 [0.911, 1.120] |
| main_42 | 0.640 [0.594, 0.687] | 0.737 [0.676, 0.803] | 0.803 [0.732, 0.877] |
| best possible with 64 points | 0.031 | | |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.988 [0.909, 1.067] | 1.186 [1.093, 1.282] | 1.509 [1.388, 1.641] |
| linear | 0.412 [0.382, 0.443] | 0.501 [0.448, 0.558] | 0.596 [0.523, 0.679] |
| linear_lowest | 0.333 [0.304, 0.365] | 0.439 [0.384, 0.498] | 0.546 [0.473, 0.630] |
| pca_gp | 0.410 [0.368, 0.456] | 0.544 [0.475, 0.618] | 0.660 [0.574, 0.749] |
| main_42 | 0.328 [0.299, 0.360] | 0.427 [0.375, 0.483] | 0.531 [0.458, 0.612] |
| best possible with 64 points | 0.000 | | |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.904 [0.818, 0.972] | 1.108 [1.027, 1.229] | 1.444 [1.212, 1.581] |
| linear | 0.281 [0.262, 0.304] | 0.317 [0.278, 0.353] | 0.381 [0.339, 0.440] |
| linear_lowest | 0.281 [0.263, 0.310] | 0.318 [0.290, 0.360] | 0.380 [0.344, 0.440] |
| pca_gp | 0.328 [0.304, 0.347] | 0.353 [0.336, 0.381] | 0.410 [0.379, 0.462] |
| main_42 | 0.275 [0.251, 0.299] | 0.304 [0.285, 0.332] | 0.364 [0.322, 0.393] |
| best possible with 64 points | 0.010 | | |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.275 [1.135, 1.367] | 1.587 [1.377, 1.760] | 2.281 [2.038, 2.497] |
| linear | 0.328 [0.302, 0.373] | 0.362 [0.343, 0.418] | 0.457 [0.397, 0.499] |
| linear_lowest | 0.332 [0.306, 0.376] | 0.365 [0.346, 0.417] | 0.451 [0.393, 0.492] |
| pca_gp | 0.363 [0.345, 0.402] | 0.419 [0.387, 0.447] | 0.465 [0.434, 0.556] |
| main_42 | 0.318 [0.287, 0.343] | 0.363 [0.337, 0.401] | 0.429 [0.374, 0.484] |
| best possible with 64 points | 0.011 | | |

## Paired difference from linear, on the same rivers

Below zero is better than linear. A tie: the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.070 [-0.082, -0.058] better | -0.088 [-0.106, -0.071] better | -0.091 [-0.112, -0.069] better |
| main_42 | channel_rmse_m (mean) | -0.034 [-0.042, -0.027] better | -0.037 [-0.049, -0.026] better | -0.050 [-0.067, -0.034] better |
| main_42 | bed_error_m (mean) | -0.084 [-0.102, -0.067] better | -0.075 [-0.090, -0.058] better | -0.066 [-0.082, -0.049] better |
| main_42 | area_error_50% (median) | -0.010 [-0.015, -0.007] better | -0.005 [-0.012, +0.000] tie | -0.008 [-0.018, +0.001] tie |
| main_42 | conveyance_error_50% (median) | -0.015 [-0.023, -0.006] better | -0.007 [-0.014, +0.002] tie | -0.016 [-0.025, -0.004] better |

## Paired difference from linear_lowest, on the same rivers

Below zero is better than linear_lowest. A tie: the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.071 [-0.083, -0.059] better | -0.090 [-0.108, -0.073] better | -0.091 [-0.113, -0.070] better |
| main_42 | channel_rmse_m (mean) | -0.043 [-0.051, -0.035] better | -0.046 [-0.059, -0.034] better | -0.055 [-0.071, -0.039] better |
| main_42 | bed_error_m (mean) | -0.005 [-0.009, -0.001] better | -0.012 [-0.019, -0.005] better | -0.015 [-0.024, -0.006] better |
| main_42 | area_error_50% (median) | -0.012 [-0.017, -0.008] better | -0.009 [-0.015, -0.002] better | -0.010 [-0.018, +0.003] tie |
| main_42 | conveyance_error_50% (median) | -0.019 [-0.025, -0.011] better | -0.010 [-0.022, +0.004] tie | -0.016 [-0.027, -0.005] better |

Trained with one seed only. The spread over seeds is not measured yet.
