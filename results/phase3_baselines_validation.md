# Baselines on the validation rivers

Made by `scripts/run_baselines.py`. Do not edit by hand. Each river counts once.
95% intervals in brackets, from drawing whole rivers again. Lower is better.
Area and conveyance errors are shares: 0.30 means 30% off, at half of the full depth.

## rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 1.026 [0.964, 1.089] | 1.115 [1.046, 1.185] | 1.185 [1.110, 1.261] |
| linear_lowest | 1.029 [0.967, 1.092] | 1.119 [1.049, 1.189] | 1.187 [1.113, 1.263] |
| nearest | 1.490 [1.418, 1.566] | 1.630 [1.553, 1.711] | 1.871 [1.775, 1.974] |
| pca_gp | 1.131 [1.067, 1.197] | 1.228 [1.158, 1.301] | 1.306 [1.226, 1.385] |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.783 [0.741, 0.827] | 0.830 [0.786, 0.875] | 0.878 [0.827, 0.928] |
| linear_lowest | 0.804 [0.760, 0.850] | 0.847 [0.803, 0.893] | 0.889 [0.839, 0.941] |
| nearest | 1.235 [1.181, 1.289] | 1.362 [1.302, 1.421] | 1.606 [1.529, 1.685] |
| pca_gp | 0.841 [0.799, 0.887] | 0.902 [0.856, 0.948] | 0.954 [0.902, 1.006] |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.494 [0.465, 0.525] | 0.517 [0.483, 0.552] | 0.599 [0.554, 0.646] |
| linear_lowest | 0.339 [0.312, 0.368] | 0.400 [0.366, 0.436] | 0.486 [0.439, 0.535] |
| nearest | 0.886 [0.832, 0.943] | 1.032 [0.971, 1.096] | 1.323 [1.241, 1.411] |
| pca_gp | 0.393 [0.363, 0.426] | 0.482 [0.441, 0.521] | 0.575 [0.524, 0.630] |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.308 [0.290, 0.328] | 0.342 [0.314, 0.376] | 0.362 [0.345, 0.386] |
| linear_lowest | 0.311 [0.293, 0.341] | 0.349 [0.318, 0.378] | 0.359 [0.341, 0.390] |
| nearest | 0.939 [0.856, 1.019] | 1.086 [0.963, 1.177] | 1.352 [1.255, 1.446] |
| pca_gp | 0.343 [0.321, 0.358] | 0.375 [0.361, 0.415] | 0.423 [0.396, 0.453] |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| linear | 0.382 [0.351, 0.406] | 0.418 [0.380, 0.462] | 0.432 [0.397, 0.484] |
| linear_lowest | 0.396 [0.351, 0.425] | 0.426 [0.392, 0.463] | 0.442 [0.402, 0.473] |
| nearest | 1.244 [1.144, 1.389] | 1.446 [1.343, 1.559] | 1.858 [1.678, 2.150] |
| pca_gp | 0.401 [0.361, 0.433] | 0.444 [0.406, 0.487] | 0.494 [0.461, 0.535] |

## Difference from linear, on the same rivers

Below zero is better than linear. If the interval includes 0, it is a tie.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| nearest | rmse_m (mean) | +0.465 [+0.432, +0.499] | +0.514 [+0.480, +0.552] | +0.685 [+0.635, +0.740] |
| nearest | channel_rmse_m (mean) | +0.452 [+0.415, +0.494] | +0.533 [+0.491, +0.580] | +0.728 [+0.671, +0.787] |
| nearest | bed_error_m (mean) | +0.392 [+0.338, +0.452] | +0.514 [+0.457, +0.576] | +0.724 [+0.651, +0.797] |
| nearest | area_error_50% (median) | +0.577 [+0.471, +0.647] | +0.695 [+0.636, +0.805] | +0.920 [+0.796, +1.036] |
| nearest | conveyance_error_50% (median) | +0.789 [+0.692, +0.925] | +0.975 [+0.886, +1.150] | +1.376 [+1.184, +1.533] |
| linear_lowest | rmse_m (mean) | +0.004 [+0.003, +0.004] | +0.003 [+0.002, +0.004] | +0.002 [+0.001, +0.003] |
| linear_lowest | channel_rmse_m (mean) | +0.021 [+0.017, +0.025] | +0.017 [+0.013, +0.021] | +0.011 [+0.006, +0.015] |
| linear_lowest | bed_error_m (mean) | -0.155 [-0.176, -0.134] | -0.117 [-0.135, -0.099] | -0.113 [-0.130, -0.096] |
| linear_lowest | area_error_50% (median) | +0.002 [+0.000, +0.002] | +0.000 [-0.000, +0.002] | +0.001 [-0.000, +0.002] |
| linear_lowest | conveyance_error_50% (median) | +0.002 [-0.000, +0.004] | +0.001 [-0.000, +0.004] | +0.001 [-0.000, +0.003] |
| pca_gp | rmse_m (mean) | +0.105 [+0.085, +0.126] | +0.113 [+0.088, +0.137] | +0.120 [+0.090, +0.151] |
| pca_gp | channel_rmse_m (mean) | +0.058 [+0.043, +0.074] | +0.073 [+0.054, +0.092] | +0.076 [+0.056, +0.096] |
| pca_gp | bed_error_m (mean) | -0.100 [-0.126, -0.076] | -0.035 [-0.060, -0.011] | -0.024 [-0.047, -0.001] |
| pca_gp | area_error_50% (median) | +0.037 [+0.017, +0.057] | +0.041 [+0.017, +0.061] | +0.058 [+0.031, +0.076] |
| pca_gp | conveyance_error_50% (median) | +0.012 [-0.004, +0.032] | +0.026 [+0.005, +0.049] | +0.056 [+0.037, +0.074] |

## Uncertainty of the Gaussian process (target: 0.90 covered)

| Hidden | Covered | Mean width of the range (m) |
|---|---|---|
| 1 | 0.926 | 4.60 |
| 2 | 0.921 | 4.82 |
| 3 | 0.917 | 4.99 |
