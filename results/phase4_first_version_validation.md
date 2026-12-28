# RiverMAE against the baselines on the validation rivers

Made by `scripts/run_model.py`. Do not edit by hand. Each river counts once.
95% intervals in brackets, from drawing whole rivers again. Lower is better.

## rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.490 [1.418, 1.566] | 1.630 [1.553, 1.711] | 1.871 [1.775, 1.974] |
| linear | 1.026 [0.964, 1.089] | 1.115 [1.046, 1.185] | 1.185 [1.110, 1.261] |
| linear_lowest | 1.029 [0.967, 1.092] | 1.119 [1.049, 1.189] | 1.187 [1.113, 1.263] |
| pca_gp | 1.131 [1.067, 1.197] | 1.228 [1.158, 1.301] | 1.306 [1.226, 1.385] |
| main_42 | 0.957 [0.899, 1.014] | 1.029 [0.967, 1.092] | 1.092 [1.022, 1.161] |
| best possible with 64 points | 0.080 | | |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.235 [1.181, 1.289] | 1.362 [1.302, 1.421] | 1.606 [1.529, 1.685] |
| linear | 0.783 [0.741, 0.827] | 0.830 [0.786, 0.875] | 0.878 [0.827, 0.928] |
| linear_lowest | 0.804 [0.760, 0.850] | 0.847 [0.803, 0.893] | 0.889 [0.839, 0.941] |
| pca_gp | 0.841 [0.799, 0.887] | 0.902 [0.856, 0.948] | 0.954 [0.902, 1.006] |
| main_42 | 0.723 [0.685, 0.763] | 0.759 [0.720, 0.800] | 0.796 [0.750, 0.844] |
| best possible with 64 points | 0.047 | | |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.886 [0.832, 0.943] | 1.032 [0.971, 1.096] | 1.323 [1.241, 1.411] |
| linear | 0.494 [0.465, 0.525] | 0.517 [0.483, 0.552] | 0.599 [0.554, 0.646] |
| linear_lowest | 0.339 [0.312, 0.368] | 0.400 [0.366, 0.436] | 0.486 [0.439, 0.535] |
| pca_gp | 0.393 [0.363, 0.426] | 0.482 [0.441, 0.521] | 0.575 [0.524, 0.630] |
| main_42 | 0.520 [0.491, 0.551] | 0.617 [0.579, 0.655] | 0.718 [0.667, 0.770] |
| best possible with 64 points | 0.000 | | |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.939 [0.856, 1.019] | 1.086 [0.963, 1.177] | 1.352 [1.255, 1.446] |
| linear | 0.308 [0.290, 0.328] | 0.342 [0.314, 0.376] | 0.362 [0.345, 0.386] |
| linear_lowest | 0.311 [0.293, 0.341] | 0.349 [0.318, 0.378] | 0.359 [0.341, 0.390] |
| pca_gp | 0.343 [0.321, 0.358] | 0.375 [0.361, 0.415] | 0.423 [0.396, 0.453] |
| main_42 | 0.292 [0.273, 0.318] | 0.316 [0.303, 0.338] | 0.345 [0.321, 0.378] |
| best possible with 64 points | 0.013 | | |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.244 [1.144, 1.389] | 1.446 [1.343, 1.559] | 1.858 [1.678, 2.150] |
| linear | 0.382 [0.351, 0.406] | 0.418 [0.380, 0.462] | 0.432 [0.397, 0.484] |
| linear_lowest | 0.396 [0.351, 0.425] | 0.426 [0.392, 0.463] | 0.442 [0.402, 0.473] |
| pca_gp | 0.401 [0.361, 0.433] | 0.444 [0.406, 0.487] | 0.494 [0.461, 0.535] |
| main_42 | 0.359 [0.327, 0.395] | 0.397 [0.353, 0.433] | 0.426 [0.396, 0.459] |
| best possible with 64 points | 0.015 | | |

## Paired difference from linear, on the same rivers

Below zero is better than linear. A tie means that the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.069 [-0.078, -0.060] better | -0.086 [-0.097, -0.075] better | -0.094 [-0.107, -0.082] better |
| main_42 | channel_rmse_m (mean) | -0.060 [-0.067, -0.053] better | -0.070 [-0.079, -0.062] better | -0.082 [-0.091, -0.072] better |
| main_42 | bed_error_m (mean) | +0.026 [+0.016, +0.036] worse | +0.100 [+0.083, +0.117] worse | +0.119 [+0.098, +0.141] worse |
| main_42 | area_error_50% (median) | -0.014 [-0.019, -0.006] better | -0.011 [-0.018, -0.005] better | -0.009 [-0.019, -0.002] better |
| main_42 | conveyance_error_50% (median) | -0.019 [-0.025, -0.014] better | -0.017 [-0.026, -0.005] better | -0.015 [-0.024, -0.005] better |

Trained with one seed only. The spread over seeds is not measured yet.
