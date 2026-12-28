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
| main_42 | 0.963 [0.906, 1.021] | 1.035 [0.973, 1.098] | 1.097 [1.028, 1.167] |
| whole_sections_only | 0.954 [0.897, 1.012] | 1.027 [0.965, 1.088] | 1.092 [1.022, 1.162] |
| best possible with 64 points | 0.080 | | |

## channel_rmse_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.235 [1.181, 1.289] | 1.362 [1.302, 1.421] | 1.606 [1.529, 1.685] |
| linear | 0.783 [0.741, 0.827] | 0.830 [0.786, 0.875] | 0.878 [0.827, 0.928] |
| linear_lowest | 0.804 [0.760, 0.850] | 0.847 [0.803, 0.893] | 0.889 [0.839, 0.941] |
| pca_gp | 0.841 [0.799, 0.887] | 0.902 [0.856, 0.948] | 0.954 [0.902, 1.006] |
| main_42 | 0.736 [0.698, 0.777] | 0.774 [0.734, 0.815] | 0.811 [0.764, 0.859] |
| whole_sections_only | 0.724 [0.687, 0.763] | 0.763 [0.723, 0.803] | 0.794 [0.748, 0.843] |
| best possible with 64 points | 0.047 | | |

## bed_error_m (mean over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.886 [0.832, 0.943] | 1.032 [0.971, 1.096] | 1.323 [1.241, 1.411] |
| linear | 0.494 [0.465, 0.525] | 0.517 [0.483, 0.552] | 0.599 [0.554, 0.646] |
| linear_lowest | 0.339 [0.312, 0.368] | 0.400 [0.366, 0.436] | 0.486 [0.439, 0.535] |
| pca_gp | 0.393 [0.363, 0.426] | 0.482 [0.441, 0.521] | 0.575 [0.524, 0.630] |
| main_42 | 0.337 [0.310, 0.365] | 0.394 [0.361, 0.429] | 0.478 [0.431, 0.527] |
| whole_sections_only | 0.334 [0.308, 0.361] | 0.392 [0.359, 0.426] | 0.474 [0.428, 0.522] |
| best possible with 64 points | 0.000 | | |

## area_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 0.939 [0.856, 1.019] | 1.086 [0.963, 1.177] | 1.352 [1.255, 1.446] |
| linear | 0.308 [0.290, 0.328] | 0.342 [0.314, 0.376] | 0.362 [0.345, 0.386] |
| linear_lowest | 0.311 [0.293, 0.341] | 0.349 [0.318, 0.378] | 0.359 [0.341, 0.390] |
| pca_gp | 0.343 [0.321, 0.358] | 0.375 [0.361, 0.415] | 0.423 [0.396, 0.453] |
| main_42 | 0.288 [0.273, 0.318] | 0.314 [0.296, 0.335] | 0.339 [0.316, 0.374] |
| whole_sections_only | 0.289 [0.274, 0.318] | 0.323 [0.298, 0.342] | 0.333 [0.316, 0.361] |
| best possible with 64 points | 0.013 | | |

## conveyance_error_50% (median over rivers)

| Method | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|
| nearest | 1.244 [1.144, 1.389] | 1.446 [1.343, 1.559] | 1.858 [1.678, 2.150] |
| linear | 0.382 [0.351, 0.406] | 0.418 [0.380, 0.462] | 0.432 [0.397, 0.484] |
| linear_lowest | 0.396 [0.351, 0.425] | 0.426 [0.392, 0.463] | 0.442 [0.402, 0.473] |
| pca_gp | 0.401 [0.361, 0.433] | 0.444 [0.406, 0.487] | 0.494 [0.461, 0.535] |
| main_42 | 0.359 [0.326, 0.394] | 0.386 [0.348, 0.431] | 0.417 [0.387, 0.456] |
| whole_sections_only | 0.360 [0.333, 0.385] | 0.390 [0.353, 0.429] | 0.409 [0.386, 0.445] |
| best possible with 64 points | 0.015 | | |

## Paired difference from linear, on the same rivers

Below zero is better than linear. A tie: the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.063 [-0.072, -0.055] better | -0.080 [-0.090, -0.070] better | -0.088 [-0.100, -0.077] better |
| main_42 | channel_rmse_m (mean) | -0.047 [-0.053, -0.041] better | -0.056 [-0.064, -0.047] better | -0.067 [-0.076, -0.058] better |
| main_42 | bed_error_m (mean) | -0.157 [-0.178, -0.136] better | -0.123 [-0.141, -0.105] better | -0.122 [-0.139, -0.105] better |
| main_42 | area_error_50% (median) | -0.012 [-0.021, -0.006] better | -0.012 [-0.019, -0.006] better | -0.009 [-0.020, -0.004] better |
| main_42 | conveyance_error_50% (median) | -0.020 [-0.024, -0.010] better | -0.015 [-0.023, -0.006] better | -0.011 [-0.022, -0.004] better |
| whole_sections_only | rmse_m (mean) | -0.072 [-0.081, -0.062] better | -0.089 [-0.100, -0.077] better | -0.094 [-0.107, -0.082] better |
| whole_sections_only | channel_rmse_m (mean) | -0.059 [-0.067, -0.050] better | -0.067 [-0.077, -0.057] better | -0.084 [-0.095, -0.072] better |
| whole_sections_only | bed_error_m (mean) | -0.160 [-0.181, -0.140] better | -0.125 [-0.143, -0.107] better | -0.125 [-0.144, -0.107] better |
| whole_sections_only | area_error_50% (median) | -0.011 [-0.019, -0.006] better | -0.013 [-0.019, -0.009] better | -0.014 [-0.019, -0.006] better |
| whole_sections_only | conveyance_error_50% (median) | -0.021 [-0.030, -0.014] better | -0.015 [-0.025, -0.009] better | -0.013 [-0.027, -0.005] better |

## Paired difference from linear_lowest, on the same rivers

Below zero is better than linear_lowest. A tie: the interval includes 0.

| Method | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| main_42 | rmse_m (mean) | -0.066 [-0.075, -0.058] better | -0.083 [-0.093, -0.073] better | -0.090 [-0.102, -0.079] better |
| main_42 | channel_rmse_m (mean) | -0.068 [-0.074, -0.061] better | -0.073 [-0.081, -0.064] better | -0.078 [-0.087, -0.070] better |
| main_42 | bed_error_m (mean) | -0.002 [-0.004, -0.000] better | -0.006 [-0.009, -0.003] better | -0.009 [-0.013, -0.005] better |
| main_42 | area_error_50% (median) | -0.019 [-0.027, -0.015] better | -0.015 [-0.021, -0.009] better | -0.012 [-0.023, -0.007] better |
| main_42 | conveyance_error_50% (median) | -0.025 [-0.033, -0.016] better | -0.021 [-0.027, -0.013] better | -0.014 [-0.029, -0.003] better |
| whole_sections_only | rmse_m (mean) | -0.075 [-0.085, -0.066] better | -0.092 [-0.103, -0.080] better | -0.096 [-0.109, -0.083] better |
| whole_sections_only | channel_rmse_m (mean) | -0.080 [-0.088, -0.071] better | -0.084 [-0.094, -0.074] better | -0.095 [-0.106, -0.084] better |
| whole_sections_only | bed_error_m (mean) | -0.005 [-0.009, -0.002] better | -0.008 [-0.013, -0.003] better | -0.012 [-0.019, -0.005] better |
| whole_sections_only | area_error_50% (median) | -0.019 [-0.025, -0.012] better | -0.016 [-0.027, -0.010] better | -0.016 [-0.025, -0.011] better |
| whole_sections_only | conveyance_error_50% (median) | -0.027 [-0.033, -0.018] better | -0.021 [-0.031, -0.014] better | -0.021 [-0.031, -0.011] better |

Trained with one seed only. The spread over seeds is not measured yet.

## Ablations: paired difference from the main model

Above zero means that the removed part was useful.

| Removed | Metric | 1 hidden | 2 hidden | 3 hidden |
|---|---|---|---|---|
| whole_sections_only | rmse_m (mean) | -0.009 [-0.011, -0.006] better | -0.009 [-0.012, -0.005] better | -0.005 [-0.009, -0.001] better |
| whole_sections_only | channel_rmse_m (mean) | -0.012 [-0.016, -0.008] better | -0.011 [-0.016, -0.007] better | -0.017 [-0.021, -0.012] better |
| whole_sections_only | bed_error_m (mean) | -0.003 [-0.006, +0.000] tie | -0.002 [-0.006, +0.002] tie | -0.003 [-0.009, +0.002] tie |
| whole_sections_only | area_error_50% (median) | +0.001 [-0.002, +0.002] tie | -0.000 [-0.003, +0.003] tie | -0.002 [-0.005, +0.003] tie |
| whole_sections_only | conveyance_error_50% (median) | +0.001 [-0.003, +0.003] tie | +0.002 [-0.002, +0.004] tie | +0.002 [-0.004, +0.005] tie |
