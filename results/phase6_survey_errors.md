# Finding mistakes in surveys

Made by `scripts/run_survey_errors.py`. Do not edit by hand. **All mistakes are
SYNTHETIC**: they were put into clean test sections on purpose. Each river counts once.
3018 test sections, one mistake of each kind in each of them.
The limit of every method was chosen on validation rivers, for 5 false alarms per 100 clean sections.

## False alarms per 100 clean test sections

| Check | Method | False alarms |
|---|---|---|
| single values | Spike rule (points beside it) | 2.6 [1.6, 3.8] |
| single values | Linear interpolation, robust z-score | 7.7 [5.5, 10.2] |
| single values | RiverMAE | 7.1 [5.2, 9.3] |
| level of the section | Linear interpolation, robust z-score | 5.0 [3.7, 6.4] |
| level of the section | RiverMAE | 4.3 [3.3, 5.4] |

## Mistakes found (recall in %)

For single values, the alarm must also point to the wrong value or the one beside
it. Precision is for equal numbers of wrong and clean sections.

| Mistake | Method | Found | Precision | Average precision |
|---|---|---|---|---|
| wrong digit | Spike rule (points beside it) | 55.6 [52.7, 58.6] | 88.1 | 0.605 |
| wrong digit | Linear interpolation, robust z-score | 44.3 [41.3, 47.5] | 75.6 | 0.452 |
| wrong digit | RiverMAE | 47.0 [44.0, 49.8] | 84.0 | 0.488 |
| swapped digits | Spike rule (points beside it) | 64.4 [61.3, 67.4] | 90.9 | 0.730 |
| swapped digits | Linear interpolation, robust z-score | 48.2 [45.0, 51.5] | 78.5 | 0.532 |
| swapped digits | RiverMAE | 54.3 [51.3, 57.4] | 86.5 | 0.579 |
| missing decimal point | Spike rule (points beside it) | 100.0 [100.0, 100.0] | 95.3 | 1.000 |
| missing decimal point | Linear interpolation, robust z-score | 100.0 [100.0, 100.0] | 92.0 | 1.000 |
| missing decimal point | RiverMAE | 100.0 [100.0, 100.0] | 94.9 | 1.000 |
| level shift | Linear interpolation, robust z-score | 52.4 [49.1, 55.8] | 92.2 | 0.839 |
| level shift | RiverMAE | 51.1 [47.8, 54.5] | 92.6 | 0.832 |
| feet and metres | Linear interpolation, robust z-score | 100.0 [100.0, 100.0] | 96.2 | 1.000 |
| feet and metres | RiverMAE | 100.0 [100.0, 100.0] | 96.5 | 1.000 |

## RiverMAE minus the other method, on the same rivers

Percentage points of mistakes found. Above zero is better for RiverMAE.

| Mistake | Against | Difference |
|---|---|---|
| wrong digit | Spike rule (points beside it) | -8.6 [-10.4, -7.0] |
| wrong digit | Linear interpolation, robust z-score | 2.6 [0.8, 4.4] |
| swapped digits | Spike rule (points beside it) | -10.1 [-12.0, -8.2] |
| swapped digits | Linear interpolation, robust z-score | 6.2 [4.2, 8.4] |
| missing decimal point | Spike rule (points beside it) | 0.0 [0.0, 0.0] |
| missing decimal point | Linear interpolation, robust z-score | 0.0 [0.0, 0.0] |
| level shift | Linear interpolation, robust z-score | -1.3 [-2.7, 0.1] |
| feet and metres | Linear interpolation, robust z-score | 0.0 [0.0, 0.0] |

## Found, by size of the mistake (%)

### Wrong digit

| Size | Sections | Spike rule (points beside it) | Linear interpolation, robust z-score | RiverMAE |
|---|---|---|---|---|
| below 0.1 m | 685 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 0.1 to 0.5 m | 316 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 0.5 to 2 m | 338 | 1 [0, 4] | 1 [0, 2] | 0 [0, 0] |
| 2 to 10 m | 520 | 89 [85, 93] | 34 [28, 40] | 43 [37, 49] |
| above 10 m | 1159 | 100 [100, 100] | 96 [94, 97] | 99 [98, 100] |

### Swapped digits

| Size | Sections | Spike rule (points beside it) | Linear interpolation, robust z-score | RiverMAE |
|---|---|---|---|---|
| below 0.1 m | 150 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 0.1 to 0.5 m | 478 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| 0.5 to 2 m | 503 | 19 [14, 24] | 2 [0, 4] | 2 [1, 3] |
| 2 to 10 m | 675 | 95 [92, 97] | 40 [34, 46] | 61 [55, 67] |
| above 10 m | 1212 | 100 [100, 100] | 99 [98, 99] | 100 [99, 100] |

### Missing decimal point

| Size | Sections | Spike rule (points beside it) | Linear interpolation, robust z-score | RiverMAE |
|---|---|---|---|---|
| above 10 m | 3018 | 100 [100, 100] | 100 [100, 100] | 100 [100, 100] |

### Level shift

| Size | Sections | Linear interpolation, robust z-score | RiverMAE |
|---|---|---|---|
| 0.25 m | 638 | 10 [7, 14] | 7 [4, 11] |
| 0.5 m | 602 | 23 [19, 29] | 21 [16, 26] |
| 1 m | 615 | 48 [42, 54] | 46 [40, 52] |
| 2 m | 586 | 75 [70, 81] | 75 [70, 80] |
| 5 m | 577 | 98 [97, 99] | 99 [98, 100] |

### Feet and metres

| Size | Sections | Linear interpolation, robust z-score | RiverMAE |
|---|---|---|---|
| above 10 m | 3018 | 100 [100, 100] | 100 [100, 100] |
