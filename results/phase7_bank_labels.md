# Where do the bank stations come from?

Made by `scripts/check_banks.py`. Do not edit by hand. All sections of the Texas files
that come with HEC-RAS results, before any cleaning.

## The channel was calculated, not surveyed

| Note about the field data in the model files | Sections |
|---|---|
| Field data contains a calculated trapezoidal channel | 39812 |

## The banks lie at the edge of a computed flood

| Check | Original banks | One bank moved by 1 to 3 points |
|---|---|---|
| One water level explains both banks | 84.8% | 23.1% |
| Lower bank within 0.03 m of the 10-year level | 22.8% | 11.5% |

| Flood | Lower bank minus water level, median (m) | Median distance (m) | Both banks exactly at the water's edge |
|---|---|---|---|
| 10-year | +0.02 | 0.09 | 37.4% |
| 25-year | -0.21 | 0.25 | 8.2% |
| 50-year | -0.38 | 0.41 | 4.5% |
| 100-year | -0.55 | 0.57 | 2.8% |
| 500-year | -0.94 | 0.95 | 1.3% |

Sections compared: 44860. The match cannot be perfect:
moving the banks changes the computed water levels, and only the last run is saved.
