# Data report

Made by `scripts/build_dataset.py`. Do not edit by hand. All lengths are in metres.

**2329 rivers with 38349 cross-sections.**

## Where the sections come from

| Source | Sections made from |
|---|---|
| ble_12090301 | terrain |

**Terrain-based sections may miss the riverbed under water.** Laser scanning from the
air usually measures the water surface, not the bed. A model trained on this data
learns the shape of the visible ground, and must not be described as predicting
surveyed riverbeds.

**The bottom of the channel looks drawn by software, not measured.**
99.5% of sections have a perfectly flat lowest bed, and in
98.9% it is centred on station
5000 ft. The most common bed widths are
7 ft (13557 sections), 4 ft (6490 sections), 11 ft (3930 sections), 6 ft (3278 sections).
The error of the lowest bed level on this data therefore shows how well a method
copies that drawing, not how well it knows a real riverbed.

## Splits

Whole watersheds are kept together. A river found in several watersheds is in train.

| Split | Rivers | Sections | Watersheds |
|---|---|---|---|
| train | 1285 | 20270 | Clear Creek-Colorado River, Piney Creek-Colorado River, Rabbs Creek-Colorado River, Willbarger Creek-Colorado River |
| validation | 255 | 6254 | Buckners Creek-Colorado River |
| calibration | 609 | 8447 | Walnut Creek-Colorado River |
| test | 180 | 3378 | Alum Creek-Colorado River |

Rivers found in several watersheds: COLORADO RIVER.

## Removed sections

| Reason | Sections |
|---|---|
| exact duplicate | 1343 |
| shares ground with a protected split (train) | 127 |
| river too short | 21 |
| same place, other version | 8 |
| interpolated (marked *) | 2 |
| invalid values | 1 |
| shares ground with a protected split (calibration) | 1 |
| shares ground with a protected split (validation) | 0 |

## Sizes

| | Smallest | 5% | Middle | 95% | Largest |
|---|---|---|---|---|---|
| Sections per river | 3.0 | 3.0 | 9.0 | 58.0 | 344.0 |
| Points per section | 6.0 | 57.0 | 140.0 | 389.0 | 490.0 |
| Distance between sections | 1.83 | 52.12 | 145.08 | 337.72 | 31368.8 |
| Section width | 30.48 | 131.62 | 336.35 | 1004.24 | 9938.73 |
| Width between the banks | 1.37 | 12.22 | 67.09 | 311.78 | 2920.2 |
| Section height (highest minus lowest) | 0.15 | 2.97 | 7.05 | 17.54 | 70.88 |
| Difference from a line between neighbours (RMSE) | 0.07 | 0.32 | 0.85 | 2.4 | 14.8 |

## Warnings

- Unmarked interpolated sections found: 0.
- In 62% of sections the channel centre is within 50 ft of station 5000. The
  station numbers therefore reveal where the channel is. No method may see the
  station numbers of a hidden section.
- Very long gaps are in rivers that lost sections to another split, such as the
  Colorado River.
- All watersheds of one source are neighbours, so the test shows how well a method
  works on unseen rivers of the same region, not everywhere.
