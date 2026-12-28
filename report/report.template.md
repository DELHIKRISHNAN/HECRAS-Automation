# Can a masked transformer fill in missing river cross-sections?

Delhi Krishnan S, B.Tech Computer Science and Business Systems, KIT-Kalaignarkarunanidhi Institute of Technology, Coimbatore. December 2026.

## Summary

River models need cross-sections, and some are often missing. I trained a small transformer by hiding cross-sections and letting it predict them, and tested it on {test_rivers} rivers from a watershed it had never seen. Its elevation error is {rmse_ours} m, against {rmse_linear} m for linear interpolation. The gain of {gain_percent} is clear across rivers but small, and was measured with one training seed. Its 90% ranges cover {covered} of the truth in the new watershed. For finding survey mistakes, a simple rule beats the transformer. I did not train a bank detector, because the bank labels were very likely made by software.

## 1. Problem and question

HEC-RAS computes water levels from cross-sections: elevations measured across a river, at many places along it. If a section is missing, engineers usually copy a neighbour or interpolate between the two nearest sections. In an earlier internship I built a rule-based tool that copied the nearest section. That raised the question of this project: can one transformer, trained by hiding parts of cross-sections, do better than simple methods on unseen rivers? There are three tasks: (A) generate a missing section with a trustworthy range, (B) find mistakes in survey data, and (C) detect the bank stations.

## 2. Data

I used public FEMA Base Level Engineering models for one Texas watershed (HUC8 12090301) [3]. After cleaning, {rivers} rivers with {sections} sections remain; {duplicates} exact duplicates were removed. The median distance between sections is {spacing} m. My reader and writer reproduce {identical} of {files} files byte for byte, and flow areas agree with HEC-RAS within 1% for {area_match} of {compared_rows} rows.

The {watersheds} smaller watersheds were kept whole: {train_rivers} rivers for training, {validation_rivers} for validation, {calibration_rivers} for calibration and {test_rivers} for testing. A random split of sections would let the model remember neighbours of the test sections.

The data has a serious limit. The ground comes from terrain data, and all {trapezoids} sections with a model description say that the channel is "a calculated trapezoidal channel". The results are about the shape of valleys, not about surveyed riverbeds.

## 3. Method

**Baselines.** Copy the nearest section; linear interpolation with left overbank, channel and right overbank matched separately, with and without matching the lowest points; and PCA with a Gaussian process along the river.

**Model.** The idea follows masked autoencoders for images [1]. A window holds nine neighbouring sections, each described by 64 points and 4 widths. Points are grouped into patches of 8. The encoder reads only visible patches, and a small decoder fills in the hidden ones. The model has {parameters} million parameters and trained for {epochs} epochs in {minutes} minutes on two processor cores. Three choices matter:

- The output is a correction to linear interpolation. Before training, the model is exactly as good as linear interpolation.
- Hidden patches are told how high the neighbours are at the same distance in metres from the channel, not only at the same relative place.
- The lowest level has its own output. Without it, the model filled in narrow channels, because it averaged over their possible positions.

**No leakage.** Hidden numbers are deleted before the slope and the scale of the river are computed. A test replaces them by NaN and checks that every prediction stays the same.

**Ranges.** Split conformal prediction measures the errors on calibration rivers and uses the limit that 90% of them stay below. Sections of one river are not independent, so every river gets the same total weight [2].

## 4. Results

### 4.1 Missing sections

{main_table}

*Table 1. One hidden section, {test_rivers} test rivers, {test_sections} sections, one seed. Means over rivers; conveyance is the median at half depth. Brackets: 95% interval from drawing whole rivers.*

The intervals overlap because rivers differ a lot. Comparing each river with itself is fairer (Table 2). RiverMAE is {gain} m [{gain_low}, {gain_high}] better than linear interpolation in elevation. At the lowest bed level it is only {bed_gain} m better than the best baseline, which has no practical value.

{gap_table}

*Table 2. Paired difference on the same rivers. Below zero is better for RiverMAE. Points are percentage points.*

![RiverMAE and the baselines](results/phase4_model_test.png)

*Figure 1. All methods for 1, 2 and 3 hidden sections. Bars show 95% intervals.*

The test rivers were used twice. The first version had a bed error of {bed_first} m. I found the cause on validation rivers, added the separate output for the lowest level, and scored the test rivers again ({bed_ours} m). Both results are published.

The largest errors are in high valleys where a section looks unlike both neighbours. Linear interpolation fails on the same sections: {worst_shared} of the worst 5% are shared. The information is mostly missing from the neighbours, which limits every method. The README shows the ten worst sections.

### 4.2 Ranges

{range_table}

*Table 3. Ranges for a target of 90%, one hidden section.*

The target is missed. Conformal prediction assumes that new rivers are like the calibration rivers. Within the calibration watershed, coverage is {covered_home}. The test watershed is harder: the mean absolute error is {error_away} m instead of {error_home} m. The ranges of RiverMAE are {narrower} narrower than those of the Gaussian process at similar coverage. A range that holds a whole section at once is {whole_width} m wide on average, which is too wide to be useful.

![Coverage of the ranges](results/phase5_coverage.png)

*Figure 2. Left: average coverage. Right: coverage of every single river, one hidden section.*

### 4.3 Survey mistakes

{error_table}

*Table 4. Share of synthetic mistakes found in clean test sections. Limits were chosen on validation rivers for 5 false alarms per 100 clean sections.*

The spike rule compares a point with the two points beside it. It finds {digit_spike} of wrong digits, the transformer {digit_ours}. A typing mistake breaks the smooth line between neighbouring points, and this rule looks at exactly that. No method finds single mistakes below 0.5 m.

### 4.4 Why there is no bank detector

Before training I checked where the bank labels come from. In {one_level} of {bank_sections} sections, a single water level explains both banks. If one bank is moved by 1 to 3 points, this drops to {one_level_moved}. The level fits the computed 10-year flood, with a median difference of {bank_gap_cm} cm, and in {exact_10} of the sections both banks are exactly at its edge ({exact_25} for the 25-year flood). A model trained on these labels would learn to guess a flood level, and a good score would be misleading.

![Banks at the edge of a computed flood](results/phase7_bank_labels.png)

*Figure 3. Three sections in which the banks are exactly at the edge of the computed 10-year flood.*

## 5. Limitations

- All rivers are in one region of Texas. Nothing was tested on Indian rivers.
- The sections come from terrain data with a calculated channel, not from surveys.
- The bank stations, which decide how two sections are matched, follow a computed flood.
- One seed. The spread over seeds and four of five ablations are not measured yet. The finished one shows that hiding only whole sections is {masks} m better on validation rivers.
- Generated sections do not replace a survey. They are suggestions for an engineer.

## 6. Conclusion

The transformer beats linear interpolation on unseen rivers, but by {gain_percent}, and linear interpolation is much simpler. The most useful lessons were about method: a strong baseline, a split by watershed and a look at the labels changed the conclusions more than the model did. The next step is surveyed data, because the present data cannot show whether the model knows anything about real riverbeds.

## References

[1] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick. Masked Autoencoders Are Scalable Vision Learners. CVPR 2022, pp. 16000-16009.

[2] Y. Lee, R. F. Barber, R. Willett. Distribution-free inference with hierarchical data. arXiv:2306.06342, 2023.

[3] FEMA. Base Level Engineering models, HUC8 12090301. Estimated Base Flood Elevation Viewer, webapps.usgs.gov/infrm/estBFE. Downloaded in December 2026.
