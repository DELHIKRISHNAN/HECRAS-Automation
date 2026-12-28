# CV bullets

Made by `scripts/build_report.py` from the result files. Do not edit by hand.

- Built RiverMAE, a 2.3M-parameter masked transformer in PyTorch that generates missing HEC-RAS river cross-sections; reduced elevation error by 6% against linear interpolation (1.18 m vs 1.25 m RMSE) on 180 unseen rivers, using a leakage-tested split by watershed.
- Added conformal prediction ranges 22% narrower than a Gaussian process at similar coverage (87.3% for a 90% target), and audited 44860 public flood-model sections, finding strong evidence that their bank labels follow a computed flood level.
