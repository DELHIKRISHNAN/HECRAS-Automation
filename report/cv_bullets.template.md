# CV bullets

Made by `scripts/build_report.py` from the result files. Do not edit by hand.

- Built RiverMAE, a {parameters}M-parameter masked transformer in PyTorch that generates missing HEC-RAS river cross-sections; reduced elevation error by {gain_percent} against linear interpolation ({rmse_ours} m vs {rmse_linear} m RMSE) on {test_rivers} unseen rivers, using a leakage-tested split by watershed.
- Added conformal prediction ranges {narrower} narrower than a Gaussian process at similar coverage ({covered} for a 90% target), and audited {bank_sections} public flood-model sections, finding strong evidence that their bank labels follow a computed flood level.
