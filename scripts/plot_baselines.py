"""Draw the baseline results on the test rivers.

Usage: python scripts/plot_baselines.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rivermae.config import CONFIG  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METHODS = {  # fixed colours, so a method looks the same in every figure
    "nearest": ("Copy nearest", "#257de0"),
    "pca_gp": ("PCA + Gaussian process", "#f47230"),
    "linear": ("Linear interpolation", "#00b894"),
}
PANELS = (
    ("rmse_m", "mean", "Elevation error (RMSE, m)\nmean over rivers"),
    ("bed_error_m", "mean", "Lowest bed level error (m)\nmean over rivers"),
    ("conveyance_error_50%", "median", "Conveyance error at half depth (%)\nmedian over rivers"),
)


def main() -> None:
    """One chart per metric. Bars show the 95% interval."""
    result = json.loads((CONFIG.results_dir / "phase3_baselines_test.json").read_text("utf-8"))
    figure, axes = plt.subplots(1, len(PANELS), figsize=(12, 4.2), layout="constrained")
    for axis, (metric, kind, title) in zip(axes, PANELS, strict=True):
        scale = 100 if metric.startswith("conveyance") else 1
        for shift, (method, (label, color)) in zip((-0.06, 0, 0.06), METHODS.items(), strict=True):
            stats = [result["summary"][str(g)][method][metric] for g in CONFIG.gap_lengths]
            middle = [s[kind] * scale for s in stats]
            low = [(s[kind] - s[f"{kind}_ci95"][0]) * scale for s in stats]
            high = [(s[f"{kind}_ci95"][1] - s[kind]) * scale for s in stats]
            x = [g + shift for g in CONFIG.gap_lengths]
            axis.errorbar(
                x,
                middle,
                [low, high],
                color=color,
                label=label,
                linewidth=2,
                marker="o",
                markersize=8,
            )
        axis.set_title(title, loc="left", fontsize=10, color=INK)
        axis.set_xlabel("Sections hidden in a row", fontsize=9, color=MUTED)
        axis.set_xticks(CONFIG.gap_lengths)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        axis.spines[:].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    title = f"Baselines on {result['rivers']} test rivers (lower is better)"
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(CONFIG.results_dir / "phase3_baselines_test.png", dpi=130)


if __name__ == "__main__":
    main()
