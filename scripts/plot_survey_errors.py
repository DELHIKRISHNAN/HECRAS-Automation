"""Figure of Phase 6: precision and recall for each kind of (synthetic) mistake.

Usage: python scripts/plot_survey_errors.py

Run `run_survey_errors.py` first.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rivermae.config import CONFIG  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METHODS = {
    "spike": ("Spike rule (points beside it)", "#f47230"),
    "linear": ("Linear interpolation, robust z-score", "#00b894"),
    "rivermae": ("RiverMAE", "#6c3fc5"),
}


def main() -> None:
    """One panel for each kind of mistake."""
    path = CONFIG.results_dir / "phase6_survey_errors.json"
    mistakes = json.loads(path.read_text("utf-8"))["mistakes"]
    figure, axes = plt.subplots(1, len(mistakes), figsize=(15, 3.9), layout="constrained")
    for axis, (kind, result) in zip(axes, mistakes.items(), strict=True):
        for method, (label, color) in METHODS.items():
            if method not in result:
                continue
            m = result[method]
            curve = [[100 * v for v in m["curve"][name]] for name in ("recall", "precision")]
            axis.plot(*curve, color=color, linewidth=2, label=label)
        axis.set_title(kind.capitalize(), loc="left", fontsize=10, color=INK)
        axis.set_xlabel("Mistakes found (%)", fontsize=9, color=MUTED)
        axis.set_xlim(0, 102)
        axis.set_ylim(0, 103)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("Alarms that are right (%)", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    title = "Finding SYNTHETIC mistakes in test sections (up and right is better)"
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(CONFIG.results_dir / "phase6_survey_errors.png", dpi=110)


if __name__ == "__main__":
    main()
