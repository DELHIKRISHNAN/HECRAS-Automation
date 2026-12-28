"""Figures of Phase 5: coverage, and examples of the ranges.

Usage: python scripts/plot_uncertainty.py

Run `run_uncertainty.py` first.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rivermae.config import CONFIG  # noqa: E402
from rivermae.data.store import load_dataset  # noqa: E402
from rivermae.model.train import load_model  # noqa: E402
from rivermae.uncertainty.spread import Spread, model_cases  # noqa: E402

INK, MUTED, GRID, VIOLET = "#191919", "#666666", "#e4e4e4", "#6c3fc5"
METHODS = {
    "rivermae": ("RiverMAE, calibrated", VIOLET),
    "rivermae_constant": ("RiverMAE, same width everywhere", "#257de0"),
    "gp_own": ("Gaussian process, its own ranges", "#f47230"),
    "gp_calibrated": ("Gaussian process, calibrated", "#8a8a8a"),
}
EXAMPLES = (0.25, 0.5, 0.95)  # an easy, a usual and a hard section, by their error


def style(axis: plt.Axes) -> None:
    """Quiet axes, so that the data stands out."""
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    axis.spines[:].set_visible(False)


def plot_coverage(result: dict) -> None:
    """Average coverage, and the coverage of every single river."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for shift, (method, (label, color)) in zip(
        np.linspace(-0.12, 0.12, len(METHODS)), METHODS.items(), strict=True
    ):
        stats = [result["test"][str(g)][method]["coverage"] for g in CONFIG.gap_lengths]
        mean = np.array([s["mean"] for s in stats])
        low, high = np.array([s["mean_ci95"] for s in stats]).T
        x = np.array(CONFIG.gap_lengths) + shift
        errors = [(mean - low) * 100, (high - mean) * 100]
        left.errorbar(x, mean * 100, errors, color=color, marker="o", linewidth=2, label=label)
        rivers = np.array(result["test"]["1"][method]["coverage_of_each_river_sorted"]) * 100
        right.plot(np.linspace(0, 100, len(rivers)), rivers, color=color, linewidth=2)
    for axis in (left, right):
        axis.axhline(CONFIG.coverage * 100, color=INK, linewidth=1, linestyle="--")
        style(axis)
    left.set_ylim(70, 95)
    left.set_xticks(CONFIG.gap_lengths)
    left.set_xlabel("Sections hidden in a row", fontsize=9, color=MUTED)
    left.set_title("Truth inside the range (%), mean over rivers", loc="left", fontsize=10)
    left.annotate("Target: 90%", (0.8, 90.4), fontsize=8, color=INK)
    right.set_xlabel("Test rivers, from worst to best (%)", fontsize=9, color=MUTED)
    right.set_title("The same for every river, one section hidden", loc="left", fontsize=10)
    figure.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    figure.savefig(CONFIG.results_dir / "phase5_coverage.png", dpi=130)


def plot_examples() -> None:
    """Three test sections, picked by a rule and not by hand."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    rivers = [river for river in rivers if splits[river.river_id] == "test"]
    saved = json.loads((CONFIG.results_dir / "phase5_calibration.json").read_text("utf-8"))["1"]
    spread = Spread(tuple(saved["profile"]), tuple(saved["weights"]))
    model = load_model(CONFIG.checkpoints_dir / f"main_{CONFIG.seed}" / "best.pt")
    cases = model_cases(model, rivers, 1)
    rmse = np.sqrt((cases.errors() ** 2).mean(1))
    order = np.argsort(rmse)
    figure, axes = plt.subplots(1, len(EXAMPLES), figsize=(13, 4.2), layout="constrained")
    for axis, share in zip(axes, EXAMPLES, strict=True):
        row = order[int(share * (len(order) - 1))]
        one = cases.pick(np.array([row]))
        x, z, size = one.offsets[0], one.levels[0], spread(one)[0]
        for factor, alpha, label in (
            (saved["section_factor"], 0.12, "Range for the whole section"),
            (saved["place_factor"], 0.3, "Range for a single place"),
        ):
            low, high = z - factor * size, z + factor * size
            axis.fill_between(x, low, high, color=VIOLET, alpha=alpha, linewidth=0, label=label)
        axis.plot(x, z, color=VIOLET, linewidth=1.8, label="RiverMAE")
        axis.plot(one.true_offsets[0], one.true_levels[0], color=INK, linewidth=1.8, label="Truth")
        name = rivers[one.rivers[0]].name.title()
        text = f"{name}\nworse than {share:.0%} of sections, RMSE {rmse[row]:.2f} m"
        axis.set_title(text, loc="left", fontsize=9, color=INK)
        axis.set_xlabel("Metres from the channel centre", fontsize=8, color=MUTED)
        style(axis)
    axes[0].set_ylabel("Elevation (m)", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    figure.savefig(CONFIG.results_dir / "phase5_examples.png", dpi=120)


if __name__ == "__main__":
    plot_coverage(json.loads((CONFIG.results_dir / "phase5_uncertainty.json").read_text("utf-8")))
    plot_examples()
