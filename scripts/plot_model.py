"""Figures of Phase 4: main comparison, training history and the 10 worst failures.

Usage: python scripts/plot_model.py

Run `run_model.py test` first.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rivermae.baselines.linear import predict_linear  # noqa: E402
from rivermae.config import CONFIG  # noqa: E402
from rivermae.data.clean import River  # noqa: E402
from rivermae.data.store import load_dataset  # noqa: E402
from rivermae.evaluate.gaps import centred, make_gaps  # noqa: E402
from rivermae.model.infer import make_predictor  # noqa: E402
from rivermae.model.train import load_model  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MAIN = f"main_{CONFIG.seed}"
METHODS = {  # the same colours as in the Phase 3 figure
    "nearest": ("Copy nearest", "#257de0"),
    "pca_gp": ("PCA + Gaussian process", "#f47230"),
    "linear": ("Linear interpolation", "#00b894"),
    "linear_lowest": ("Linear, lowest points matched", "#8a8a8a"),
    MAIN: ("RiverMAE", "#6c3fc5"),
}
PANELS = (
    ("rmse_m", "mean", "Elevation error (RMSE, m)\nmean over rivers"),
    ("bed_error_m", "mean", "Lowest bed level error (m)\nmean over rivers"),
    ("conveyance_error_50%", "median", "Conveyance error at half depth (%)\nmedian over rivers"),
)
WORST = 10


def style(axis: plt.Axes) -> None:
    """Quiet axes, so that the data stands out."""
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    axis.spines[:].set_visible(False)


def plot_comparison() -> None:
    """The main figure: all methods, three metrics, three gap lengths."""
    result = json.loads((CONFIG.results_dir / "phase4_model_test.json").read_text("utf-8"))
    figure, axes = plt.subplots(1, len(PANELS), figsize=(12, 4.2), layout="constrained")
    for axis, (metric, kind, title) in zip(axes, PANELS, strict=True):
        scale = 100 if metric.startswith("conveyance") else 1
        shifts = np.linspace(-0.12, 0.12, len(METHODS))
        for shift, (method, (label, color)) in zip(shifts, METHODS.items(), strict=True):
            stats = [result["summary"][str(g)][method][metric] for g in CONFIG.gap_lengths]
            middle = [s[kind] * scale for s in stats]
            low = [(s[kind] - s[f"{kind}_ci95"][0]) * scale for s in stats]
            high = [(s[f"{kind}_ci95"][1] - s[kind]) * scale for s in stats]
            x = [g + shift for g in CONFIG.gap_lengths]
            axis.errorbar(x, middle, [low, high], color=color, label=label, linewidth=2, marker="o")
        axis.set_title(title, loc="left", fontsize=10, color=INK)
        axis.set_xlabel("Sections hidden in a row", fontsize=9, color=MUTED)
        axis.set_xticks(CONFIG.gap_lengths)
        axis.set_ylim(bottom=0)
        style(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=9)
    title = f"RiverMAE and the baselines on {result['rivers']} test rivers (lower is better)"
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(CONFIG.results_dir / "phase4_model_test.png", dpi=130)


def plot_training() -> None:
    """Validation error after every epoch, against linear interpolation (epoch 0)."""
    log = json.loads((CONFIG.results_dir / f"phase4_training_{MAIN}.json").read_text("utf-8"))
    figure, axis = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    epochs = [entry["epoch"] for entry in log["epochs"]]
    errors = [entry["validation"]["mean"] for entry in log["epochs"]]
    axis.plot(epochs, errors, color=METHODS[MAIN][1], linewidth=2, marker="o", markersize=5)
    axis.axhline(errors[0], color=METHODS["linear"][1], linewidth=1.5, linestyle="--")
    axis.annotate(
        "Linear interpolation (the untrained model)",
        (epochs[-1], errors[0]),
        xytext=(0, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    axis.set_xlabel("Epoch", fontsize=9, color=MUTED)
    title = "Validation RMSE (m), mean of 1, 2 and 3 hidden sections"
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    style(axis)
    figure.savefig(CONFIG.results_dir / "phase4_training.png", dpi=130)


def describe_failures(scores: pd.DataFrame, rivers: list[River]) -> pd.DataFrame:
    """Facts about every test section with one hidden, to see what the bad ones share."""
    facts = []
    for river in rivers:
        for gap, (hidden,) in make_gaps(river, 1):
            up, down, truth = (centred(s) for s in (gap.upstream[-1], gap.downstream[0], hidden))
            width = np.ptp(truth.offsets)
            guess = (np.ptp(up.offsets) + np.ptp(down.offsets)) / 2
            near = min(
                gap.upstream[-1].distance - hidden.distance,
                hidden.distance - gap.downstream[0].distance,
            )
            facts.append(
                {
                    "river_id": river.river_id,
                    "river_station": hidden.river_station,
                    "section_height_m": np.ptp(truth.elevations),
                    "section_width_m": width,
                    "width_unlike_neighbours": abs(np.log(width / guess)),
                    "end_height_unlike_neighbours_m": np.mean(
                        [
                            abs(truth.elevations[i] - (up.elevations[i] + down.elevations[i]) / 2)
                            for i in (0, -1)
                        ]
                    ),
                    "distance_to_nearest_m": near,
                }
            )
    keys = ["river_id", "river_station"]
    return scores.merge(pd.DataFrame(facts), on=keys, validate="one_to_one")


def plot_worst() -> None:
    """The 10 sections with the largest error, one hidden. Also saves the pattern as numbers."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    rivers = [river for river in rivers if splits[river.river_id] == "test"]
    text = {"river_station": str}
    folder = CONFIG.processed_data_dir
    ours = pd.read_csv(folder / f"model_scores_test_{MAIN}.csv", dtype=text)
    baselines = pd.read_csv(folder / "baseline_scores_test.csv", dtype=text)
    linear = baselines[baselines["method"] == "linear"]
    keys = ["gap", "river_id", "river_station"]
    scores = ours.merge(linear[[*keys, "rmse_m"]], on=keys, suffixes=("", "_linear"))
    scores = describe_failures(scores[scores["gap"] == 1], rivers)
    scores = scores.sort_values("rmse_m", ascending=False).reset_index(drop=True)

    share = max(1, len(scores) // 20)
    facts = [
        "section_height_m",
        "section_width_m",
        "width_unlike_neighbours",
        "end_height_unlike_neighbours_m",
        "distance_to_nearest_m",
        "rmse_m",
        "rmse_m_linear",
    ]
    numbers = ["river_id", "river_station", "rmse_m", "rmse_m_linear", *facts[:5]]
    pattern = {
        "sections": len(scores),
        "worst_5_percent_median": scores.head(share)[facts].median().to_dict(),
        "all_median": scores[facts].median().to_dict(),
        "rank_correlation_with_rmse": {
            fact: float(scores[fact].corr(scores["rmse_m"], method="spearman"))
            for fact in facts
            if fact != "rmse_m"
        },
        "share_of_worst_5_percent_also_in_worst_5_percent_of_linear": float(
            scores.head(share).index.isin(scores["rmse_m_linear"].nlargest(share).index).mean()
        ),
        "rivers_in_worst_10": int(scores.head(WORST)["river_id"].nunique()),
        "worst_10": scores.head(WORST)[numbers].round(3).to_dict("records"),
    }
    path = CONFIG.results_dir / "phase4_worst.json"
    path.write_text(json.dumps(pattern, indent=2) + "\n", encoding="utf-8")

    predict = make_predictor(load_model(CONFIG.checkpoints_dir / MAIN / "best.pt"))
    figure, axes = plt.subplots(2, 5, figsize=(17, 7), layout="constrained")
    by_id = {river.river_id: river for river in rivers}
    for axis, row in zip(axes.flat, scores.head(WORST).itertuples(), strict=True):
        gap, hidden = next(
            (g, h[0])
            for g, h in make_gaps(by_id[row.river_id], 1)
            if h[0].river_station == row.river_station
        )
        for neighbour in (gap.upstream[-1], gap.downstream[0]):
            shape = centred(neighbour)
            axis.plot(shape.offsets, shape.elevations, color="#bbbbbb", linewidth=1)
        axis.plot([], [], color="#bbbbbb", linewidth=1, label="Visible neighbours")
        truth, line, model = centred(hidden), predict_linear(gap)[0], predict(gap)[0]
        axis.plot(truth.offsets, truth.elevations, color=INK, linewidth=2, label="Truth")
        color = METHODS["linear"][1]
        axis.plot(line.offsets, line.elevations, color=color, linewidth=1.5, label="Linear")
        color = METHODS[MAIN][1]
        axis.plot(model.offsets, model.elevations, color=color, linewidth=1.5, label="RiverMAE")
        name = by_id[row.river_id].name.title()
        axis.set_title(
            f"{name}, station {row.river_station}\n"
            f"RiverMAE {row.rmse_m:.1f} m, linear {row.rmse_m_linear:.1f} m",
            loc="left",
            fontsize=9,
            color=INK,
        )
        style(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    for axis in axes[1]:
        axis.set_xlabel("Metres from the channel centre", fontsize=8, color=MUTED)
    figure.supylabel("Elevation (m)", fontsize=9, color=MUTED)
    title = "The 10 test sections with the largest RiverMAE error (one section hidden)"
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    figure.savefig(CONFIG.results_dir / "phase4_worst.png", dpi=110)


if __name__ == "__main__":
    plot_comparison()
    plot_training()
    plot_worst()
