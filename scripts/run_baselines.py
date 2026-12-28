"""Score the baselines on one split.

Usage: python scripts/run_baselines.py validation
       python scripts/run_baselines.py test
"""

import json
import sys
import time

import pandas as pd

from rivermae.baselines.linear import predict_linear, predict_linear_lowest
from rivermae.baselines.nearest import predict_nearest
from rivermae.baselines.pca_gp import fit_pca_gp
from rivermae.config import CONFIG
from rivermae.data.store import load_dataset
from rivermae.evaluate.summary import compare, evaluate, per_river, summarise

MAIN_BASELINE = "linear"
METRICS = tuple(metric for metric, _ in CONFIG.headline)


def table(summary: dict, metric: str, kind: str) -> list[str]:
    """One Markdown table: methods as rows, gap lengths as columns."""
    gaps = list(summary)
    lines = [
        "| Method | " + " | ".join(f"{gap} hidden" for gap in gaps) + " |",
        "|---" * (len(gaps) + 1) + "|",
    ]
    for method in summary[gaps[0]]:
        cells = []
        for gap in gaps:
            s = summary[gap][method][metric]
            low, high = s[f"{kind}_ci95"]
            cells.append(f"{s[kind]:.3f} [{low:.3f}, {high:.3f}]")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return lines


def main(split: str) -> None:
    """Fit on train, score on the given split, and save everything."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    train = [river for river in rivers if splits[river.river_id] == "train"]
    wanted = [river for river in rivers if splits[river.river_id] == split]
    start = time.perf_counter()
    gp = fit_pca_gp(train, CONFIG.seed)
    print(f"GP fitted in {time.perf_counter() - start:.0f} s")
    print(f"PCA keeps {gp.pca.explained_variance_ratio_.sum():.1%} of the variance")
    methods = {
        "nearest": predict_nearest,
        "linear": predict_linear,
        "linear_lowest": predict_linear_lowest,
        "pca_gp": gp.predict,
    }
    scores = pd.concat([evaluate(name, method, wanted) for name, method in methods.items()])
    averages = per_river(scores)
    summary = summarise(averages, CONFIG.seed)
    result = {
        "split": split,
        "rivers": len(wanted),
        "hidden_sections": {
            str(gap): int(n)
            for gap, n in scores[scores["method"] == MAIN_BASELINE].groupby("gap").size().items()
        },
        "pca_explained_variance": float(gp.pca.explained_variance_ratio_.sum()),
        "summary": summary,
        "difference_from_linear": {
            method: {m: compare(averages, method, MAIN_BASELINE, m, CONFIG.seed) for m in METRICS}
            for method in methods
            if method != MAIN_BASELINE
        },
    }
    path = CONFIG.results_dir / f"phase3_baselines_{split}"
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    averages.round(5).to_csv(path.with_suffix(".csv"), lineterminator="\n")
    scores.to_csv(CONFIG.processed_data_dir / f"baseline_scores_{split}.csv", index=False)

    lines = [
        f"# Baselines on the {split} rivers",
        "",
        "Made by `scripts/run_baselines.py`. Do not edit by hand. Each river counts once.",
        "95% intervals in brackets, from drawing whole rivers again. Lower is better.",
        "Area and conveyance errors are shares: 0.30 means 30% off, at half of the full depth.",
    ]
    for metric, kind in CONFIG.headline:
        lines += ["", f"## {metric} ({kind} over rivers)", "", *table(summary, metric, kind)]
    lines += ["", "## Difference from linear, on the same rivers", ""]
    lines += ["Below zero is better than linear. If the interval includes 0, it is a tie.", ""]
    lines += ["| Method | Metric | 1 hidden | 2 hidden | 3 hidden |", "|---|---|---|---|---|"]
    for method, differences in result["difference_from_linear"].items():
        for metric, kind in CONFIG.headline:
            cells = [
                "{:+.3f} [{:+.3f}, {:+.3f}]".format(d[kind], *d[f"{kind}_ci95"])
                for d in differences[metric].values()
            ]
            lines.append(f"| {method} | {metric} ({kind}) | " + " | ".join(cells) + " |")
    lines += ["", "## Uncertainty of the Gaussian process (target: 0.90 covered)", ""]
    lines += ["| Hidden | Covered | Mean width of the range (m) |", "|---|---|---|"]
    for gap, methods_summary in summary.items():
        s = methods_summary["pca_gp"]
        covered, width = s["covered_90"]["mean"], s["interval_width_90_m"]["mean"]
        lines.append(f"| {gap} | {covered:.3f} | {width:.2f} |")
    text = "\n".join(lines) + "\n"
    path.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Total time {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("validation", "test"):
        sys.exit(__doc__)
    main(sys.argv[1])
