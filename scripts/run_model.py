"""Compare trained models with the baselines of Phase 3 on the same hidden sections.

Usage: python scripts/run_model.py validation    main model and ablations
       python scripts/run_model.py test          main model only

Run `run_baselines.py` for the same split first. Ablations are compared on validation
rivers, so that the test rivers are used for the final model and nothing else.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rivermae.baselines.pca_gp import describe, rebuild
from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.data.store import load_dataset
from rivermae.evaluate.gaps import Prediction
from rivermae.evaluate.metrics import score
from rivermae.evaluate.summary import compare, evaluate, per_river, summarise
from rivermae.model.infer import make_predictor
from rivermae.model.train import load_model

KEYS = ["gap", "river_id", "river_station"]
REFERENCES = ("linear", "linear_lowest")  # the second one is the hardest to beat at the bed
BASELINES = ("nearest", "linear", "linear_lowest", "pca_gp")


def resampling_error(rivers: list[River]) -> dict[str, float]:
    """Error of the 64 points alone. No model with this representation can do better."""
    rows = []
    for river in rivers:
        for section in river.sections[1:-1]:
            numbers, bed = describe(section)
            copy: Prediction = rebuild(numbers, bed, np.zeros(1))
            copy = Prediction(copy.offsets, copy.elevations, copy.banks)
            rows.append({"river_id": river.river_id} | score(copy, section))
    rivers_mean = pd.DataFrame(rows).groupby("river_id").mean()
    return {metric: float(rivers_mean[metric].agg(kind)) for metric, kind in CONFIG.headline}


def score_model(name: str, rivers: list[River], split: str) -> pd.DataFrame:
    """Scores of one trained model. Kept on disk, and redone if the model is newer."""
    checkpoint = CONFIG.checkpoints_dir / name / "best.pt"
    saved = CONFIG.processed_data_dir / f"model_scores_{split}_{name}.csv"
    if saved.exists() and saved.stat().st_mtime > checkpoint.stat().st_mtime:
        return pd.read_csv(saved, dtype={"river_station": str})
    print(f"Scoring {name}", flush=True)
    scores = evaluate(name, make_predictor(load_model(checkpoint)), rivers)
    scores.to_csv(saved, index=False)
    return scores


def check_same_sections(baselines: pd.DataFrame, models: list[pd.DataFrame]) -> None:
    """A comparison is only fair if every method was scored on the same sections."""
    expected = baselines[baselines["method"] == "linear"][KEYS].reset_index(drop=True)
    for scores in models:
        if not expected.equals(scores[KEYS].reset_index(drop=True)):
            raise ValueError("Baselines and model were scored on different sections")


def cell(stats: dict, kind: str, sign: str = "") -> str:
    """A number with its 95% interval."""
    low, high = stats[f"{kind}_ci95"]
    return f"{stats[kind]:{sign}.3f} [{low:{sign}.3f}, {high:{sign}.3f}]"


def verdict(stats: dict, kind: str) -> str:
    """Better, worse or tie, from the paired interval."""
    low, high = stats[f"{kind}_ci95"]
    return "better" if high < 0 else "worse" if low > 0 else "tie"


def report(split: str, result: dict, methods: list[str], mains: list[str]) -> str:
    """All tables as Markdown."""
    gaps = [str(gap) for gap in CONFIG.gap_lengths]
    header = "| Method | " + " | ".join(f"{gap} hidden" for gap in gaps) + " |"
    line = "|---" * (len(gaps) + 1) + "|"
    text = [
        f"# RiverMAE against the baselines on the {split} rivers",
        "",
        "Made by `scripts/run_model.py`. Do not edit by hand. Each river counts once.",
        "95% intervals in brackets, from drawing whole rivers again. Lower is better.",
    ]
    for metric, kind in CONFIG.headline:
        text += ["", f"## {metric} ({kind} over rivers)", "", header, line]
        for method in methods:
            cells = [cell(result["summary"][gap][method][metric], kind) for gap in gaps]
            text.append(f"| {method} | " + " | ".join(cells) + " |")
        floor = result["resampling_only"][metric]
        text.append(f"| best possible with 64 points | {floor:.3f} | | |")
    for reference in REFERENCES:
        text += ["", f"## Paired difference from {reference}, on the same rivers", ""]
        text += [f"Below zero is better than {reference}. A tie: the interval includes 0.", ""]
        text += [header.replace("Method", "Method | Metric"), "|---" + line]
        for method, differences in result[f"difference_from_{reference}"].items():
            for metric, kind in CONFIG.headline:
                pairs = [differences[metric][gap] for gap in gaps]
                cells = [f"{cell(d, kind, '+')} {verdict(d, kind)}" for d in pairs]
                text.append(f"| {method} | {metric} ({kind}) | " + " | ".join(cells) + " |")
    if len(mains) > 1:
        text += ["", f"## Spread over {len(mains)} seeds (mean ± standard deviation)", ""]
        text += [header.replace("Method", "Metric"), line]
        for metric, kind in CONFIG.headline:
            cells = []
            for gap in gaps:
                values = [result["summary"][gap][name][metric][kind] for name in mains]
                cells.append(f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}")
            text.append(f"| {metric} ({kind}) | " + " | ".join(cells) + " |")
    else:
        text += ["", "Trained with one seed only. The spread over seeds is not measured yet."]
    return "\n".join(text) + "\n"


def main(split: str) -> None:
    """Score everything that was trained, and compare."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    wanted = [river for river in rivers if splits[river.river_id] == split]
    path = CONFIG.processed_data_dir / f"baseline_scores_{split}.csv"
    baselines = pd.read_csv(path, dtype={"river_station": str})
    trained = sorted(p.parent.name for p in CONFIG.checkpoints_dir.glob("*/best.pt"))
    mains = [name for name in trained if name.startswith("main_")]
    others = [name for name in trained if name not in mains] if split == "validation" else []
    models = [score_model(name, wanted, split) for name in mains + others]
    check_same_sections(baselines, models)
    averages = per_river(pd.concat([baselines, *models]))
    metrics = [metric for metric, _ in CONFIG.headline]
    result = {
        "split": split,
        "rivers": len(wanted),
        "resampling_only": resampling_error(wanted),
        "summary": summarise(averages, CONFIG.seed),
    }
    for reference in REFERENCES:
        result[f"difference_from_{reference}"] = {
            name: {m: compare(averages, name, reference, m, CONFIG.seed) for m in metrics}
            for name in mains + others
        }
    if others:
        reference = f"main_{CONFIG.seed}"
        result["difference_from_main"] = {
            name: {m: compare(averages, name, reference, m, CONFIG.seed) for m in metrics}
            for name in others
        }
    output: Path = CONFIG.results_dir / f"phase4_model_{split}"
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = report(split, result, [*BASELINES, *mains, *others], mains)
    if others:
        text += "\n## Ablations: paired difference from the main model\n\n"
        text += "Above zero means that the removed part was useful.\n\n"
        text += "| Removed | Metric | 1 hidden | 2 hidden | 3 hidden |\n|---|---|---|---|---|\n"
        for name, differences in result["difference_from_main"].items():
            for metric, kind in CONFIG.headline:
                cells = [
                    f"{cell(d, kind, '+')} {verdict(d, kind)}" for d in differences[metric].values()
                ]
                text += f"| {name} | {metric} ({kind}) | " + " | ".join(cells) + " |\n"
    output.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("validation", "test"):
        sys.exit(__doc__)
    main(sys.argv[1])
