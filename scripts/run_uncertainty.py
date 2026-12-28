"""Phase 5: ranges that contain the truth 90% of the time, and a check of that promise.

Usage: python scripts/run_uncertainty.py

Validation rivers choose the shape of the ranges, calibration rivers set their size, and
test rivers check them. No river does two of these jobs.
"""

import json
from dataclasses import asdict

import numpy as np

from rivermae.baselines.pca_gp import fit_pca_gp
from rivermae.config import CONFIG
from rivermae.data.store import load_dataset
from rivermae.evaluate.summary import with_intervals
from rivermae.model.train import load_model
from rivermae.uncertainty.conformal import conformal_factor
from rivermae.uncertainty.spread import (
    CONSTANT,
    Cases,
    Spread,
    at_places,
    baseline_cases,
    fit_spread,
    model_cases,
)

MAIN = f"main_{CONFIG.seed}"
LABELS = {
    "rivermae": "RiverMAE, calibrated",
    "rivermae_constant": "RiverMAE, calibrated, same width everywhere",
    "gp_calibrated": "Gaussian process, calibrated",
    "gp_own": "Gaussian process, its own ranges",
}


def river_means(values: np.ndarray, rivers: np.ndarray) -> np.ndarray:
    """Average the sections of each river."""
    count = np.bincount(rivers)
    return np.bincount(rivers, values)[count > 0] / count[count > 0]


def factors(cases: Cases, spread: np.ndarray) -> tuple[float, float]:
    """Factor for single places, and for whole sections (their worst place)."""
    scores = cases.errors() / at_places(cases, spread)
    place = conformal_factor(scores, cases.rivers, CONFIG.coverage)
    return place, conformal_factor(scores.max(1), cases.rivers, CONFIG.coverage)


def check(cases: Cases, spread: np.ndarray, place: float, whole: float | None) -> dict:
    """Coverage and width on rivers that were not used for anything else."""
    error, size = cases.errors(), at_places(cases, spread)
    inside = river_means((error <= place * size).mean(1), cases.rivers)
    result = {
        "factor": place,
        "coverage": with_intervals(inside, CONFIG.seed),
        "width_m": with_intervals(
            river_means((2 * place * size).mean(1), cases.rivers), CONFIG.seed
        ),
        "coverage_of_the_worst_10_percent_of_rivers": float(np.quantile(inside, 0.1)),
        "coverage_of_each_river_sorted": np.sort(inside).round(4).tolist(),
        "share_of_rivers_below_80_percent": float((inside < 0.8).mean()),
    }
    if whole is not None:
        complete = (error <= whole * size).all(1).astype(float)
        result["whole_section"] = {
            "factor": whole,
            "coverage": with_intervals(river_means(complete, cases.rivers), CONFIG.seed),
            "width_m": with_intervals(
                river_means((2 * whole * size).mean(1), cases.rivers), CONFIG.seed
            ),
        }
    return result


def compare_shapes(cases: Cases) -> dict:
    """Which shape gives the narrowest ranges? Decided on validation rivers only.

    The rivers are cut into three random parts: fit the shape, calibrate, and measure.
    """
    rng = np.random.default_rng(CONFIG.seed)
    shapes = {
        "constant": lambda part: CONSTANT,
        "scale_and_place": lambda part: fit_spread(part, use_disagreement=False),
        "scale_place_and_disagreement": fit_spread,
    }
    found: dict[str, list] = {name: [] for name in shapes}
    for _ in range(CONFIG.choice_repeats):
        group = rng.integers(3, size=cases.rivers.max() + 1)[cases.rivers]
        fitting, calibrating, measuring = (cases.pick(group == i) for i in range(3))
        for name, make in shapes.items():
            shape: Spread = make(fitting)
            place, _ = factors(calibrating, shape(calibrating))
            size = at_places(measuring, shape(measuring))
            inside = (measuring.errors() <= place * size).mean(1)
            width = river_means((2 * place * size).mean(1), measuring.rivers).mean()
            found[name].append((river_means(inside, measuring.rivers).mean(), width))
    return {
        name: dict(zip(("coverage", "width_m"), np.mean(v, axis=0).tolist(), strict=True))
        for name, v in found.items()
    }


def by_height(cases: Cases, spread: np.ndarray, place: float) -> dict:
    """Coverage in flat, medium and high rivers. A good average can hide a bad group."""
    inside = river_means((cases.errors() <= place * at_places(cases, spread)).mean(1), cases.rivers)
    height = river_means(cases.scale[:, 0], cases.rivers)
    groups = np.searchsorted(np.quantile(height, [1 / 3, 2 / 3]), height)
    return {
        name: with_intervals(inside[groups == i], CONFIG.seed)
        for i, name in enumerate(("flat", "medium", "high"))
    }


def same_watershed(cases: Cases, spread: np.ndarray) -> dict:
    """Calibrate on half of the calibration rivers, check on the other half, many times.

    If this reaches the target and the test rivers do not, the method is right and the
    test watershed is different.
    """
    rng = np.random.default_rng(CONFIG.seed)
    found = []
    for _ in range(CONFIG.choice_repeats):
        first = (rng.random(cases.rivers.max() + 1) < 0.5)[cases.rivers]
        place, _ = factors(cases.pick(first), spread[first])
        rest = cases.pick(~first)
        inside = (rest.errors() <= place * at_places(rest, spread[~first])).mean(1)
        found.append(river_means(inside, rest.rivers).mean())
    return {"coverage": float(np.mean(found)), "std_over_halves": float(np.std(found))}


def facts(cases: Cases) -> dict:
    """How a watershed differs: height of its rivers, and size of the errors."""
    height, error = cases.scale[:, 0], cases.errors().mean(1)
    return {
        "median_height_scale_m": float(np.median(river_means(height, cases.rivers))),
        "mean_absolute_error_m": float(river_means(error, cases.rivers).mean()),
    }


def markdown(result: dict) -> str:
    """All results as text."""

    def cell(stats: dict, digits: int) -> str:
        low, high = stats["mean_ci95"]
        return f"{stats['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"

    gaps = [str(g) for g in CONFIG.gap_lengths]
    text = [
        "# Ranges around the predictions",
        "",
        "Made by `scripts/run_uncertainty.py`. Do not edit by hand. Each river counts once.",
        f"Target: {CONFIG.coverage:.0%} covered. Calibrated on {result['calibration_rivers']} "
        f"calibration rivers, checked on {result['test_rivers']} test rivers.",
        "",
        "## Share of places inside the range (mean over test rivers)",
        "",
        "| Method | " + " | ".join(f"{g} hidden" for g in gaps) + " |",
        "|---|---|---|---|",
    ]
    for name, label in LABELS.items():
        cells = [cell(result["test"][g][name]["coverage"], 3) for g in gaps]
        text.append(f"| {label} | " + " | ".join(cells) + " |")
    text += ["", "## Mean width of the range in metres, top to bottom", ""]
    text += ["| Method | " + " | ".join(f"{g} hidden" for g in gaps) + " |", "|---|---|---|---|"]
    for name, label in LABELS.items():
        cells = [cell(result["test"][g][name]["width_m"], 2) for g in gaps]
        text.append(f"| {label} | " + " | ".join(cells) + " |")
    text += ["", "## Why the test rivers miss the target", ""]
    text += ["| Hidden | Covered, same watershed | Covered, test watershed | "]
    text[-1] += "Mean error, calibration (m) | Mean error, test (m) |"
    text += ["|---|---|---|---|---|"]
    for g in gaps:
        w = result["watersheds"][g]
        text.append(
            f"| {g} | {w['same_watershed']['coverage']:.3f} "
            f"| {result['test'][g]['rivermae']['coverage']['mean']:.3f} "
            f"| {w['calibration']['mean_absolute_error_m']:.2f} "
            f"| {w['test']['mean_absolute_error_m']:.2f} |"
        )
    text += ["", "Same watershed: calibrated on half of the calibration rivers, checked on the"]
    text += ["other half, 50 times. The guarantee needs new rivers that are like the calibration"]
    text += ["rivers. The test rivers lie in another watershed, and the errors there are larger."]
    text += ["", "## Single rivers", ""]
    text += ["The average is not a promise for every river.", ""]
    text += ["| Method | Hidden | Rivers with less than 80% covered | Worst tenth: covered below |"]
    text += ["|---|---|---|---|"]
    for name, label in LABELS.items():
        for g in gaps:
            r = result["test"][g][name]
            text.append(
                f"| {label} | {g} | {r['share_of_rivers_below_80_percent']:.1%} "
                f"| {r['coverage_of_the_worst_10_percent_of_rivers']:.3f} |"
            )
    text += ["", "## Coverage by height of the river (RiverMAE, thirds of the test rivers)", ""]
    text += ["| Hidden | Flat | Medium | High |", "|---|---|---|---|"]
    for g in gaps:
        cells = [cell(v, 3) for v in result["by_height"][g].values()]
        text.append(f"| {g} | " + " | ".join(cells) + " |")
    text += ["", "## Ranges that contain a whole section, at all 200 places at once", ""]
    text += [
        "| Method | Hidden | Sections completely inside | Mean width (m) |",
        "|---|---|---|---|",
    ]
    for name in ("rivermae", "gp_calibrated"):
        for g in gaps:
            r = result["test"][g][name]["whole_section"]
            line = f"{cell(r['coverage'], 3)} | {cell(r['width_m'], 2)}"
            text.append(f"| {LABELS[name]} | {g} | {line} |")
    text += ["", "## Choice of the shape, on validation rivers only", ""]
    text += ["| Shape | Hidden | Covered | Mean width (m) |", "|---|---|---|---|"]
    for g in gaps:
        for name, r in result["shape_choice_validation"][g].items():
            text.append(f"| {name} | {g} | {r['coverage']:.3f} | {r['width_m']:.2f} |")
    return "\n".join(text) + "\n"


def main() -> None:
    """Fit the shape, calibrate, check."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    groups = {name: [r for r in rivers if splits[r.river_id] == name] for name in splits.values()}
    model = load_model(CONFIG.checkpoints_dir / MAIN / "best.pt")
    gp = fit_pca_gp(groups["train"], CONFIG.seed)
    result: dict = {
        "calibration_rivers": len(groups["calibration"]),
        "test_rivers": len(groups["test"]),
        "test": {},
        "by_height": {},
        "watersheds": {},
        "shape_choice_validation": {},
    }
    saved = {}
    for length in CONFIG.gap_lengths:
        g = str(length)
        validation, calibration, test = (
            model_cases(model, groups[name], length)
            for name in ("validation", "calibration", "test")
        )
        result["shape_choice_validation"][g] = compare_shapes(validation)
        spread = fit_spread(validation)
        place, whole = factors(calibration, spread(calibration))
        constant, _ = factors(calibration, CONSTANT(calibration))
        gp_calibration, std = baseline_cases(gp.predict, groups["calibration"], length)
        gp_place, gp_whole = factors(gp_calibration, std)
        gp_test, test_std = baseline_cases(gp.predict, groups["test"], length)
        result["test"][g] = {
            "rivermae": check(test, spread(test), place, whole),
            "rivermae_constant": check(test, CONSTANT(test), constant, None),
            "gp_calibrated": check(gp_test, test_std, gp_place, gp_whole),
            "gp_own": check(gp_test, test_std, CONFIG.z_90, None),
        }
        result["watersheds"][g] = {
            "same_watershed": same_watershed(calibration, spread(calibration)),
            "calibration": facts(calibration),
            "test": facts(test),
        }
        result["by_height"][g] = by_height(test, spread(test), place)
        saved[g] = asdict(spread) | {"place_factor": place, "section_factor": whole}
        print(f"{length} hidden: done", flush=True)
    folder = CONFIG.results_dir
    for name, content in (("phase5_uncertainty", result), ("phase5_calibration", saved)):
        text = json.dumps(content, indent=2) + "\n"
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
    text = markdown(result)
    (folder / "phase5_uncertainty.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
