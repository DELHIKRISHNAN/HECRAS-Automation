"""Phase 6: put SYNTHETIC mistakes into clean sections, and see who finds them.

Usage: python scripts/run_survey_errors.py

The limits of the alarms are chosen on clean validation sections. The mistakes are put
into test sections. Every test section gets one mistake of each kind, one at a time.
"""

import json
from dataclasses import asdict

import numpy as np

from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.data.store import load_dataset
from rivermae.evaluate.summary import with_intervals
from rivermae.model.dataset import SectionTable
from rivermae.model.train import load_model
from rivermae.tasks.rules import level_score, robust_z, spike_scores
from rivermae.tasks.survey_errors import (
    LEVEL_MISTAKES,
    POINT_MISTAKES,
    Survey,
    as_cases,
    average_precision,
    expect,
    linear_residuals,
    points_to_mistake,
    precision_recall,
    range_scores,
    residuals,
    surveys_of,
)
from rivermae.uncertainty.conformal import conformal_factor
from rivermae.uncertainty.spread import Spread, fit_spread

LABELS = {
    "spike": "Spike rule (points beside it)",
    "linear": "Linear interpolation, robust z-score",
    "rivermae": "RiverMAE",
}
CURVE_POINTS = 60  # enough for a smooth line in the figure


class Checks:
    """All methods for one group of rivers."""

    def __init__(self, rivers: list[River], spread: Spread | None) -> None:
        """Without a spread, it is learned from the first (clean) point check."""
        self.rivers, self.spread = rivers, spread
        self.table = SectionTable(rivers)
        self.model = load_model(CONFIG.checkpoints_dir / f"main_{CONFIG.seed}" / "best.pt")

    def _linear(self, surveys: list[Survey]) -> list[np.ndarray]:
        return [linear_residuals(s, self.rivers[s.river]) for s in surveys]

    def points(self, surveys: list[Survey]) -> dict[str, list[np.ndarray]]:
        """One score per surveyed point."""
        expected = expect(self.model, self.table, surveys, hide=1)
        if self.spread is None:
            self.spread = fit_spread(as_cases(surveys, expected))
        return {
            "spike": [spike_scores(s.section) for s in surveys],
            "linear": [robust_z(r) for r in self._linear(surveys)],
            "rivermae": range_scores(surveys, expected, self.spread),
        }

    def levels(self, surveys: list[Survey]) -> dict[str, np.ndarray]:
        """One score per section."""
        expected = expect(self.model, self.table, surveys, hide=None)
        return {
            "linear": np.array([level_score(r) for r in self._linear(surveys)]),
            "rivermae": np.array([level_score(r) for r in residuals(surveys, expected)]),
        }


def per_river(values: np.ndarray, rivers: np.ndarray) -> dict:
    """Mean over rivers with its interval, as in all other phases."""
    count = np.bincount(rivers)
    means = np.bincount(rivers, values)[count > 0] / count[count > 0]
    return with_intervals(means, CONFIG.seed)


def group_names() -> list[str]:
    """Names of the size groups."""
    borders = CONFIG.error_sizes
    middle = [f"{a:g} to {b:g} m" for a, b in zip(borders, borders[1:], strict=False)]
    return [f"below {borders[0]:g} m", *middle, f"above {borders[-1]:g} m"]


def by_size(kind: str, size: np.ndarray, found: np.ndarray, rivers: np.ndarray) -> dict:
    """Recall for small and large mistakes."""
    if kind == "level shift":
        groups = {f"{shift:g} m": np.isclose(size, shift) for shift in CONFIG.level_shifts}
    else:
        group = np.searchsorted(CONFIG.error_sizes, size, side="right")
        groups = {name: group == i for i, name in enumerate(group_names())}
    return {
        name: {"sections": int(rows.sum()), "recall": per_river(found[rows], rivers[rows])}
        for name, rows in groups.items()
        if rows.any()
    }


def judge(
    kind: str, surveys: list[Survey], scores: dict, clean: dict[str, np.ndarray], limits: dict
) -> dict:
    """Recall, precision and the whole curve of every method for one kind of mistake."""
    rivers = np.array([s.river for s in surveys])
    size = np.array([s.size for s in surveys])
    result: dict = {}
    alarms = {}
    for method, values in scores.items():
        if kind in POINT_MISTAKES:
            highest = np.array([v.max() for v in values])
            located = np.array(
                [points_to_mistake(v, s) for v, s in zip(values, surveys, strict=True)]
            )
        else:
            highest, located = values, np.ones(len(surveys), dtype=bool)
        alarm = highest > limits[method]
        found = alarms[method] = (alarm & located).astype(float)
        precision, recall = precision_recall(highest, located, clean[method])
        shown = np.unique(np.linspace(0, len(recall) - 1, CURVE_POINTS).astype(int))
        all_alarms = alarm.sum() + (clean[method] > limits[method]).sum()
        result[method] = {
            "recall": per_river(found, rivers),
            "precision": float(found.sum() / max(all_alarms, 1)),
            "average_precision": average_precision(precision, recall),
            "by_size": by_size(kind, size, found, rivers),
            "curve": {
                "precision": precision[shown].round(4).tolist(),
                "recall": recall[shown].round(4).tolist(),
            },
        }
    for method in scores:
        if method != "rivermae":
            result[f"rivermae_minus_{method}"] = per_river(
                alarms["rivermae"] - alarms[method], rivers
            )
    return result


def cell(stats: dict, digits: int = 1) -> str:
    """Percent with its interval."""
    low, high = (100 * v for v in stats["mean_ci95"])
    return f"{100 * stats['mean']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def markdown(result: dict) -> str:
    """All tables."""
    text = [
        "# Finding mistakes in surveys",
        "",
        "Made by `scripts/run_survey_errors.py`. Do not edit by hand. **All mistakes are",
        "SYNTHETIC**: they were put into clean test sections on purpose. Each river counts once.",
        f"{result['test_sections']} test sections, one mistake of each kind in each of them.",
        "The limit of every method was chosen on validation rivers, for "
        f"{100 * CONFIG.false_alarms:.0f} false alarms per 100 clean sections.",
        "",
        "## False alarms per 100 clean test sections",
        "",
        "| Check | Method | False alarms |",
        "|---|---|---|",
    ]
    for check, methods in result["false_alarms"].items():
        for method, stats in methods.items():
            text.append(f"| {check} | {LABELS[method]} | {cell(stats)} |")
    text += ["", "## Mistakes found (recall in %)", ""]
    text += ["For single values, the alarm must also point to the wrong value or the one beside"]
    text += ["it. Precision is for equal numbers of wrong and clean sections.", ""]
    text += [
        "| Mistake | Method | Found | Precision | Average precision |",
        "|---|---|---|---|---|",
    ]
    for kind, methods in result["mistakes"].items():
        for method in LABELS:
            if method in methods:
                m = methods[method]
                text.append(
                    f"| {kind} | {LABELS[method]} | {cell(m['recall'])} "
                    f"| {100 * m['precision']:.1f} | {m['average_precision']:.3f} |"
                )
    text += ["", "## RiverMAE minus the other method, on the same rivers", ""]
    text += ["Percentage points of mistakes found. Above zero is better for RiverMAE.", ""]
    text += ["| Mistake | Against | Difference |", "|---|---|---|"]
    for kind, methods in result["mistakes"].items():
        for method in ("spike", "linear"):
            if f"rivermae_minus_{method}" in methods:
                stats = methods[f"rivermae_minus_{method}"]
                text.append(f"| {kind} | {LABELS[method]} | {cell(stats)} |")
    text += ["", "## Found, by size of the mistake (%)", ""]
    for kind, methods in result["mistakes"].items():
        names = [m for m in LABELS if m in methods]
        text += [f"### {kind.capitalize()}", ""]
        text += ["| Size | Sections | " + " | ".join(LABELS[m] for m in names) + " |"]
        text += ["|---|---|" + "---|" * len(names)]
        for size, first in methods[names[0]]["by_size"].items():
            cells = [cell(methods[m]["by_size"][size]["recall"], 0) for m in names]
            text.append(f"| {size} | {first['sections']} | " + " | ".join(cells) + " |")
        text.append("")
    return "\n".join(text).rstrip() + "\n"


def main() -> None:
    """Limits on validation, mistakes on test."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    validation, test = (
        [r for r in rivers if splits[r.river_id] == name] for name in ("validation", "test")
    )
    clean = surveys_of(validation)
    owner = np.array([s.river for s in clean])
    checks = Checks(validation, spread=None)
    highest = {k: np.array([v.max() for v in values]) for k, values in checks.points(clean).items()}
    groups = {"single values": highest, "level of the section": checks.levels(clean)}
    limits = {
        check: {m: conformal_factor(v, owner, 1 - CONFIG.false_alarms) for m, v in scores.items()}
        for check, scores in groups.items()
    }
    print("Limits chosen on validation:", limits, flush=True)

    checks = Checks(test, spread=checks.spread)
    clean = surveys_of(test)
    owner = np.array([s.river for s in clean])
    highest = {k: np.array([v.max() for v in values]) for k, values in checks.points(clean).items()}
    groups = {"single values": highest, "level of the section": checks.levels(clean)}
    assert checks.spread is not None
    result: dict = {
        "note": "All mistakes are SYNTHETIC.",
        "test_sections": len(clean),
        "test_rivers": len(np.unique(owner)),
        "limits": limits,
        "point_spread": asdict(checks.spread),
        "false_alarms": {
            check: {m: per_river((v > limits[check][m]).astype(float), owner) for m, v in s.items()}
            for check, s in groups.items()
        },
        "mistakes": {},
    }
    for number, (kind, make) in enumerate((POINT_MISTAKES | LEVEL_MISTAKES).items()):
        # Each kind has its own random numbers, so adding a kind changes no other result.
        rng = np.random.default_rng([CONFIG.seed, number])
        wrong = [make(s, rng) for s in clean]
        single = kind in POINT_MISTAKES
        check = "single values" if single else "level of the section"
        scores = checks.points(wrong) if single else checks.levels(wrong)
        result["mistakes"][kind] = judge(kind, wrong, scores, groups[check], limits[check])
        print(f"{kind}: done", flush=True)
    path = CONFIG.results_dir / "phase6_survey_errors"
    path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))


if __name__ == "__main__":
    main()
