"""Collect every number that the README and the report mention from the result files.

The texts are templates with names such as {rmse_ours}. Nobody types a result by hand,
so a text can never disagree with the results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from rivermae.config import CONFIG

MAIN = f"main_{CONFIG.seed}"
METHODS = {
    "nearest": "Copy the nearest section",
    "linear": "Linear interpolation",
    "linear_lowest": "Linear, lowest points matched",
    "pca_gp": "PCA + Gaussian process",
    MAIN: "**RiverMAE**",
}


def load(name: str) -> dict:
    """One result file."""
    return json.loads((CONFIG.results_dir / f"{name}.json").read_text(encoding="utf-8"))


def interval(stats: dict, kind: str = "mean", digits: int = 2, factor: float = 1.0) -> str:
    """A number with its 95% interval."""
    low, high = (factor * v for v in stats[f"{kind}_ci95"])
    return f"{factor * stats[kind]:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def percent(value: float, digits: int = 1) -> str:
    """0.873 becomes 87.3%."""
    return f"{100 * value:.{digits}f}%"


def main_table(gap: str = "1") -> str:
    """The main results table: missing sections, all methods."""
    summary = load("phase4_model_test")["summary"][gap]
    lines = [
        "| Method | Elevation RMSE (m) | Lowest bed error (m) | Conveyance error (%) |",
        "|---|---|---|---|",
    ]
    for method, label in METHODS.items():
        m = summary[method]
        cells = (
            interval(m["rmse_m"]),
            interval(m["bed_error_m"]),
            interval(m["conveyance_error_50%"], "median", 0, 100),
        )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def gap_table() -> str:
    """Paired differences from linear for each gap length."""
    differences = load("phase4_model_test")["difference_from_linear"][MAIN]
    names = {
        "rmse_m": ("Elevation RMSE (m), mean", "mean", 3, 1),
        "area_error_50%": ("Area error (points), median", "median", 1, 100),
        "conveyance_error_50%": ("Conveyance error (points), median", "median", 1, 100),
    }
    lines = ["| RiverMAE minus linear | 1 hidden | 2 hidden | 3 hidden |", "|---|---|---|---|"]
    for metric, (label, kind, digits, factor) in names.items():
        cells = []
        for stats in differences[metric].values():
            low, high = stats[f"{kind}_ci95"]
            tie = " tie" if low <= 0 <= high else ""
            cells.append(interval(stats, kind, digits, factor) + tie)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def range_table() -> str:
    """Coverage and width of the ranges."""
    test = load("phase5_uncertainty")["test"]["1"]
    labels = {
        "rivermae": "**RiverMAE**, calibrated",
        "rivermae_constant": "RiverMAE, same width everywhere",
        "gp_own": "Gaussian process, its own ranges",
        "gp_calibrated": "Gaussian process, calibrated",
    }
    lines = [
        "| Method | Truth inside (%) | Mean width (m) | Rivers with less than 80% inside |",
        "|---|---|---|---|",
    ]
    for name, label in labels.items():
        r = test[name]
        lines.append(
            f"| {label} | {interval(r['coverage'], 'mean', 1, 100)} | {r['width_m']['mean']:.2f} "
            f"| {percent(r['share_of_rivers_below_80_percent'], 0)} |"
        )
    return "\n".join(lines)


def error_table() -> str:
    """Synthetic survey mistakes found by each method."""
    result = load("phase6_survey_errors")
    methods = ("spike", "linear", "rivermae")
    lines = [
        "| Synthetic mistake | Spike rule | Linear interpolation | RiverMAE |",
        "|---|---|---|---|",
    ]
    for kind, found in result["mistakes"].items():
        cells = [percent(found[m]["recall"]["mean"], 0) if m in found else "-" for m in methods]
        lines.append(f"| {kind.capitalize()} | " + " | ".join(cells) + " |")
    alarms = result["false_alarms"]["single values"]
    cells = [f"{100 * alarms[m]['mean']:.1f}" for m in methods]
    lines.append(
        "| False alarms per 100 clean sections, single values | " + " | ".join(cells) + " |"
    )
    return "\n".join(lines)


def numbers() -> dict[str, str]:
    """Every value that a template may use."""
    geometry, data = load("phase1_checks"), load("phase2_data_report")
    test, training = load("phase4_model_test"), load(f"phase4_training_{MAIN}")
    first, validation = load("phase4_first_version_test"), load("phase4_model_validation")
    worst, ranges = load("phase4_worst"), load("phase5_uncertainty")
    errors, banks = load("phase6_survey_errors"), load("phase7_bank_labels")
    onnx = load("phase8_onnx")
    one, linear = test["summary"]["1"][MAIN], test["summary"]["1"]["linear"]
    gain = test["difference_from_linear"][MAIN]["rmse_m"]["1"]
    bed_gain = test["difference_from_linear_lowest"][MAIN]["bed_error_m"]["1"]
    masks = validation["difference_from_main"]["whole_sections_only"]["rmse_m"]["1"]
    ours, shift = ranges["test"]["1"]["rivermae"], ranges["watersheds"]["1"]
    gp = ranges["test"]["1"]["gp_own"]
    splits = data["splits"]
    minutes = sum(entry.get("seconds", 0) for entry in training["epochs"]) / 60
    hecras = geometry["comparison_with_hecras"]
    levels = banks["lower_bank_minus_water_level"]
    return {
        "main_table": main_table(),
        "gap_table": gap_table(),
        "range_table": range_table(),
        "error_table": error_table(),
        "rivers": f"{data['rivers']}",
        "sections": f"{data['sections']}",
        "train_rivers": f"{splits['train']['rivers']}",
        "validation_rivers": f"{splits['validation']['rivers']}",
        "calibration_rivers": f"{splits['calibration']['rivers']}",
        "test_rivers": f"{splits['test']['rivers']}",
        "watersheds": f"{sum(len(s['watersheds']) for s in splits.values())}",
        "test_sections": f"{worst['sections']}",
        "duplicates": f"{data['removed']['exact duplicate']}",
        "spacing": f"{data['distance_between_sections_m']['median']:.0f}",
        "files": f"{geometry['counts']['files']}",
        "identical": f"{geometry['counts']['identical_round_trips']}",
        "compared_rows": f"{hecras['rows']}",
        "area_match": percent(hecras["area"]["within_1_percent_share"]),
        "conveyance_match": percent(hecras["conveyance"]["within_1_percent_share"]),
        "parameters": f"{training['parameters'] / 1e6:.1f}",
        "epochs": f"{training['epochs'][-1]['epoch']}",
        "minutes": f"{minutes:.0f}",
        "resampling": f"{test['resampling_only']['rmse_m']:.3f}",
        "rmse_ours": f"{one['rmse_m']['mean']:.2f}",
        "rmse_linear": f"{linear['rmse_m']['mean']:.2f}",
        "gain": f"{-gain['mean']:.3f}",
        "gain_low": f"{-gain['mean_ci95'][1]:.3f}",
        "gain_high": f"{-gain['mean_ci95'][0]:.3f}",
        "gain_percent": f"{-100 * gain['mean'] / linear['rmse_m']['mean']:.0f}%",
        "bed_gain": f"{-bed_gain['mean']:.3f}",
        "bed_first": f"{first['summary']['1'][MAIN]['bed_error_m']['mean']:.2f}",
        "bed_ours": f"{one['bed_error_m']['mean']:.2f}",
        "masks": f"{-masks['mean']:.3f}",
        "worst_shared": percent(
            worst["share_of_worst_5_percent_also_in_worst_5_percent_of_linear"], 0
        ),
        "covered": percent(ours["coverage"]["mean"]),
        "covered_home": percent(shift["same_watershed"]["coverage"]),
        "error_home": f"{shift['calibration']['mean_absolute_error_m']:.2f}",
        "error_away": f"{shift['test']['mean_absolute_error_m']:.2f}",
        "narrower": percent(1 - ours["width_m"]["mean"] / gp["width_m"]["mean"], 0),
        "whole_width": f"{ours['whole_section']['width_m']['mean']:.1f}",
        "digit_spike": percent(errors["mistakes"]["wrong digit"]["spike"]["recall"]["mean"], 0),
        "digit_ours": percent(errors["mistakes"]["wrong digit"]["rivermae"]["recall"]["mean"], 0),
        "bank_sections": f"{banks['sections_with_results']}",
        "one_level": percent(banks["one_level_explains_both_banks"], 0),
        "one_level_moved": percent(banks["the_same_after_moving_one_bank"], 0),
        "exact_10": percent(banks["both_banks_exactly_at_the_water_edge"]["10-year"], 0),
        "exact_25": percent(banks["both_banks_exactly_at_the_water_edge"]["25-year"], 0),
        "bank_gap_cm": f"{100 * abs(levels['10-year']['median_m']):.0f}",
        "onnx_sections": f"{onnx['compared_sections']}",
        "onnx_mm": f"{math.ceil(1000 * max(onnx['largest_difference_m'].values()))}",
        "onnx_ms": f"{onnx['time_per_gap']['onnx']['median_ms']:.0f}",
        "trapezoids": f"{banks['sections_with_a_note']}",
    }


def fill(template: Path) -> str:
    """Put the numbers into a text. An unknown name is an error, not an empty space."""
    return template.read_text(encoding="utf-8").format(**numbers())
