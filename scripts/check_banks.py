"""Phase 7, first step: where do the bank stations of the Texas files come from?

Usage: python scripts/check_banks.py data/raw/ble_12090301/12090301_Models.zip
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rivermae.config import CONFIG  # noqa: E402
from rivermae.geometry.parser import parse_bytes  # noqa: E402
from rivermae.tasks.banks import (  # noqa: E402
    move_bank,
    nearest_points,
    one_level_explains,
    water_edge,
)

FEET = 0.3048
PROFILES = ("10-year", "25-year", "50-year", "100-year", "500-year")
ROW = re.compile(
    rf"\s*\S.*?\s+(?P<station>\S+)\s+(?P<profile>{'|'.join(PROFILES)})"
    r"\s+[\d.]+\s+-?[\d.]+\s+(?P<level>-?[\d.]+)"
)
NOTE = re.compile(r'<FieldData .*?<Source Options="\d+">\s*<!\[CDATA\[(.*?)\]\]>', re.DOTALL)
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"


def water_levels(table: str) -> dict[str, dict[str, float]]:
    """Computed water level of each section and flood, from a HEC-RAS result table."""
    found: dict[str, dict[str, float]] = defaultdict(dict)
    for line in table.splitlines():
        if row := ROW.match(line):
            found[row["station"]][row["profile"]] = float(row["level"])
    return found


def study(archive: ZipFile) -> tuple[Counter, dict, list]:
    """Read every model once. Values are in feet, as in the files."""
    names = set(archive.namelist())
    rng = np.random.default_rng(CONFIG.seed)
    notes: Counter = Counter()
    facts: dict[str, list] = defaultdict(list)
    examples = []
    for name in sorted(names):
        if name.endswith(".xml"):
            text = archive.read(name).decode("latin-1")
            for part in text.split("<CrossSection ")[1:]:
                note = NOTE.search(part)
                notes[note.group(1).strip() if note else "no note"] += 1
        table = f"{name.rsplit('/', 1)[0]}/_XsOutData/XsOutData.txt"
        if not name.endswith(".g01") or table not in names:
            continue
        levels = water_levels(archive.read(table).decode("latin-1"))
        for section in parse_bytes(archive.read(name)).cross_sections():
            water = levels.get(section.river_station, {})
            if section.banks is None or section.interpolated or len(water) < len(PROFILES):
                continue
            x, z = section.stations, section.elevations
            left, right = nearest_points(x, section.banks)
            if right - left < 2:
                continue
            facts["on_a_point"].append(
                max(abs(x[left] - section.banks[0]), abs(x[right] - section.banks[1])) < 0.01
            )
            facts["one_level"].append(one_level_explains(z, left, right))
            moved = move_bank(left, right, len(z), rng)
            facts["one_level_moved"].append(one_level_explains(z, *moved))
            low = min(z[left], z[right])
            low_moved = min(z[moved[0]], z[moved[1]])
            for profile in PROFILES:
                facts[f"gap {profile}"].append(low - water[profile])
            facts["gap moved"].append(low_moved - water["10-year"])
            bottom = left + 1 + int(np.argmin(z[left + 1 : right]))
            for profile in PROFILES:
                same = water_edge(z, bottom, water[profile]) == (left, right)
                facts[f"edge {profile}"].append(same)
            edge = water_edge(z, bottom, water["10-year"])
            if edge == (left, right) and len(z) < 200:
                examples.append((name.rsplit("/", 1)[-1][:-4], section, water["10-year"]))
    return notes, {k: np.array(v) for k, v in facts.items()}, examples


def summary(notes: Counter, facts: dict) -> dict:
    """All findings as numbers."""
    tolerance = CONFIG.level_tolerance_ft

    def gap(values: np.ndarray) -> dict:
        return {
            "median_m": float(np.median(values) * FEET),
            "median_absolute_m": float(np.median(np.abs(values)) * FEET),
            "share_within_tolerance": float(np.mean(np.abs(values) <= tolerance)),
        }

    return {
        "sections_with_a_note": sum(notes.values()),
        "notes": dict(notes.most_common(5)),
        "sections_with_results": len(facts["one_level"]),
        "banks_exactly_on_a_ground_point": float(facts["on_a_point"].mean()),
        "one_level_explains_both_banks": float(facts["one_level"].mean()),
        "the_same_after_moving_one_bank": float(facts["one_level_moved"].mean()),
        "tolerance_m": tolerance * FEET,
        "lower_bank_minus_water_level": {p: gap(facts[f"gap {p}"]) for p in PROFILES},
        "moved_bank_minus_10_year_level": gap(facts["gap moved"]),
        "both_banks_exactly_at_the_water_edge": {
            p: float(facts[f"edge {p}"].mean()) for p in PROFILES
        },
    }


def markdown(r: dict) -> str:
    """The findings as text."""
    text = [
        "# Where do the bank stations come from?",
        "",
        "Made by `scripts/check_banks.py`. Do not edit by hand. All sections of the Texas files",
        "that come with HEC-RAS results, before any cleaning.",
        "",
        "## The channel was calculated, not surveyed",
        "",
        "| Note about the field data in the model files | Sections |",
        "|---|---|",
        *[f"| {note} | {count} |" for note, count in r["notes"].items()],
        "",
        "## The banks lie at the edge of a computed flood",
        "",
        "| Check | Original banks | One bank moved by 1 to 3 points |",
        "|---|---|---|",
        f"| One water level explains both banks | {r['one_level_explains_both_banks']:.1%} "
        f"| {r['the_same_after_moving_one_bank']:.1%} |",
        f"| Lower bank within {r['tolerance_m']:.2f} m of the 10-year level "
        f"| {r['lower_bank_minus_water_level']['10-year']['share_within_tolerance']:.1%} "
        f"| {r['moved_bank_minus_10_year_level']['share_within_tolerance']:.1%} |",
        "",
        "| Flood | Lower bank minus water level, median (m) | Median distance (m) "
        "| Both banks exactly at the water's edge |",
        "|---|---|---|---|",
    ]
    for profile, g in r["lower_bank_minus_water_level"].items():
        exact = r["both_banks_exactly_at_the_water_edge"][profile]
        text.append(
            f"| {profile} | {g['median_m']:+.2f} | {g['median_absolute_m']:.2f} | {exact:.1%} |"
        )
    text += ["", f"Sections compared: {r['sections_with_results']}. The match cannot be perfect:"]
    text += ["moving the banks changes the computed water levels, and only the last run is saved."]
    return "\n".join(text) + "\n"


def plot(examples: list) -> None:
    """Three random sections in which the banks are exactly the edge of the 10-year flood."""
    rng = np.random.default_rng(CONFIG.seed)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, index in zip(axes, rng.choice(len(examples), 3, replace=False), strict=True):
        name, section, level = examples[index]
        x, z = section.stations * FEET, section.elevations * FEET
        banks = np.array(section.banks) * FEET
        middle, half = banks.mean(), max(np.ptp(banks), 10)
        shown = np.abs(x - middle) < 1.5 * half
        x, z = x[shown] - middle, z[shown]
        axis.fill_between(
            x, z, level * FEET, where=(np.abs(x) <= np.ptp(banks) / 2) & (z < level * FEET),
            interpolate=True, color=BLUE, alpha=0.25, linewidth=0, label="Computed 10-year flood",
        )  # fmt: skip
        axis.plot(x, z, color=INK, linewidth=1.8, label="Ground in the file")
        at = banks - middle
        axis.plot(at, np.interp(at, x, z), "o", color="#f47230", label="Bank stations in the file")
        axis.set_title(f"{name}, station {section.river_station}", loc="left", fontsize=10)
        axis.set_xlabel("Metres from the middle of the banks", fontsize=8, color=MUTED)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("Elevation (m)", fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    figure.savefig(CONFIG.results_dir / "phase7_bank_labels.png", dpi=120)


def main(path: Path) -> None:
    """Study the archive and save the findings."""
    with ZipFile(path) as archive:
        notes, facts, examples = study(archive)
    result = summary(notes, facts)
    output = CONFIG.results_dir / "phase7_bank_labels"
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    plot(examples)
    print(markdown(result))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
