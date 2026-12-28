"""Check the geometry code on every real file in a model archive.

Usage: python scripts/check_geometry.py data/raw/ble_12090301/12090301_Models.zip

The archive is read in memory and never unpacked. Results go to
results/phase1_checks.json.
"""

import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from rivermae.config import CONFIG
from rivermae.geometry.hydraulics import MANNING_FACTOR_FEET, conveyance, section_hydraulics
from rivermae.geometry.parser import CrossSection, parse_bytes
from rivermae.geometry.validate import Severity, check_section
from rivermae.geometry.writer import EditError, NewSection, insert_section, replace_section

# Sections with these lines have parts that HEC-RAS leaves out of the flow area.
REDUCED_FLOW_KEYS = ("#XS Ineff", "#Block Obstruct", "Levee=")
MIN_SLOPE = 1e-4  # printed with 6 decimals, so smaller slopes are too rough
RESULT_ROW = re.compile(
    r"^\s*\S.*?\s(?P<station>[\d.]+\*?)\s+(?P<profile>\S+)\s+(?P<flow>[\d.]+)\s+(?P<bed>-?[\d.]+)"
    r"\s+(?P<level>-?[\d.]+)\s(?P<critical>.{11})\s*(?P<energy>-?[\d.]+)\s+(?P<slope>[\d.]+)"
    r"\s+(?P<speed>[\d.]+)\s+(?P<area>[\d.]+)\s+(?P<width>[\d.]+)"
)


def as_new(section: CrossSection) -> NewSection:
    """Use a section's own values as if they came from a survey."""
    return NewSection(section.stations, section.elevations, section.banks, section.manning)


def largest_change(a: CrossSection, b: CrossSection) -> float:
    """Largest difference in any station or elevation."""
    return max(
        float(np.abs(a.stations - b.stations).max()),
        float(np.abs(a.elevations - b.elevations).max()),
    )


def check_rewrite(data: bytes) -> tuple[int, int, float]:
    """Replace every valid section by itself and read it again."""
    geometry = parse_bytes(data)
    before = geometry.cross_sections()
    done = refused = 0
    for section in before:
        try:
            replace_section(
                geometry, section.river, section.reach, section.river_station, as_new(section)
            )
            done += 1
        except EditError:
            refused += 1
    after = parse_bytes(geometry.to_bytes()).cross_sections()
    pairs = [(a, b) for a, b in zip(before, after, strict=True) if len(a.stations)]
    return done, refused, max((largest_change(a, b) for a, b in pairs), default=0.0)


def check_insert(data: bytes) -> bool | None:
    """Insert a section in the first gap. True if the total lengths did not change."""
    geometry = parse_bytes(data)
    before = geometry.cross_sections()
    if len(before) < 2:
        return None
    first, second = before[:2]
    middle = (float(first.river_station) + float(second.river_station)) / 2
    try:
        insert_section(
            geometry, first.river, first.reach, f"{middle:.8g}"[:8], as_new(first), "SYNTHETIC"
        )
    except EditError:
        return None
    after = parse_bytes(geometry.to_bytes()).cross_sections()

    def totals(sections: list[CrossSection]) -> list[float]:
        rows = [(s.lengths.left, s.lengths.channel, s.lengths.right) for s in sections]
        return [math.fsum(value or 0.0 for value in column) for column in zip(*rows, strict=True)]

    same = np.allclose(totals(before), totals(after), rtol=0, atol=1e-6)
    return bool(same and len(after) == len(before) + 1)


def compare_with_hecras(data: bytes, table: str) -> list[tuple[float, float, bool, bool]]:
    """Compare with HEC-RAS's own results, for sections without obstructions.

    Returns the ratios (ours / HEC-RAS) of area and conveyance, and for each whether
    the difference can be explained by the rounding of the printed results.
    """
    geometry = parse_bytes(data)
    blocks = [b for b in geometry.blocks if b.is_cross_section]
    sections = {
        s.river_station: s
        for block, s in zip(blocks, geometry.cross_sections(), strict=True)
        if all(block.find(key) is None for key in REDUCED_FLOW_KEYS) and not check_section(s)
    }
    rows = []
    for line in table.splitlines():
        row = RESULT_ROW.match(line)
        section = sections.get(row["station"]) if row else None
        if row is None or section is None or float(row["slope"]) < MIN_SLOPE:
            continue
        if abs(section.elevations.min() - float(row["bed"])) > 0.011:
            continue  # the results were computed with another geometry
        level, flow, slope = (float(row[key]) for key in ("level", "flow", "slope"))
        # Levels are printed with 2 decimals, areas and flows with 2, slopes with 6.
        areas, ks = [], []
        for water in (level - 0.005, level, level + 0.005):
            points = (section.stations, section.elevations, water)
            areas.append(section_hydraulics(*points).area)
            ks.append(conveyance(*points, section.manning, section.banks, MANNING_FACTOR_FEET))
        area = float(row["area"])
        area_fits = areas[0] - 0.005 <= area <= areas[2] + 0.005
        k_low = (flow - 0.005) / math.sqrt(slope + 5e-7)
        k_high = (flow + 0.005) / math.sqrt(slope - 5e-7)
        k_fits = min(ks) <= k_high and max(ks) >= k_low
        rows.append((areas[1] / area, ks[1] / (flow / math.sqrt(slope)), area_fits, k_fits))
    return rows


def summarise(ratios: np.ndarray, explained: np.ndarray) -> dict[str, float]:
    """Relative differences in percent."""
    error = np.abs(ratios - 1) * 100
    return {
        "explained_by_rounding_share": round(float(explained.mean()), 4),
        "within_1_percent_share": round(float((error < 1).mean()), 4),
        "median_abs_error_percent": round(float(np.median(error)), 3),
        "p95_abs_error_percent": round(float(np.percentile(error, 95)), 3),
        "max_abs_error_percent": round(float(error.max()), 3),
        "median_signed_error_percent": round(float((np.median(ratios) - 1) * 100), 3),
    }


def main(archive: Path) -> None:
    """Run all checks and save the results."""
    counts: Counter[str] = Counter()
    issues: Counter[str] = Counter()
    failures: list[str] = []
    largest = 0.0
    ratios: list[tuple[float, float, bool, bool]] = []
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        tables = {
            str(PurePosixPath(n).parent.parent): n for n in names if n.endswith("XsOutData.txt")
        }
        for name in (n for n in names if re.search(r"\.g\d\d$", n, re.IGNORECASE)):
            data = zipped.read(name)
            path = PurePosixPath(name)
            counts["files"] += 1
            counts["files_named_backup"] += path.stem.lower() == "backup"
            geometry = parse_bytes(data)
            counts["identical_round_trips"] += geometry.to_bytes() == data
            try:
                sections = geometry.cross_sections()
            except ValueError as error:
                failures.append(f"{name}: {error}")
                continue
            counts["sections"] += len(sections)
            counts["interpolated_sections"] += sum(s.interpolated for s in sections)
            counts["structures"] += sum(
                b.node_fields is not None and not b.is_cross_section for b in geometry.blocks
            )
            for section in sections:
                issues.update(f"{i.severity.value}: {i.code}" for i in check_section(section))
                counts["sections_with_errors"] += any(
                    i.severity is Severity.ERROR for i in check_section(section)
                )
            done, refused, change = check_rewrite(data)
            counts["sections_rewritten"] += done
            counts["sections_refused"] += refused
            largest = max(largest, change)
            inserted = check_insert(data)
            key = {True: "length_kept", False: "length_changed", None: "not_possible"}[inserted]
            counts[f"insert_{key}"] += 1
            table = tables.get(str(path.parent))
            if table and path.stem.lower() != "backup":
                ratios += compare_with_hecras(data, zipped.read(table).decode("latin-1"))
    result = {
        "archive": archive.name,
        "counts": dict(counts),
        "issues": dict(issues),
        "files_that_could_not_be_read": failures,
        "largest_change_after_rewrite_feet": largest,
        "comparison_with_hecras": {"rows": len(ratios)},
    }
    if ratios:
        area, k, area_fits, k_fits = np.array(ratios).T
        result["comparison_with_hecras"] |= {
            "area": summarise(area, area_fits),
            "conveyance": summarise(k, k_fits),
        }
    CONFIG.results_dir.mkdir(exist_ok=True)
    text = json.dumps(result, indent=2)
    (CONFIG.results_dir / "phase1_checks.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
