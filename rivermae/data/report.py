"""Describe the clean dataset in numbers, text and one figure."""

from __future__ import annotations

from collections import Counter

import matplotlib
import numpy as np

matplotlib.use("Agg")  # draw to files only, also on a server without a screen
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from rivermae.config import CONFIG  # noqa: E402
from rivermae.data.clean import River, Section  # noqa: E402
from rivermae.data.quality import flat_bed, linear_residuals  # noqa: E402
from rivermae.data.sources import FEET_TO_METRES, SOURCES  # noqa: E402

SPLITS = ("train", "validation", "calibration", "test")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
CHANNEL, OVERBANK = "#257de0", "#f47230"


def spread(values: list[float] | np.ndarray) -> dict[str, float]:
    """Smallest, middle and largest values."""
    low, p5, middle, p95, high = np.quantile(values, [0, 0.05, 0.5, 0.95, 1])
    names = ("min", "p5", "median", "p95", "max")
    return {n: round(float(v), 2) for n, v in zip(names, (low, p5, middle, p95, high), strict=True)}


def describe(rivers: list[River], splits: dict[str, str], removed: Counter[str]) -> dict:
    """All numbers of the data report."""
    sections = [section for river in rivers for section in river.sections]
    gaps = np.concatenate([-np.diff([s.distance for s in river.sections]) for river in rivers])
    residuals = np.concatenate([linear_residuals(river) for river in rivers])
    centres = np.array([sum(s.banks) / 2 for s in sections if s.banks])
    share_near_5000 = np.mean(np.abs(centres / FEET_TO_METRES - 5000) < 50)
    beds = [bed for s in sections if (bed := flat_bed(s)) is not None]
    at_5000 = [bed for bed in beds if abs(bed[0] / FEET_TO_METRES - 5000) < 1]
    widths = Counter(round(width / FEET_TO_METRES) for _, width in beds)
    by_split = {}
    for split in SPLITS:
        members = [river for river in rivers if splits[river.river_id] == split]
        by_split[split] = {
            "rivers": len(members),
            "sections": sum(len(river.sections) for river in members),
            "watersheds": sorted(
                {w for r in members if len(r.watersheds) == 1 for w in r.watersheds}
            ),
        }
    return {
        "sources": {source.name: source.section_origin for source in SOURCES},
        "rivers": len(rivers),
        "sections": len(sections),
        "removed": dict(removed.most_common()),
        "splits": by_split,
        "rivers_in_several_watersheds": sorted(r.name for r in rivers if len(r.watersheds) > 1),
        "sections_per_river": spread([len(river.sections) for river in rivers]),
        "points_per_section": spread([len(s.stations) for s in sections]),
        "distance_between_sections_m": spread(gaps),
        "section_width_m": spread([np.ptp(s.stations) for s in sections]),
        "channel_width_m": spread([s.banks[1] - s.banks[0] for s in sections if s.banks]),
        "section_height_m": spread([np.ptp(s.elevations) for s in sections]),
        "rmse_to_line_between_neighbours_m": spread(residuals),
        "suspiciously_linear_sections": int((residuals < CONFIG.copied_section_rmse).sum()),
        "share_with_flat_bed": round(len(beds) / len(sections), 4),
        "share_with_flat_bed_centred_on_station_5000_ft": round(len(at_5000) / len(sections), 4),
        "most_common_flat_bed_widths_ft": dict(widths.most_common(4)),
        "share_with_channel_centre_near_station_5000_ft": round(float(share_near_5000), 3),
    }


def to_markdown(report: dict) -> str:
    """The data report as text. Every number comes from describe()."""
    lines = [
        "# Data report",
        "",
        "Made by `scripts/build_dataset.py`. Do not edit by hand. All lengths are in metres.",
        "",
        f"**{report['rivers']} rivers with {report['sections']} cross-sections.**",
        "",
        "## Where the sections come from",
        "",
        "| Source | Sections made from |",
        "|---|---|",
        *(f"| {name} | {origin} |" for name, origin in report["sources"].items()),
        "",
        "**Terrain-based sections may miss the riverbed under water.** Laser scanning from the",
        "air usually measures the water surface, not the bed. A model trained on this data",
        "learns the shape of the visible ground, and must not be described as predicting",
        "surveyed riverbeds.",
        "",
        "**The bottom of the channel looks drawn by software, not measured.**",
        f"{report['share_with_flat_bed']:.1%} of sections have a perfectly flat lowest bed, and in",
        f"{report['share_with_flat_bed_centred_on_station_5000_ft']:.1%} it is centred on station",
        "5000 ft. The most common bed widths are",
        ", ".join(
            f"{width} ft ({count} sections)"
            for width, count in report["most_common_flat_bed_widths_ft"].items()
        )
        + ".",
        "The error of the lowest bed level on this data therefore shows how well a method",
        "copies that drawing, not how well it knows a real riverbed.",
        "",
        "## Splits",
        "",
        "Whole watersheds are kept together. A river found in several watersheds is in train.",
        "",
        "| Split | Rivers | Sections | Watersheds |",
        "|---|---|---|---|",
        *(
            f"| {name} | {s['rivers']} | {s['sections']} | {', '.join(s['watersheds'])} |"
            for name, s in report["splits"].items()
        ),
        "",
        f"Rivers found in several watersheds: {', '.join(report['rivers_in_several_watersheds'])}.",
        "",
        "## Removed sections",
        "",
        "| Reason | Sections |",
        "|---|---|",
        *(f"| {reason} | {count} |" for reason, count in report["removed"].items()),
        "",
        "## Sizes",
        "",
        "| | Smallest | 5% | Middle | 95% | Largest |",
        "|---|---|---|---|---|---|",
    ]
    names = {
        "sections_per_river": "Sections per river",
        "points_per_section": "Points per section",
        "distance_between_sections_m": "Distance between sections",
        "section_width_m": "Section width",
        "channel_width_m": "Width between the banks",
        "section_height_m": "Section height (highest minus lowest)",
        "rmse_to_line_between_neighbours_m": "Difference from a line between neighbours (RMSE)",
    }
    for key, name in names.items():
        s = report[key]
        lines.append(
            f"| {name} | {s['min']} | {s['p5']} | {s['median']} | {s['p95']} | {s['max']} |"
        )
    near = report["share_with_channel_centre_near_station_5000_ft"]
    lines += [
        "",
        "## Warnings",
        "",
        f"- Unmarked interpolated sections found: {report['suspiciously_linear_sections']}.",
        f"- In {near:.0%} of sections the channel centre is within 50 ft of station 5000. The",
        "  station numbers therefore reveal where the channel is. No method may see the",
        "  station numbers of a hidden section.",
        "- Very long gaps are in rivers that lost sections to another split, such as the",
        "  Colorado River.",
        "- All watersheds of one source are neighbours, so the test shows how well a method",
        "  works on unseen rivers of the same region, not everywhere.",
        "",
    ]
    return "\n".join(lines)


def example_sections(
    rivers: list[River], splits: dict[str, str], seed: int, count: int = 6
) -> list[tuple[River, Section]]:
    """Random sections of random training rivers, so nobody looks at the test set."""
    rng = np.random.default_rng(seed)
    train = [river for river in rivers if splits[river.river_id] == "train"]
    chosen = [train[i] for i in rng.choice(len(train), count, replace=False)]
    return [(river, river.sections[rng.integers(len(river.sections))]) for river in chosen]


def plot_sections(examples: list[tuple[River, Section]]) -> Figure:
    """Draw sections as small charts, with the part between the banks highlighted."""
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.4), layout="constrained")
    for axis, (river, section) in zip(axes.flat, examples, strict=True):
        assert section.banks is not None
        x, z = section.stations - section.stations[0], section.elevations
        left, right = (bank - section.stations[0] for bank in section.banks)
        axis.plot(x, z, color=OVERBANK, linewidth=2, label="Overbank")
        inside = (x >= left) & (x <= right)
        axis.plot(x[inside], z[inside], color=CHANNEL, linewidth=2, label="Between the banks")
        axis.set_title(
            f"{river.name.title()}, station {section.river_station}",
            loc="left",
            fontsize=10,
            color=INK,
        )
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        axis.spines[:].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Distance from left end (m)", fontsize=9, color=MUTED)
    for axis in axes[:, 0]:
        axis.set_ylabel("Elevation (m)", fontsize=9, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=2, frameon=False, fontsize=9)
    figure.suptitle(
        "Six random training cross-sections (each chart has its own scale)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    return figure
