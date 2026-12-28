"""Clean cross-sections: convert units, and remove bad, artificial and repeated ones."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from rivermae.config import CONFIG
from rivermae.data.sources import ModelFile
from rivermae.geometry.parser import CrossSection, parse_bytes
from rivermae.geometry.validate import Severity, check_section


@dataclass(frozen=True)
class Section:
    """One clean cross-section. All lengths are in metres."""

    river_station: str
    distance: float  # along the channel, measured up from the last section
    stations: np.ndarray
    elevations: np.ndarray
    banks: tuple[float, float] | None
    manning: np.ndarray  # rows of (start station, n)
    cut_line: np.ndarray | None  # map coordinates in the units of the source
    description: str

    def content_key(self) -> str:
        """Same key for the same shape, whatever the river or file is called."""
        points = np.column_stack([self.stations, self.elevations])
        return hashlib.sha256(np.round(points, 3).tobytes()).hexdigest()

    def place_key(self) -> str | None:
        """Same key for the same line on the map, even if the elevations differ."""
        if self.cut_line is None or len(self.cut_line) < 2:
            return None
        return hashlib.sha256(np.round(self.cut_line, 1).tobytes()).hexdigest()


@dataclass
class River:
    """The sections of one reach of one model, from upstream to downstream."""

    river_id: str
    name: str
    source: str
    watersheds: set[str]
    map_to_metres: float  # factor for the map coordinates of the cut lines
    sections: list[Section] = field(default_factory=list)


def river_from_reach(
    model: ModelFile, reach: list[CrossSection], removed: Counter[str]
) -> River | None:
    """Convert one reach to metres and drop sections that are not real measurements."""
    distances = distances_from_downstream(reach)
    if distances is None:
        removed["reach length missing"] += len(reach)
        return None
    kept = []
    for section, distance in zip(reach, distances, strict=True):
        reason = reason_to_remove(section)
        if reason:
            removed[reason] += 1
        else:
            kept.append(to_metres(section, distance, model.to_metres))
    first = reach[0]
    river_id = f"{model.source}/{model.folder}/{first.river}/{first.reach}"
    return River(river_id, first.river, model.source, {model.watershed}, model.to_metres, kept)


def rivers_from_model(model: ModelFile, removed: Counter[str]) -> list[River]:
    """Read all reaches of a model."""
    reaches: dict[tuple[str, str], list[CrossSection]] = defaultdict(list)
    for section in parse_bytes(model.data).cross_sections():
        reaches[(section.river, section.reach)].append(section)
    rivers = [river_from_reach(model, reach, removed) for reach in reaches.values()]
    return [river for river in rivers if river is not None]


def distances_from_downstream(reach: list[CrossSection]) -> list[float] | None:
    """Channel distance of every section above the last one, in file units.

    This runs before any section is removed, so that a gap keeps its true length.
    """
    lengths = [section.lengths.channel for section in reach[:-1]]
    if any(length is None or length <= 0 for length in lengths):
        return None
    steps = np.array([*lengths, 0.0], dtype=float)
    return list(np.cumsum(steps[::-1])[::-1])


def reason_to_remove(section: CrossSection) -> str | None:
    """Why this section must not be used, or None if it is fine."""
    # Interpolated sections are HEC-RAS output, not measurements. Keeping them
    # would make linear interpolation look perfect.
    if section.interpolated:
        return "interpolated (marked *)"
    if re.search(r"interpolat", section.description, re.IGNORECASE):
        return "interpolated (in description)"
    issues = check_section(section)
    if any(issue.severity is Severity.ERROR for issue in issues):
        return "invalid values"
    if any(issue.code == "bank unknown" for issue in issues):
        return "bank unknown"  # overbanks and channel cannot be matched without banks
    return None


def to_metres(section: CrossSection, distance: float, factor: float) -> Section:
    """Convert one section. Manning's n stays the same: only the formula changes."""
    assert section.banks is not None  # reason_to_remove has checked this
    return Section(
        river_station=section.river_station,
        distance=distance * factor,
        stations=section.stations * factor,
        elevations=section.elevations * factor,
        banks=(section.banks[0] * factor, section.banks[1] * factor),
        manning=np.array([[zone.start_station * factor, zone.n] for zone in section.manning]),
        cut_line=section.cut_line,
        description=section.description,
    )


def remove_repeats(rivers: list[River], removed: Counter[str]) -> list[River]:
    """Keep one copy of every section, and remember all watersheds it was found in.

    A big river is often stored again in every watershed that it flows through.
    If a river shares a section with an earlier river, the two are the same river
    for our purpose, so the kept one takes over the watersheds of the other.
    """
    by_content: dict[str, River] = {}
    by_place: dict[str, River] = {}
    result = []
    # Longest first, so that the most complete copy of a river is the one we keep.
    for river in sorted(rivers, key=lambda r: (-len(r.sections), r.river_id)):
        fresh = []
        for section in river.sections:
            content, place = section.content_key(), section.place_key()
            if content in by_content:
                by_content[content].watersheds |= river.watersheds
                removed["exact duplicate"] += 1
            elif place is not None and place in by_place:
                by_place[place].watersheds |= river.watersheds
                removed["same place, other version"] += 1
            else:
                by_content[content] = river
                if place is not None:
                    by_place[place] = river
                fresh.append(section)
        river.sections = fresh
        if fresh:
            result.append(river)
    return result


def remove_short_rivers(rivers: list[River], removed: Counter[str]) -> list[River]:
    """Drop rivers with too few sections to hide one and still have both neighbours."""
    long_enough = []
    for river in rivers:
        if len(river.sections) >= CONFIG.min_sections_per_river:
            long_enough.append(river)
        else:
            removed["river too short"] += len(river.sections)
    return long_enough
