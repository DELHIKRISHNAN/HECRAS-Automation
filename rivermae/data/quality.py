"""Look for problems that would make results better than they should be."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from rivermae.data.clean import River, Section

SAMPLES_PER_PART = 21


def profile(section: Section) -> np.ndarray:
    """Elevations at fixed relative places in left overbank, channel and right overbank."""
    assert section.banks is not None
    left, right = section.banks
    edges = [section.stations[0], left, right, section.stations[-1]]
    places = np.concatenate(
        [np.linspace(a, b, SAMPLES_PER_PART) for a, b in zip(edges, edges[1:], strict=False)]
    )
    return np.interp(places, section.stations, section.elevations)


def linear_residuals(river: River) -> np.ndarray:
    """How far each inner section is from a straight line between its neighbours.

    A value near zero means that somebody probably made the section by
    interpolation, without marking it. For data checks only: it looks at the
    section itself, so it is not a prediction.
    """
    residuals = []
    for up, middle, down in zip(
        river.sections, river.sections[1:], river.sections[2:], strict=False
    ):
        weight = (middle.distance - down.distance) / (up.distance - down.distance)
        line = weight * profile(up) + (1 - weight) * profile(down)
        residuals.append(float(np.sqrt(np.mean((profile(middle) - line) ** 2))))
    return np.array(residuals)


def flat_bed(section: Section) -> tuple[float, float] | None:
    """Centre and width of a perfectly flat lowest bed, or None if there is none.

    Real beds are rarely flat to the millimetre. If many sections have flat beds of
    the same few widths, software probably drew the channel into the terrain.
    """
    lowest = np.flatnonzero(section.elevations <= section.elevations.min() + 0.001)
    if len(lowest) < 2 or (np.diff(lowest) != 1).any():
        return None
    start, end = section.stations[lowest[0]], section.stations[lowest[-1]]
    return float(start + end) / 2, float(end - start)


def points_along(cut_line: np.ndarray, spacing: float) -> np.ndarray:
    """Points along a map line, at most `spacing` apart."""
    steps = np.hypot(*np.diff(cut_line, axis=0).T)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    places = np.linspace(0, along[-1], max(2, int(np.ceil(along[-1] / spacing)) + 1))
    return np.column_stack([np.interp(places, along, cut_line[:, i]) for i in (0, 1)])


def map_index(sections: list[Section], distance: float) -> cKDTree | None:
    """Make the ground covered by these sections quick to search."""
    lines = [s.cut_line for s in sections if s.cut_line is not None and len(s.cut_line) > 1]
    if not lines:
        return None
    return cKDTree(np.concatenate([points_along(line, distance / 2) for line in lines]))


def touches(sections: list[Section], tree: cKDTree | None, distance: float) -> np.ndarray:
    """For each section: does it come within `distance` of the indexed ground?

    Distance is in map units. Sections without a map line count as not touching.
    """
    if tree is None:
        return np.zeros(len(sections), dtype=bool)
    result = []
    for section in sections:
        if section.cut_line is None or len(section.cut_line) < 2:
            result.append(False)
            continue
        nearest, _ = tree.query(points_along(section.cut_line, distance / 2))
        result.append(bool(nearest.min() <= distance))
    return np.array(result)
