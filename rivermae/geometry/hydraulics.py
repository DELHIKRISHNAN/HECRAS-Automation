"""Flow area, wetted perimeter, hydraulic radius and conveyance of a section.

Water is assumed to fill every part of the section below the given level, also
low areas that are cut off from the channel by high ground.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rivermae.geometry.parser import ManningZone

# The factor in Manning's equation: 1 in metres, 1.486 in feet.
MANNING_FACTOR_METRES = 1.0
MANNING_FACTOR_FEET = 1.486

STEEP_SIDE_RATIO = 5.0  # HEC-RAS Hydraulic Reference Manual, composite Manning's n


@dataclass(frozen=True)
class Hydraulics:
    """Properties of a section at one water level."""

    area: float
    wetted_perimeter: float
    overtopped: bool

    @property
    def hydraulic_radius(self) -> float:
        """Area divided by wetted perimeter, or 0 for a dry section."""
        return self.area / self.wetted_perimeter if self.wetted_perimeter > 0 else 0.0


def section_hydraulics(stations: np.ndarray, elevations: np.ndarray, level: float) -> Hydraulics:
    """Compute area and wetted perimeter below a water level.

    If the water is higher than an end of the section, that end acts as a vertical
    glass wall: it holds the water but adds no friction. 'overtopped' says so.
    """
    area, perimeter = _segments(stations, elevations, level)
    overtopped = bool(level > min(elevations[0], elevations[-1]))
    return Hydraulics(float(area.sum()), float(perimeter.sum()), overtopped)


def conveyance(
    stations: np.ndarray,
    elevations: np.ndarray,
    level: float,
    manning: Sequence[ManningZone],
    banks: tuple[float, float] | None,
    factor: float,
) -> float:
    """Total conveyance K = sum of (factor / n) * A * R^(2/3), split as HEC-RAS does.

    Parts are added up separately, because shallow floodplains and the deep channel
    flow at different speeds. The section is split at the banks and wherever n
    changes. The imaginary borders between parts add no friction.

    If the channel has several n values and a steep side, HEC-RAS uses one combined
    n for the whole channel instead. Without banks we cannot tell where the channel
    is, so then only the n values split the section.
    """
    if not manning:
        raise ValueError("Conveyance needs at least one Manning zone")
    starts = np.array([zone.start_station for zone in manning])
    roughness = np.array([zone.n for zone in manning])
    borders = starts if banks is None else np.concatenate([starts, banks])
    x, z = _add_points(stations, elevations, borders)
    area, perimeter = _segments(x, z, level)
    middle = (x[:-1] + x[1:]) / 2
    zone = np.clip(np.searchsorted(starts, middle, side="right") - 1, 0, None)
    part = np.zeros(len(middle), dtype=int)
    if banks is not None:
        # 0 = left overbank, 1 = channel, 2 = right overbank. A vertical wall that
        # stands exactly on a bank holds the channel water, so it is channel.
        left, right = banks
        part = np.where(middle > right, 2, np.where(middle >= left, 1, 0))
        zone = np.where(middle == right, _last_zone_before(starts, right), zone)
    n = roughness[zone]
    if banks is not None and _has_steep_side(stations, elevations, starts, banks):
        channel = part == 1
        n = np.where(channel, _composite_n(perimeter[channel], n[channel]), n)
        zone = np.where(channel, -1, zone)  # the whole channel is now one zone
    total = 0.0
    # Group by zone, not by n: two separate strips may have the same n, and
    # merging them would change their hydraulic radius.
    for part_id, zone_id in np.unique(np.column_stack([part, zone]), axis=0):
        chosen = (part == part_id) & (zone == zone_id)
        a, p = area[chosen].sum(), perimeter[chosen].sum()
        if p > 0:
            total += factor / n[chosen][0] * a * (a / p) ** (2 / 3)
    return float(total)


def _last_zone_before(starts: np.ndarray, station: float) -> int:
    """Index of the Manning zone just left of a station."""
    return max(int(np.searchsorted(starts, station, side="left")) - 1, 0)


def _has_steep_side(
    stations: np.ndarray, elevations: np.ndarray, starts: np.ndarray, banks: tuple[float, float]
) -> bool:
    """True if a channel part between two n changes is steeper than 5 across to 1 up.

    The manual does not say whether one steep part is enough. We tested the possible
    readings against real HEC-RAS results, and "any part" agreed best.
    """
    left, right = banks
    inside = starts[(starts > left) & (starts < right)]
    if inside.size == 0:
        return False  # one n value only, so there is nothing to combine
    borders = np.unique(np.concatenate([[left], inside, [right]]))
    rise = np.abs(np.diff(np.interp(borders, stations, elevations)))
    return bool((np.diff(borders) < STEEP_SIDE_RATIO * rise).any())


def _composite_n(perimeter: np.ndarray, n: np.ndarray) -> float:
    """One n for the channel, weighted by wetted length (Chow 1959, eq. 6-17)."""
    total = perimeter.sum()
    if total == 0:
        return float(n[0])  # dry channel: the value has no effect
    return float(((perimeter * n**1.5).sum() / total) ** (2 / 3))


def _segments(x: np.ndarray, z: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Wet area and wet length of each straight piece between two points."""
    depth = level - np.asarray(z, dtype=float)
    deep = np.maximum(depth[:-1], depth[1:])
    shallow = np.minimum(depth[:-1], depth[1:])
    dx, dz = np.diff(x), np.diff(z)
    # Part of the piece under water: 1 if both ends are wet, 0 if both are dry,
    # otherwise the share between the deep end and the water line.
    crossing = (deep > 0) & (shallow < 0)
    wet = np.where(shallow >= 0, 1.0, 0.0)
    wet[crossing] = deep[crossing] / (deep - shallow)[crossing]
    wet[deep <= 0] = 0.0
    mean_depth = (np.maximum(deep, 0) + np.maximum(shallow, 0)) / 2
    return wet * dx * mean_depth, wet * np.hypot(dx, dz)


def _add_points(x: np.ndarray, z: np.ndarray, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add points where a Manning zone starts between two surveyed points."""
    inside = extra[(extra > x[0]) & (extra < x[-1]) & ~np.isin(extra, x)]
    inside = np.unique(inside)
    where = np.searchsorted(x, inside)
    return np.insert(x, where, inside), np.insert(z, where, np.interp(inside, x, z))
