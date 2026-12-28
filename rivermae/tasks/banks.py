"""Were the bank stations chosen by an engineer or by software?

Before a model learns from labels, somebody has to ask where the labels come from. If
software put the banks where a flood level meets the ground, a model would learn that
flood level, and not where a river really has its banks.
"""

from __future__ import annotations

import numpy as np


def nearest_points(stations: np.ndarray, banks: tuple[float, float]) -> tuple[int, int]:
    """Index of the ground point at each bank."""
    return int(np.abs(stations - banks[0]).argmin()), int(np.abs(stations - banks[1]).argmin())


def one_level_explains(elevations: np.ndarray, left: int, right: int) -> bool:
    """Could both banks be the edge of the same water surface?

    True if all points between the banks lie lower than both banks. Then a water level
    exists that is stopped by exactly these two points.
    """
    inside = elevations[left + 1 : right]
    return bool(len(inside)) and bool(inside.max() <= min(elevations[left], elevations[right]))


def water_edge(elevations: np.ndarray, start: int, level: float) -> tuple[int, int] | None:
    """First dry point on each side of `start` at a water level, or None if there is none."""
    dry = np.flatnonzero(elevations >= level)
    left, right = dry[dry < start], dry[dry > start]
    if elevations[start] >= level or not len(left) or not len(right):
        return None
    return int(left[-1]), int(right[0])


def move_bank(left: int, right: int, points: int, rng: np.random.Generator) -> tuple[int, int]:
    """Control: the same section with one bank moved by 1 to 3 points."""
    step = int(rng.integers(1, 4)) * int(rng.choice([-1, 1]))
    if rng.random() < 0.5:
        return int(np.clip(left + step, 0, right - 2)), right
    return left, int(np.clip(right + step, left + 2, points - 1))
