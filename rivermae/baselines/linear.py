"""Baseline (b): straight lines between the upstream and the downstream section."""

from __future__ import annotations

import numpy as np

from rivermae.evaluate.gaps import Gap, Prediction, centred


def predict_linear(gap: Gap) -> list[Prediction]:
    """Match left overbank, channel and right overbank separately."""
    return _predict(gap, match_lowest_point=False)


def predict_linear_lowest(gap: Gap) -> list[Prediction]:
    """The same, but the lowest points are matched too.

    Without this, a deep narrow channel that lies a little further left in one
    section than in the other is smeared into two shallow ones.
    """
    return _predict(gap, match_lowest_point=True)


def _predict(gap: Gap, match_lowest_point: bool) -> list[Prediction]:
    up, down = gap.upstream[-1], gap.downstream[0]
    a, b = centred(up), centred(down)
    result = []
    for distance in gap.distances:
        weight = (distance - down.distance) / (up.distance - down.distance)
        result.append(blend(a, b, weight, match_lowest_point))
    return result


def blend(a: Prediction, b: Prediction, weight: float, match_lowest_point: bool) -> Prediction:
    """Mix two sections: weight 1 gives a, weight 0 gives b."""
    edges_a, edges_b = edges(a, match_lowest_point), edges(b, match_lowest_point)
    offsets, elevations = [], []
    for part in range(len(edges_a) - 1):
        ta, za = part_points(a, edges_a[part], edges_a[part + 1])
        tb, zb = part_points(b, edges_b[part], edges_b[part + 1])
        # Use the points of both sections, so that no detail of either is lost.
        # Rounding makes places equal that differ only by computer arithmetic.
        t = np.union1d(np.round(ta, 9), np.round(tb, 9))
        start = weight * edges_a[part] + (1 - weight) * edges_b[part]
        end = weight * edges_a[part + 1] + (1 - weight) * edges_b[part + 1]
        offsets.append(start + t * (end - start))
        elevations.append(weight * np.interp(t, ta, za) + (1 - weight) * np.interp(t, tb, zb))
    banks = tuple(weight * x + (1 - weight) * y for x, y in zip(a.banks, b.banks, strict=True))
    return Prediction(np.concatenate(offsets), np.concatenate(elevations), (banks[0], banks[1]))


def edges(section: Prediction, with_lowest_point: bool) -> list[float]:
    """Borders of the parts that are matched with each other."""
    left, right = section.banks
    inner = [lowest_offset(section)] if with_lowest_point else []
    return [float(section.offsets[0]), left, *inner, right, float(section.offsets[-1])]


def lowest_offset(section: Prediction) -> float:
    """Middle of the lowest points inside the channel."""
    inside = (section.offsets >= section.banks[0]) & (section.offsets <= section.banks[1])
    if not inside.any():
        return 0.0
    x, z = section.offsets[inside], section.elevations[inside]
    lowest = x[z <= z.min() + 0.001]
    return float(lowest[0] + lowest[-1]) / 2


def part_points(section: Prediction, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of one part, with places from 0 at its start to 1 at its end."""
    x, z = section.offsets, section.elevations
    if end <= start:  # a part without width, e.g. the lowest point is on the bank
        level = float(np.interp(start, x, z))
        return np.array([0.0, 1.0]), np.array([level, level])
    inside = (x > start) & (x < end)
    places = np.concatenate([[start], x[inside], [end]])
    levels = np.concatenate([[np.interp(start, x, z)], z[inside], [np.interp(end, x, z)]])
    return (places - start) / (end - start), levels
