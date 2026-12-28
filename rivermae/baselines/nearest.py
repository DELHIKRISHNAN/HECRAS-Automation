"""Baseline (a): copy the nearest visible section."""

from __future__ import annotations

from rivermae.evaluate.gaps import Gap, Prediction, centred


def predict_nearest(gap: Gap) -> list[Prediction]:
    """Copy the neighbour with the shorter channel distance, without any change."""
    up, down = gap.upstream[-1], gap.downstream[0]
    return [
        centred(up if up.distance - distance <= distance - down.distance else down)
        for distance in gap.distances
    ]
