"""Split conformal prediction for sections that come in rivers.

The idea: look at rivers that the model has never seen, and measure how wrong it was.
If 90% of those errors were below some limit, use that limit for the next river.

The usual recipe treats all errors as independent. Ours are not: 200 places of one
section are wrong together, and so are the sections of one river. 600 rivers are
therefore 600 pieces of evidence, not a million. So each river gets the same total
weight, however long it is (Lee, Barber and Willett, "Distribution-free inference with
hierarchical data", 2023).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rivermae.config import CONFIG


def conformal_factor(scores: np.ndarray, rivers: np.ndarray, coverage: float) -> float:
    """The limit that new scores stay below with the given probability.

    `scores` holds one row per section, with one or more scores in it. `rivers` holds
    the river number of each row.

    With K rivers, each river has weight 1 / (K + 1). The missing 1 / (K + 1) belongs to
    the new river. We know nothing about it, so its errors count as infinitely large.
    """
    scores = scores.reshape(len(rivers), -1)
    _, owner, sections = np.unique(rivers, return_inverse=True, return_counts=True)
    count = len(sections)
    row_weight = 1 / (count + 1) / sections[owner] / scores.shape[1]
    weight = np.repeat(row_weight, scores.shape[1])
    order = np.argsort(scores, axis=None)
    reached = np.cumsum(weight[order])
    # The small number forgives rounding errors of the sum.
    position = int(np.searchsorted(reached, coverage - 1e-9))
    return float(scores.ravel()[order[position]]) if position < len(order) else float("inf")


def typical_error(
    profile: Sequence[float],
    weights: Sequence[float],
    scale: np.ndarray,
    disagreement: np.ndarray,
) -> np.ndarray:
    """Error to expect at each of the 64 points, in metres: the shape of the ranges."""
    a, b, c = weights
    return np.maximum(a * scale * np.array(profile) + b * disagreement + c, CONFIG.min_spread)
