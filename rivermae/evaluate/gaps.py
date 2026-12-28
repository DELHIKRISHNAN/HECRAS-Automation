"""Hide sections of a river, and define what a method may see and must return."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rivermae.data.clean import River, Section


@dataclass(frozen=True)
class Gap:
    """Everything a method may know. The hidden sections are not in here.

    Only their positions along the river are given, as in real use: an engineer
    knows where a section is missing, but not what it looks like.
    """

    upstream: tuple[Section, ...]  # visible, the nearest one last
    downstream: tuple[Section, ...]  # visible, the nearest one first
    distances: tuple[float, ...]  # of the hidden sections, from upstream to downstream


@dataclass(frozen=True)
class Prediction:
    """A predicted section. Zero is the middle between the two banks.

    Station numbers in the files start at an arbitrary place, so no method can
    know them. Every section is therefore described from its own channel centre.
    """

    offsets: np.ndarray
    elevations: np.ndarray
    banks: tuple[float, float]
    std: np.ndarray | None = None  # uncertainty of each elevation, if known


Predictor = Callable[[Gap], list[Prediction]]


def centred(section: Section) -> Prediction:
    """Describe a known section from its own channel centre."""
    assert section.banks is not None
    middle = sum(section.banks) / 2
    left, right = section.banks
    return Prediction(
        section.stations - middle, section.elevations, (left - middle, right - middle)
    )


def make_gaps(river: River, length: int) -> list[tuple[Gap, list[Section]]]:
    """Hide `length` sections in a row, at every place of the river in turn.

    Hidden groups do not overlap, so each section is scored at most once. The first
    and last section are never hidden, because a gap needs both neighbours.
    """
    sections = river.sections
    gaps = []
    for start in range(1, len(sections) - length, length):
        hidden = sections[start : start + length]
        gap = Gap(
            upstream=tuple(sections[:start]),
            downstream=tuple(sections[start + length :]),
            distances=tuple(section.distance for section in hidden),
        )
        gaps.append((gap, hidden))
    return gaps
