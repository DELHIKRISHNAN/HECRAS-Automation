"""Divide the rivers into train, validation, calibration and test.

Whole watersheds are kept together. Neighbouring sections of one river look
alike, so a random split of sections would let a model remember instead of learn.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np

from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.data.quality import map_index, touches

HELD_OUT = (
    ("test", CONFIG.test_share),
    ("calibration", CONFIG.calibration_share),
    ("validation", CONFIG.validation_share),
)


def split_watersheds(names: Iterable[str], seed: int) -> dict[str, str]:
    """Give every watershed a split. Only names and the seed matter, never results."""
    ordered = sorted(set(names))
    counts = {split: max(1, round(share * len(ordered))) for split, share in HELD_OUT}
    if sum(counts.values()) >= len(ordered):
        raise ValueError(f"{len(ordered)} watersheds are too few for four splits")
    np.random.default_rng(seed).shuffle(ordered)
    result = {}
    for split, count in counts.items():
        for _ in range(count):
            result[ordered.pop()] = split
    return result | dict.fromkeys(ordered, "train")


def split_rivers(rivers: list[River], seed: int) -> dict[str, str]:
    """Give every river the split of its watershed.

    A river found in several watersheds always goes to train. In any other split,
    it would share ground with rivers that are supposed to be unseen.

    Each source is split on its own, so adding a source later does not move
    rivers that are already assigned.
    """
    by_source: dict[str, set[str]] = defaultdict(set)
    for river in rivers:
        by_source[river.source] |= river.watersheds
    watershed_split = {
        (source, name): split
        for source, names in by_source.items()
        for name, split in split_watersheds(names, seed).items()
    }
    return {
        river.river_id: (
            watershed_split[(river.source, next(iter(river.watersheds)))]
            if len(river.watersheds) == 1
            else "train"
        )
        for river in rivers
    }


# When two splits share ground, the later one in this list gives way.
PRIORITY = ("test", "calibration", "validation", "train")


def remove_shared_ground(
    rivers: list[River], splits: dict[str, str], removed: Counter[str]
) -> None:
    """Remove sections that lie next to a section of a more protected split.

    Where a creek joins a river, sections of both can cover the same ground. The
    training side gives way, so the test rivers stay complete.
    """
    for source in {river.source for river in rivers}:
        group = [river for river in rivers if river.source == source]
        for position, split in enumerate(PRIORITY[1:], start=1):
            protected = [
                section
                for river in group
                if splits[river.river_id] in PRIORITY[:position]
                for section in river.sections
            ]
            distance = CONFIG.overlap_distance / group[0].map_to_metres
            tree = map_index(protected, distance)
            for river in group:
                if splits[river.river_id] != split:
                    continue
                touching = touches(river.sections, tree, distance)
                removed[f"shares ground with a protected split ({split})"] += int(touching.sum())
                river.sections = [
                    s for s, bad in zip(river.sections, touching, strict=True) if not bad
                ]
