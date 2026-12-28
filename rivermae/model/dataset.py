"""All sections of a group of rivers as tensors, and windows cut out of them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from rivermae.config import CONFIG, Config
from rivermae.data.clean import River
from rivermae.evaluate.gaps import centred
from rivermae.evaluate.metrics import elevation_at
from rivermae.model.masking import random_mask
from rivermae.model.tokens import TOKENS, Windows, section_numbers


@dataclass
class Truth:
    """The original sections at 200 evenly spaced places, as used by the RMSE metric."""

    offsets: Tensor  # B S 200, metres from the channel centre
    levels: Tensor  # B S 200


class SectionTable:
    """Every section of the given rivers, joined end to end."""

    def __init__(self, rivers: list[River]) -> None:
        """Computed once, because reading each section again would slow down training."""
        sections = [section for river in rivers for section in river.sections]
        numbers = [section_numbers(section) for section in sections]
        self.levels = np.stack([levels for levels, _ in numbers])
        self.widths = np.stack([widths for _, widths in numbers])
        self.place = np.array([section.distance for section in sections])
        shapes = [centred(section) for section in sections]
        self.ends = np.array([(s.offsets[0], s.offsets[-1]) for s in shapes], dtype=np.float32)
        self.truth = np.stack(
            [
                elevation_at(s, np.linspace(s.offsets[0], s.offsets[-1], CONFIG.score_points))
                for s in shapes
            ]
        ).astype(np.float32)
        self.counts = np.array([len(river.sections) for river in rivers])
        self.first = np.concatenate([[0], np.cumsum(self.counts)[:-1]])

    def cut(self, first: np.ndarray, count: np.ndarray, mask: np.ndarray) -> tuple[Windows, Truth]:
        """Windows that start at the given rows. Slots after `count` stay empty."""
        slot = np.arange(CONFIG.window)
        present = slot < count[:, None]
        rows = first[:, None] + np.minimum(slot, count[:, None] - 1)
        # Distances are measured from the window's own start, so that single precision
        # is enough even for a river of 400 km.
        place = (self.place[rows] - self.place[first][:, None]).astype(np.float32)
        windows = Windows(
            levels=torch.from_numpy(self.levels[rows]),
            widths=torch.from_numpy(self.widths[rows]),
            place=torch.from_numpy(place),
            present=torch.from_numpy(present),
            hidden=torch.from_numpy(mask & present[..., None]),
        )
        share = np.linspace(0, 1, CONFIG.score_points, dtype=np.float32)
        left, right = self.ends[rows][..., :1], self.ends[rows][..., 1:]
        offsets = torch.from_numpy(left + share * (right - left))
        return windows, Truth(offsets, torch.from_numpy(self.truth[rows]))


def training_batches(
    table: SectionTable, rng: np.random.Generator, config: Config
) -> Iterator[tuple[Windows, Truth]]:
    """One epoch: every possible window once, in random order, with new random masks."""
    starts, counts = [], []
    for first, sections in zip(table.first, table.counts, strict=True):
        windows = max(1, sections - config.window + 1)
        starts.append(first + np.arange(windows))
        counts.append(np.full(windows, min(sections, config.window)))
    first, count = np.concatenate(starts), np.concatenate(counts)
    order = rng.permutation(len(first))
    for start in range(0, len(order), config.batch_size):
        chosen = order[start : start + config.batch_size]
        masks = np.stack([random_mask(int(n), rng, config) for n in count[chosen]])
        windows, truth = table.cut(first[chosen], count[chosen], masks)
        yield mirror(windows, truth, torch.from_numpy(rng.random(len(chosen)) < 0.5))


def mirror(windows: Windows, truth: Truth, chosen: Tensor) -> tuple[Windows, Truth]:
    """Swap left and right in the chosen windows. A mirrored river is a possible river."""
    flip = chosen[:, None, None]
    hidden = torch.cat([windows.hidden[..., :-1].flip(-1), windows.hidden[..., -1:]], -1)
    mirrored = Windows(
        levels=torch.where(flip, windows.levels.flip(-1), windows.levels),
        widths=torch.where(flip, windows.widths.flip(-1), windows.widths),
        place=windows.place,
        present=windows.present,
        hidden=torch.where(flip, hidden, windows.hidden),
    )
    return mirrored, Truth(
        torch.where(flip, -truth.offsets.flip(-1), truth.offsets),
        torch.where(flip, truth.levels.flip(-1), truth.levels),
    )


def window_around(start: int, length: int, sections: int, size: int) -> tuple[int, int]:
    """First row and number of rows of a window with the hidden run near its middle."""
    count = min(size, sections)
    first = start - (count - length + 1) // 2
    return min(max(first, 0), sections - count), count


def gap_batches(table: SectionTable, length: int, config: Config) -> Iterator[tuple]:
    """The same hidden runs as `make_gaps`: windows, truth, and the river of each."""
    first, count, masks, owner = [], [], [], []
    for river, (offset, sections) in enumerate(zip(table.first, table.counts, strict=True)):
        for start in range(1, sections - length, length):
            begin, size = window_around(start, length, int(sections), config.window)
            mask = np.zeros((config.window, TOKENS), dtype=bool)
            mask[start - begin : start - begin + length] = True
            first.append(offset + begin)
            count.append(size)
            masks.append(mask)
            owner.append(river)
    for i in range(0, len(first), 256):
        part = slice(i, i + 256)
        windows, truth = table.cut(
            np.array(first[part]), np.array(count[part]), np.stack(masks[part])
        )
        yield windows, truth, np.array(owner[part])
