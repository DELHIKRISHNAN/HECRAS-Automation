"""Three ways to hide parts of a window during training."""

from __future__ import annotations

import numpy as np

from rivermae.config import Config
from rivermae.model.window import PATCHES, TOKENS


def random_mask(sections: int, rng: np.random.Generator, config: Config) -> np.ndarray:
    """Hide something in a window. True means hidden. Shape: window, tokens.

    At least two sections always stay complete, because slope and scale come from them.
    """
    way = rng.choice(3, p=config.mask_chances)
    if way == 0:
        return whole_sections(sections, rng, config)
    return stretch(sections, rng, config) if way == 1 else patches(sections, rng, config)


def whole_sections(sections: int, rng: np.random.Generator, config: Config) -> np.ndarray:
    """1 to 3 sections in a row, never the first or last. This is the real task."""
    mask = np.zeros((config.window, TOKENS), dtype=bool)
    longest = min(config.max_hidden_run, sections - config.min_visible_sections)
    length = rng.integers(1, longest + 1)
    start = rng.integers(1, sections - length)
    mask[start : start + length] = True
    return mask


def stretch(sections: int, rng: np.random.Generator, config: Config) -> np.ndarray:
    """2 to 6 neighbouring patches of one section, such as a bank hidden by trees."""
    mask = np.zeros((config.window, TOKENS), dtype=bool)
    length = rng.integers(2, 7)
    start = rng.integers(0, PATCHES - length + 1)
    mask[rng.integers(sections), start : start + length] = True
    return mask


def patches(sections: int, rng: np.random.Generator, config: Config) -> np.ndarray:
    """Half of the tokens, in up to half of the sections."""
    mask = np.zeros((config.window, TOKENS), dtype=bool)
    count = max(1, min(sections // 2, sections - config.min_visible_sections))
    for row in rng.choice(sections, count, replace=False):
        mask[row, rng.choice(TOKENS, TOKENS // 2, replace=False)] = True
    return mask
