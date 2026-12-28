"""Cut a window out of a river, with NumPy only.

The finished tool runs the exported model without PyTorch, so everything that it needs to
prepare the numbers lives here.
"""

from __future__ import annotations

import numpy as np

from rivermae.baselines.pca_gp import PARTS, describe
from rivermae.config import CONFIG
from rivermae.data.clean import Section
from rivermae.evaluate.gaps import Gap

POINTS = PARTS * CONFIG.gp_points_per_part
PATCHES = POINTS // CONFIG.patch_points
TOKENS = PATCHES + 1  # the last token of a section holds its widths


def section_numbers(section: Section) -> tuple[np.ndarray, np.ndarray]:
    """64 elevations and 4 widths, in metres."""
    numbers, bed = describe(section)
    return (numbers[:-PARTS] + bed).astype(np.float32), np.exp(numbers[-PARTS:]).astype(np.float32)


def window_around(start: int, length: int, sections: int, size: int) -> tuple[int, int]:
    """First row and number of rows of a window with the hidden run near its middle."""
    count = min(size, sections)
    first = start - (count - length + 1) // 2
    return min(max(first, 0), sections - count), count


def window_arrays(gap: Gap, size: int) -> tuple[dict[str, np.ndarray], slice]:
    """Build the window around a gap. The slice says where the hidden sections are.

    A gap does not contain the hidden sections, so their slots are filled with NaN.
    If the model ever read one of them, its output would be NaN too.
    """
    length = len(gap.distances)
    start = len(gap.upstream)
    first, count = window_around(start, length, start + length + len(gap.downstream), size)
    levels = np.full((size, POINTS), np.nan, dtype=np.float32)
    widths = np.full((size, PARTS), np.nan, dtype=np.float32)
    place = np.zeros(size, dtype=np.float64)
    hidden = np.zeros((size, TOKENS), dtype=bool)
    sections = [*gap.upstream, *[None] * length, *gap.downstream]
    distances = [None] * start + list(gap.distances) + [None] * len(gap.downstream)
    for slot in range(count):
        section, distance = sections[first + slot], distances[first + slot]
        if section is None:
            hidden[slot], place[slot] = True, distance
        else:
            levels[slot], widths[slot] = section_numbers(section)
            place[slot] = section.distance
    # Empty slots of a short river are never read either, but they are not "hidden".
    levels[count:], widths[count:] = 0.0, 1.0
    place[:count] -= place[0]
    arrays = {
        "levels": levels[None],
        "widths": widths[None],
        "place": place.astype(np.float32)[None],
        "present": (np.arange(size) < count)[None],
        "hidden": hidden[None],
    }
    return arrays, slice(start - first, start - first + length)
