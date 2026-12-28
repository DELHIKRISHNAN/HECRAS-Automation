"""Use a trained model like any baseline: a gap goes in, predicted sections come out."""

from __future__ import annotations

import numpy as np
import torch

from rivermae.evaluate.gaps import Gap, Prediction, Predictor
from rivermae.model.dataset import window_around
from rivermae.model.mae import RiverMAE
from rivermae.model.tokens import POINTS, TOKENS, Windows, point_offsets, section_numbers


def window_of(gap: Gap, size: int) -> tuple[Windows, slice]:
    """Build the window around a gap. The slice says where the hidden sections are.

    A gap does not contain the hidden sections, so their slots are filled with NaN.
    If the model ever read one of them, its output would be NaN too.
    """
    length = len(gap.distances)
    start = len(gap.upstream)
    first, count = window_around(start, length, start + length + len(gap.downstream), size)
    levels = np.full((size, POINTS), np.nan, dtype=np.float32)
    widths = np.full((size, 4), np.nan, dtype=np.float32)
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
    windows = Windows(
        levels=torch.from_numpy(levels)[None],
        widths=torch.from_numpy(widths)[None],
        place=torch.from_numpy(place.astype(np.float32))[None],
        present=torch.arange(size)[None] < count,
        hidden=torch.from_numpy(hidden)[None],
    )
    return windows, slice(start - first, start - first + length)


def make_predictor(model: RiverMAE) -> Predictor:
    """Wrap a model so that `evaluate` can score it exactly like a baseline."""
    model.eval()

    @torch.no_grad()
    def predict(gap: Gap) -> list[Prediction]:
        windows, hidden = window_of(gap, model.config.window)
        output, _ = model(windows)
        widths = output.widths[0, hidden].double()
        offsets = point_offsets(widths).numpy()
        levels = output.levels[0, hidden].double().numpy()
        borders = widths.numpy()
        result = []
        for x, z, width in zip(offsets, levels, borders, strict=True):
            half = float(width[1] + width[2]) / 2  # zero is the middle of the channel
            result.append(Prediction(np.maximum.accumulate(x), z, (-half, half)))
        return result

    return predict
