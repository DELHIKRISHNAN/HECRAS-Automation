"""Use a trained model like any baseline: a gap goes in, predicted sections come out."""

from __future__ import annotations

import numpy as np
import torch

from rivermae.evaluate.gaps import Gap, Prediction, Predictor
from rivermae.model.mae import RiverMAE
from rivermae.model.tokens import Windows, point_offsets
from rivermae.model.window import window_arrays


def window_of(gap: Gap, size: int) -> tuple[Windows, slice]:
    """The window around a gap as tensors, and where the hidden sections are in it."""
    arrays, hidden = window_arrays(gap, size)
    return Windows(**{name: torch.from_numpy(value) for name, value in arrays.items()}), hidden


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
