"""Where are errors likely to be large? The shape of the ranges, before calibration.

Conformal prediction finds one factor. Without a shape, every place of every river
would get the same range: too wide in flat country and too narrow in the hills.
The shape may be a rough guess. A bad guess makes ranges wide, not wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
from scipy.optimize import nnls

from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.evaluate.gaps import Predictor, centred, make_gaps
from rivermae.evaluate.metrics import elevation_at
from rivermae.model.dataset import SectionTable, gap_batches
from rivermae.model.mae import Output, RiverMAE
from rivermae.model.tokens import VIEWS, Inputs, point_offsets


@dataclass
class Cases:
    """Hidden sections with their predictions. N rows, one per section."""

    rivers: np.ndarray  # N, river number
    offsets: np.ndarray  # N 64, of the prediction
    levels: np.ndarray  # N 64
    scale: np.ndarray  # N 64, height of the river window in metres, the same in a row
    disagreement: np.ndarray  # N 64, metres between the two nearest visible sections
    true_offsets: np.ndarray  # N 200, evenly spaced over the true section
    true_levels: np.ndarray  # N 200

    def pick(self, rows: np.ndarray) -> Cases:
        """Some of the sections."""
        return Cases(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})

    def errors(self) -> np.ndarray:
        """Absolute error at the 200 places of the truth."""
        return np.abs(at_places(self, self.levels) - self.true_levels)


def at_places(cases: Cases, values: np.ndarray) -> np.ndarray:
    """Read values given at the 64 predicted points at the 200 places of the truth."""
    rows = zip(cases.true_offsets, cases.offsets, values, strict=True)
    return np.stack([np.interp(*row) for row in rows])


def clues(output: Output, inputs: Inputs, hidden: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Scale and disagreement of the hidden sections. Both use visible sections only."""
    scale = inputs.scale[:, None, None].expand(output.levels.shape)
    ground = inputs.ground.flatten(2, 3)
    up, down = ground[..., 0], ground[..., VIEWS // 2]
    return scale[hidden].numpy(), ((up - down).abs() * scale)[hidden].numpy()


@torch.no_grad()
def model_cases(model: RiverMAE, rivers: list[River], length: int) -> Cases:
    """Predict every hidden section with the transformer."""
    parts = []
    for windows, truth, owner in gap_batches(SectionTable(rivers), length, model.config):
        output, inputs = model(windows)
        hidden = windows.hidden.all(-1)
        scale, disagreement = clues(output, inputs, hidden)
        parts.append(
            Cases(
                rivers=owner[hidden.nonzero()[:, 0].numpy()],
                offsets=point_offsets(output.widths)[hidden].numpy(),
                levels=output.levels[hidden].numpy(),
                scale=scale,
                disagreement=disagreement,
                true_offsets=truth.offsets[hidden].numpy(),
                true_levels=truth.levels[hidden].numpy(),
            )
        )
    return Cases(
        **{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Cases)}
    )


def baseline_cases(
    predict: Predictor, rivers: list[River], length: int
) -> tuple[Cases, np.ndarray]:
    """The same sections, predicted by a method that reports its own uncertainty (std)."""
    owner, offsets, levels, stds, places, truths = [], [], [], [], [], []
    for number, river in enumerate(rivers):
        for gap, hidden in make_gaps(river, length):
            for prediction, section in zip(predict(gap), hidden, strict=True):
                assert prediction.std is not None
                truth = centred(section)
                place = np.linspace(truth.offsets[0], truth.offsets[-1], CONFIG.score_points)
                owner.append(number)
                offsets.append(prediction.offsets)
                levels.append(prediction.elevations)
                stds.append(prediction.std)
                places.append(place)
                truths.append(elevation_at(truth, place))
    empty = np.zeros((len(owner), 0))
    cases = Cases(
        np.array(owner), np.stack(offsets), np.stack(levels), empty, empty,
        np.stack(places), np.stack(truths),
    )  # fmt: skip
    return cases, np.stack(stds)


@dataclass(frozen=True)
class Spread:
    """Typical error = a * (scale * profile) + b * disagreement + c, for each point."""

    profile: tuple[float, ...]  # 64 numbers: how hard each place across the section is
    weights: tuple[float, float, float]  # a, b, c

    def __call__(self, cases: Cases) -> np.ndarray:
        """Typical error in metres at the 64 predicted points."""
        a, b, c = self.weights
        size = a * cases.scale * np.array(self.profile) + b * cases.disagreement + c
        return np.maximum(size, CONFIG.min_spread)


CONSTANT = Spread((0.0,) * 64, (0.0, 0.0, 1.0))


def fit_spread(cases: Cases, use_disagreement: bool = True) -> Spread:
    """Learn the typical error from the validation rivers, each with the same weight.

    Never from calibration rivers: their errors must look like those of a new river, and
    errors that the shape was fitted to would look too small.
    """
    rows = zip(cases.offsets, cases.true_offsets, cases.true_levels, strict=True)
    error = np.abs(cases.levels - np.stack([np.interp(*row) for row in rows]))
    weight = (1 / np.bincount(cases.rivers).clip(min=1))[cases.rivers]
    profile = np.average(error / cases.scale, axis=0, weights=weight)
    profile = (profile + profile[::-1]) / 2  # left and right are equally hard
    disagreement = cases.disagreement * use_disagreement
    clue = np.stack([cases.scale * profile, disagreement], -1).reshape(-1, 2)
    root = np.sqrt(np.repeat(weight, error.shape[1]))
    # Least squares with weights >= 0, because a typical error cannot be negative.
    (a, b), _ = nnls(clue * root[:, None], error.ravel() * root)
    return Spread(tuple(float(v) for v in profile), (float(a), float(b), 0.0))
