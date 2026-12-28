"""Baseline (c): PCA for the shape, Gaussian processes along the river.

1. Describe every section by the same list of numbers (heights and widths).
2. PCA finds the few combinations of numbers that vary most between sections.
3. For each combination, a Gaussian process predicts its value at the hidden place
   from the visible sections. Far from any section, it returns to the average and
   its uncertainty grows.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, WhiteKernel

from rivermae.baselines.linear import edges
from rivermae.config import CONFIG
from rivermae.data.clean import River, Section
from rivermae.evaluate.gaps import Gap, Prediction, centred

PARTS = 4  # left overbank, channel left and right of the lowest point, right overbank
PLACES = np.linspace(0, 1, CONFIG.gp_points_per_part)
MIN_PART_WIDTH = 0.1  # metres; the logarithm of zero does not exist


def describe(section: Section) -> tuple[np.ndarray, float]:
    """Heights above the bed at fixed relative places, log widths, and the bed level."""
    shape = centred(section)
    borders = np.array(edges(shape, with_lowest_point=True))
    x = np.concatenate([a + PLACES * (b - a) for a, b in zip(borders, borders[1:], strict=False)])
    heights = np.interp(x, shape.offsets, shape.elevations)
    bed = float(shape.elevations.min())
    widths = np.log(np.maximum(np.diff(borders), MIN_PART_WIDTH))
    return np.concatenate([heights - bed, widths]), bed


def rebuild(numbers: np.ndarray, bed: float, std: np.ndarray) -> Prediction:
    """Turn a list of numbers back into a section."""
    heights, widths = numbers[:-PARTS], np.exp(numbers[-PARTS:])
    borders = np.concatenate([[0.0], np.cumsum(widths)])
    borders -= (borders[1] + borders[3]) / 2  # zero is the middle between the banks
    x = np.concatenate([a + PLACES * (b - a) for a, b in zip(borders, borders[1:], strict=False)])
    return Prediction(x, heights + bed, (float(borders[1]), float(borders[3])), std)


@dataclass(frozen=True)
class PcaGp:
    """The fitted baseline."""

    mean: np.ndarray
    scale: np.ndarray
    pca: PCA
    score_scale: np.ndarray
    bed_scale: float
    kernels: list[Kernel]  # one per PCA score, and the last one for the bed level
    left_out_variance: np.ndarray  # what the dropped PCA components would explain

    def predict(self, gap: Gap) -> list[Prediction]:
        """Predict the hidden sections and the uncertainty of every elevation."""
        window = [
            *gap.upstream[-CONFIG.gp_neighbours :],
            *gap.downstream[: CONFIG.gp_neighbours],
        ]
        place = np.array([section.distance for section in window])
        wanted = np.array(gap.distances)
        rows, beds = zip(*(describe(section) for section in window), strict=True)
        scores = self.pca.transform((np.array(rows) - self.mean) / self.scale) / self.score_scale
        line = np.polyfit(place, beds, 1)
        left_over = (np.array(beds) - np.polyval(line, place)) / self.bed_scale

        targets = np.column_stack([scores, left_over])
        means, stds = np.empty((2, len(wanted), targets.shape[1]))
        for i, kernel in enumerate(self.kernels):
            # optimizer=None: the kernel was learned on training rivers and stays fixed.
            process = GaussianProcessRegressor(kernel, optimizer=None)
            process.fit(place[:, None], targets[:, i])
            means[:, i], stds[:, i] = process.predict(wanted[:, None], return_std=True)

        numbers = self.pca.inverse_transform(means[:, :-1] * self.score_scale)
        numbers = numbers * self.scale + self.mean
        bed = np.polyval(line, wanted) + means[:, -1] * self.bed_scale
        # The scores are treated as independent, so their variances add up.
        spread = (stds[:, :-1] * self.score_scale) ** 2 @ self.pca.components_**2
        variance = (spread + self.left_out_variance) * self.scale**2
        variance = variance[:, :-PARTS] + (stds[:, -1:] * self.bed_scale) ** 2
        return [
            rebuild(n, float(b), np.sqrt(v)) for n, b, v in zip(numbers, bed, variance, strict=True)
        ]


def fit_pca_gp(rivers: list[River], seed: int) -> PcaGp:
    """Learn the PCA from all training sections, and the kernels from a sample of rivers."""
    numbers = np.array([describe(s)[0] for river in rivers for s in river.sections])
    mean, scale = numbers.mean(axis=0), numbers.std(axis=0) + 1e-9
    standard = (numbers - mean) / scale
    pca = PCA(CONFIG.gp_components, random_state=seed).fit(standard)
    scores = pca.transform(standard)
    left_out = np.mean((standard - pca.inverse_transform(scores)) ** 2, axis=0)
    score_scale = scores.std(axis=0)

    place, sample_scores, sample_beds = _sample_windows(rivers, seed)
    sample = pca.transform((sample_scores - mean) / scale) / score_scale
    bed_scale = float(sample_beds.std())
    targets = np.column_stack([sample, sample_beds / bed_scale])
    kernels = [_learn_kernel(place, target, seed) for target in targets.T]
    return PcaGp(mean, scale, pca, score_scale, bed_scale, kernels, left_out)


def _sample_windows(rivers: list[River], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One stretch from each of some random rivers: places, numbers, and beds off a line."""
    rng = np.random.default_rng(seed)
    places, numbers, beds = [], [], []
    chosen = rng.choice(len(rivers), min(CONFIG.gp_training_rivers, len(rivers)), replace=False)
    for index, river_index in enumerate(chosen):
        sections = rivers[river_index].sections
        size = 2 * CONFIG.gp_neighbours + 1
        start = rng.integers(max(1, len(sections) - size + 1))
        window = sections[start : start + size]
        place = np.array([section.distance for section in window])
        rows, levels = zip(*(describe(section) for section in window), strict=True)
        # Rivers are put 10,000 km apart, so one process can learn from all of them
        # without believing that they influence each other.
        places.append(place + index * 1e7)
        numbers.append(rows)
        beds.append(np.array(levels) - np.polyval(np.polyfit(place, levels, 1), place))
    return np.concatenate(places), np.concatenate(numbers), np.concatenate(beds)


def _learn_kernel(place: np.ndarray, target: np.ndarray, seed: int) -> Kernel:
    """Learn how quickly a value changes along a river, and how noisy it is."""
    kernel = (
        ConstantKernel(0.5, (1e-3, 1e2)) * Matern(300.0, (30.0, 3e3), nu=1.5)
        + ConstantKernel(0.5, (1e-3, 1e2)) * Matern(1e4, (3e3, 1e6), nu=1.5)
        + WhiteKernel(0.1, (1e-4, 1e1))
    )
    process = GaussianProcessRegressor(kernel, random_state=seed)
    with warnings.catch_warnings():
        # A value may end at the edge of its range. That is acceptable here.
        warnings.simplefilter("ignore", ConvergenceWarning)
        process.fit(place[:, None], target)
    return process.kernel_
