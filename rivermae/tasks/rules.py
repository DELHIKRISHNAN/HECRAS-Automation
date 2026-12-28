"""Simple rules that find survey mistakes. In Phase 6 they were as good as the model or better."""

from __future__ import annotations

import numpy as np

from rivermae.baselines.linear import predict_linear
from rivermae.config import CONFIG
from rivermae.data.clean import Section
from rivermae.evaluate.gaps import Gap, centred

MAD_TO_STD = 1.4826  # turns a median absolute deviation into a standard deviation


def robust_z(values: np.ndarray) -> np.ndarray:
    """Distance from the median, in units of the usual distance.

    Mean and standard deviation would not do: one huge mistake would raise both, and
    hide itself.
    """
    centre = np.median(values)
    noise = MAD_TO_STD * np.median(np.abs(values - centre))
    return np.abs(values - centre) / max(noise, CONFIG.min_noise)


def spike_scores(section: Section) -> np.ndarray:
    """Baseline without neighbours: distance from the line between the points beside it."""
    x, z = section.stations, section.elevations
    bend = np.zeros(len(z))
    width = x[2:] - x[:-2]
    share = np.where(width > 0, (x[1:-1] - x[:-2]) / np.where(width > 0, width, 1), 0.5)
    bend[1:-1] = z[1:-1] - (z[:-2] + share * (z[2:] - z[:-2]))
    bend[0], bend[-1] = z[0] - z[1], z[-1] - z[-2]
    return robust_z(bend)


def linear_residual(section: Section, up: Section, down: Section) -> np.ndarray:
    """Measured minus linear interpolation between two other sections, at every point."""
    guess = predict_linear(Gap((up,), (down,), (section.distance,)))[0]
    shape = centred(section)
    return shape.elevations - np.interp(shape.offsets, guess.offsets, guess.elevations)


def level_score(residual: np.ndarray) -> float:
    """Is the whole section off? The usual difference, compared with its scatter."""
    centre = np.median(residual)
    noise = MAD_TO_STD * np.median(np.abs(residual - centre))
    return float(abs(centre) / max(noise, CONFIG.min_noise))
