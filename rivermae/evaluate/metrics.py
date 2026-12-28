"""Score one predicted section against the true one."""

from __future__ import annotations

import numpy as np

from rivermae.config import CONFIG
from rivermae.data.clean import Section
from rivermae.evaluate.gaps import Prediction, centred
from rivermae.geometry.hydraulics import conveyance, section_hydraulics
from rivermae.geometry.parser import ManningZone


def score(prediction: Prediction, hidden: Section) -> dict[str, float]:
    """All metrics for one section. Lower is better for each of them."""
    truth = centred(hidden)
    places = np.linspace(truth.offsets[0], truth.offsets[-1], CONFIG.score_points)
    # If the prediction is too narrow, its end elevation is used further out. Leaving
    # those places out instead would reward methods that predict narrow sections.
    error = elevation_at(prediction, places) - elevation_at(truth, places)
    channel = np.linspace(*truth.banks, CONFIG.score_points)
    channel_error = elevation_at(prediction, channel) - elevation_at(truth, channel)
    true_width, width = np.ptp(truth.offsets), np.ptp(prediction.offsets)
    result = {
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "mae_m": float(np.mean(np.abs(error))),
        "channel_rmse_m": float(np.sqrt(np.mean(channel_error**2))),
        "bed_error_m": float(abs(prediction.elevations.min() - truth.elevations.min())),
        "width_error": float(abs(width - true_width) / true_width),
    }
    result |= hydraulic_errors(prediction, truth)
    if prediction.std is not None:
        margin = CONFIG.z_90 * np.interp(places, prediction.offsets, prediction.std)
        result["covered_90"] = float(np.mean(np.abs(error) <= margin))
        result["interval_width_90_m"] = float(np.mean(2 * margin))
    return result


def elevation_at(section: Prediction, places: np.ndarray) -> np.ndarray:
    """Elevation at the given offsets from the channel centre."""
    return np.interp(places, section.offsets, section.elevations)


def hydraulic_errors(prediction: Prediction, truth: Prediction) -> dict[str, float]:
    """Relative error of area and conveyance at the same water levels.

    The levels are shares of the depth at which the true section would overflow.
    Both sections get the same Manning's n, so only their shape is compared.
    """
    bed = truth.elevations.min()
    full_depth = min(truth.elevations[0], truth.elevations[-1]) - bed
    result = {}
    for share in CONFIG.depth_shares:
        level = bed + share * full_depth
        name = f"{share:.0%}"
        if full_depth < CONFIG.min_full_depth:
            # Dividing by the area of a puddle gives huge numbers without meaning.
            area_error = conveyance_error = float("nan")
        else:
            (area, k), (true_area, true_k) = water(prediction, level), water(truth, level)
            area_error = abs(area - true_area) / true_area
            conveyance_error = abs(k - true_k) / true_k
        result[f"area_error_{name}"] = float(area_error)
        result[f"conveyance_error_{name}"] = float(conveyance_error)
    return result


def water(section: Prediction, level: float) -> tuple[float, float]:
    """Area and conveyance below a water level, with Manning's n = 1 everywhere."""
    points = (section.offsets, section.elevations, level)
    zones = [ManningZone(float(section.offsets[0]), 1.0)]
    return section_hydraulics(*points).area, conveyance(*points, zones, section.banks, 1.0)
