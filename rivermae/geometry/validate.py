"""Checks on cross-sections. They report problems and never repair them silently."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from rivermae.config import CONFIG
from rivermae.geometry.parser import CrossSection, ManningZone


class Severity(Enum):
    """ERROR: must not be written. REVIEW: a person has to look at it."""

    ERROR = "error"
    REVIEW = "review"


@dataclass(frozen=True)
class Issue:
    """One problem that was found."""

    code: str
    message: str
    severity: Severity = Severity.REVIEW


def _error(code: str, message: str) -> Issue:
    return Issue(code, message, Severity.ERROR)


def check_points(stations: np.ndarray, elevations: np.ndarray) -> list[Issue]:
    """Check the shape of a section. Equal neighbouring stations are allowed (walls)."""
    if len(stations) != len(elevations):
        return [_error("length mismatch", "Stations and elevations differ in number")]
    if len(stations) < 2:
        return [_error("too few points", f"Only {len(stations)} point(s)")]
    if not (np.isfinite(stations).all() and np.isfinite(elevations).all()):
        return [_error("not a number", "Some stations or elevations are missing")]
    issues = []
    if len(stations) > CONFIG.max_points:
        issues.append(_error("too many points", f"HEC-RAS allows {CONFIG.max_points}"))
    # Sorting would hide a typing error and draw a different river bed.
    backwards = np.flatnonzero(np.diff(stations) < 0)
    if backwards.size:
        i = int(backwards[0])
        message = f"Station {stations[i + 1]} comes after {stations[i]} (point {i + 2})"
        issues.append(_error("station order", message))
    return issues


def check_banks(stations: np.ndarray, banks: tuple[float, float] | None) -> list[Issue]:
    """Check the bank stations. Missing banks are reported, never filled in."""
    if banks is None:
        return [Issue("bank unknown", "No bank stations given")]
    left, right = banks
    # Written as "not (...)" so that a NaN bank is an error too.
    if not left < right:
        return [_error("bank order", f"Left bank {left} is not left of right bank {right}")]
    if len(stations) == 0 or not (stations[0] <= left and right <= stations[-1]):
        return [_error("bank outside", f"Banks {left}, {right} are outside the section")]
    issues = []
    if left == stations[0] and right == stations[-1]:
        # This is what the old tool wrote when the banks were missing.
        issues.append(Issue("bank at ends", "Banks are the first and last point"))
    if left not in stations or right not in stations:
        issues.append(Issue("bank between points", "A bank is not on a surveyed point"))
    return issues


def check_manning(stations: np.ndarray, zones: Sequence[ManningZone]) -> list[Issue]:
    """Check that Manning's n is positive and covers the section from its left end."""
    if not zones:
        return [_error("no manning", "No Manning's n given")]
    if not all(zone.n > 0 for zone in zones):
        return [_error("manning value", "Manning's n must be greater than zero")]
    starts = [zone.start_station for zone in zones]
    if not all(a <= b for a, b in zip(starts, starts[1:], strict=False)):
        return [_error("manning order", "Manning zones are not in station order")]
    if len(stations) and starts[0] > stations[0]:
        return [_error("manning gap", "The first Manning zone starts inside the section")]
    if len(stations) and starts[-1] > stations[-1]:
        return [_error("manning outside", "A Manning zone starts beyond the section")]
    return []


def check_section(section: CrossSection) -> list[Issue]:
    """Run every check on one section."""
    return [
        *check_points(section.stations, section.elevations),
        *check_banks(section.stations, section.banks),
        *check_manning(section.stations, section.manning),
    ]
