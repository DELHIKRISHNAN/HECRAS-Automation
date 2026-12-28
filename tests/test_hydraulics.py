"""Hydraulics against channels calculated by hand. All shapes are synthetic."""

import math

import numpy as np
import pytest

from rivermae.geometry.hydraulics import conveyance, section_hydraulics
from rivermae.geometry.parser import ManningZone

# 10 wide with vertical walls, bed at 0, walls to 5.
RECTANGLE = (np.array([0.0, 0.0, 10.0, 10.0]), np.array([5.0, 0.0, 0.0, 5.0]))
# Bed 10 wide, side slopes 2 horizontal to 1 vertical, 5 high.
TRAPEZOID = (np.array([0.0, 10.0, 20.0, 30.0]), np.array([5.0, 0.0, 0.0, 5.0]))


def test_rectangle() -> None:
    # Depth 2: A = 10 * 2 = 20, P = 10 + 2 * 2 = 14
    result = section_hydraulics(*RECTANGLE, level=2)
    assert result.area == pytest.approx(20)
    assert result.wetted_perimeter == pytest.approx(14)
    assert result.hydraulic_radius == pytest.approx(20 / 14)


def test_trapezoid() -> None:
    # Depth 2: A = (10 + 2 * 2) * 2 = 28, P = 10 + 2 * 2 * sqrt(1 + 2^2) = 18.944
    result = section_hydraulics(*TRAPEZOID, level=2)
    assert result.area == pytest.approx(28)
    assert result.wetted_perimeter == pytest.approx(10 + 4 * math.sqrt(5))


@pytest.mark.parametrize("factor", [1.0, 1.486])
def test_conveyance_of_one_zone(factor: float) -> None:
    # K = factor / n * A * R^(2/3)
    expected = factor / 0.03 * 20 * (20 / 14) ** (2 / 3)
    for banks in (None, (0.0, 10.0)):
        result = conveyance(*RECTANGLE, 2, [ManningZone(0, 0.03)], banks, factor)
        assert result == pytest.approx(expected)


def test_conveyance_adds_up_zones() -> None:
    # Two halves, each A = 10 and P = 5 + 2 = 7. The border at 5 adds no friction.
    zones = [ManningZone(0, 0.03), ManningZone(5, 0.06)]
    half = 10 * (10 / 7) ** (2 / 3)
    result = conveyance(*RECTANGLE, 2, zones, None, 1.0)
    assert result == pytest.approx(half / 0.03 + half / 0.06)


def test_separate_strips_with_the_same_n_are_not_merged() -> None:
    # Strips 0-4, 4-6 and 6-10, all 2 deep. The outer ones have the same n.
    zones = [ManningZone(0, 0.06), ManningZone(4, 0.03), ManningZone(6, 0.06)]
    outer = 8 * (8 / 6) ** (2 / 3) / 0.06
    inner = 4 * (4 / 2) ** (2 / 3) / 0.03
    # A deeper bed on the left makes merging give a different answer.
    x = np.array([0.0, 0.0, 4.0, 4.0, 10.0, 10.0])
    z = np.array([5.0, -2.0, -2.0, 0.0, 0.0, 5.0])
    deep = 16 * (16 / 8) ** (2 / 3) / 0.06  # A = 4 * 4, P = 4 (wall) + 4
    step = 4 * (4 / (2 + 2)) ** (2 / 3) / 0.03  # the step belongs to the zone at 4
    assert conveyance(*RECTANGLE, 2, zones, None, 1.0) == pytest.approx(2 * outer + inner)
    assert conveyance(x, z, 2, zones, None, 1.0) == pytest.approx(deep + step + outer)


def test_banks_split_the_section_even_if_n_is_the_same() -> None:
    # Overbank 0-10 is 1 deep: A = 10, P = 1 (outer wall) + 10 = 11.
    # Channel 10-20 is 3 deep: A = 30, P = 2 (step) + 10 + 3 (outer wall) = 15.
    # The step stands exactly on the bank and holds the channel water: channel.
    x = np.array([0.0, 0.0, 10.0, 10.0, 20.0, 20.0])
    z = np.array([5.0, 2.0, 2.0, 0.0, 0.0, 5.0])
    result = conveyance(x, z, 3, [ManningZone(0, 0.05)], (10.0, 20.0), 1.0)
    overbank = 10 * (10 / 11) ** (2 / 3) / 0.05
    channel = 30 * (30 / 15) ** (2 / 3) / 0.05
    assert result == pytest.approx(overbank + channel)


def test_wall_on_the_right_bank_has_the_roughness_of_the_channel() -> None:
    # Mirror image of the section above, with a rougher overbank from station 10 on.
    x = np.array([0.0, 0.0, 10.0, 10.0, 20.0, 20.0])
    z = np.array([5.0, 0.0, 0.0, 2.0, 2.0, 5.0])
    zones = [ManningZone(0, 0.03), ManningZone(10, 0.08)]
    channel = 30 * (30 / 15) ** (2 / 3) / 0.03
    overbank = 10 * (10 / 11) ** (2 / 3) / 0.08
    result = conveyance(x, z, 3, zones, (0.0, 10.0), 1.0)
    assert result == pytest.approx(channel + overbank)


def test_steep_channel_uses_one_composite_n() -> None:
    # V-shaped channel, 4 deep, sides 1:1. Each side has P = 4 * sqrt(2), A = 8.
    x, z = np.array([0.0, 4.0, 8.0]), np.array([4.0, 0.0, 4.0])
    zones = [ManningZone(0, 0.03), ManningZone(4, 0.06)]
    n = ((0.03**1.5 + 0.06**1.5) / 2) ** (2 / 3)
    expected = 16 * (16 / (8 * math.sqrt(2))) ** (2 / 3) / n
    assert conveyance(x, z, 4, zones, (0.0, 8.0), 1.0) == pytest.approx(expected)


def test_flat_channel_keeps_its_zones_apart() -> None:
    # Same channel but 10 times wider: sides of 10:1 are flatter than 5:1.
    x, z = np.array([0.0, 40.0, 80.0]), np.array([4.0, 0.0, 4.0])
    zones = [ManningZone(0, 0.03), ManningZone(40, 0.06)]
    side = 80 * (80 / math.hypot(40, 4)) ** (2 / 3)
    result = conveyance(x, z, 4, zones, (0.0, 80.0), 1.0)
    assert result == pytest.approx(side / 0.03 + side / 0.06)


@pytest.mark.parametrize("level", [0.0, -1.0])
def test_dry_section(level: float) -> None:
    result = section_hydraulics(*RECTANGLE, level)
    assert (result.area, result.wetted_perimeter, result.hydraulic_radius) == (0, 0, 0)
    assert conveyance(*RECTANGLE, level, [ManningZone(0, 0.03)], None, 1.0) == 0


def test_water_above_the_ends_is_reported() -> None:
    # Depth 6 over walls of 5: area still 10 * 6, but no friction on the missing wall.
    result = section_hydraulics(*RECTANGLE, level=6)
    assert result.overtopped
    assert result.area == pytest.approx(60)
    assert result.wetted_perimeter == pytest.approx(20)
    assert not section_hydraulics(*RECTANGLE, level=4).overtopped
