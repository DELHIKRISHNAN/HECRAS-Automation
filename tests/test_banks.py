"""Checks of the bank labels. All sections here are synthetic."""

import numpy as np

from rivermae.tasks.banks import move_bank, nearest_points, one_level_explains, water_edge

VALLEY = np.array([9.0, 6, 5, 2, 0, 1, 4, 5.5, 8])


def test_banks_at_the_edge_of_one_water_level_are_recognised() -> None:
    assert one_level_explains(VALLEY, 1, 7)  # e.g. a level of 5.2
    assert not one_level_explains(np.array([5.0, 0, 6, 0, 7]), 0, 4)  # an island is in the way
    assert not one_level_explains(VALLEY, 3, 4)  # nothing lies between these banks


def test_water_edge_is_the_first_dry_point_on_each_side() -> None:
    assert water_edge(VALLEY, 4, 5.2) == (1, 7)
    assert water_edge(VALLEY, 4, 5.0) == (2, 7)  # a point exactly at the level is dry
    assert water_edge(VALLEY, 4, 8.5) is None  # the water runs out on the right
    assert water_edge(VALLEY, 0, 5.2) is None  # the start is not under water


def test_the_rule_and_the_check_agree() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        ground = np.abs(np.arange(-10, 11)) + rng.normal(0, 1.5, 21)
        low = 6 + int(np.argmin(ground[6:15]))
        edge = water_edge(ground, low, ground[low] + 3)
        if edge:
            assert one_level_explains(ground, *edge)


def test_moving_a_bank_keeps_the_section_valid() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        left, right = move_bank(2, 5, 9, rng)
        assert 0 <= left < right - 1 and right <= 8


def test_nearest_points() -> None:
    assert nearest_points(np.array([0.0, 1, 2, 3]), (0.9, 3.0)) == (1, 3)
