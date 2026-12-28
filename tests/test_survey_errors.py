"""Survey mistakes: making them, finding them, and counting correctly. All synthetic."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_baselines import make_river

from rivermae.data.clean import River
from rivermae.model.dataset import SectionTable
from rivermae.model.mae import RiverMAE
from rivermae.tasks.rules import level_score, robust_z, spike_scores
from rivermae.tasks.survey_errors import (
    LEVEL_MISTAKES,
    POINT_MISTAKES,
    Survey,
    average_precision,
    expect,
    linear_residuals,
    points_to_mistake,
    precision_recall,
    residuals,
    surveys_of,
)


@pytest.fixture
def river() -> River:
    """A river 120 m above sea level, with 30 points in each section."""
    river = make_river("a", 9, seed=1)
    for i, s in enumerate(river.sections):
        x = np.linspace(s.stations[0], s.stations[-1], 30)
        z = np.interp(x, s.stations, s.elevations) + 120
        river.sections[i] = replace(s, stations=x, elevations=z)
    return river


@pytest.fixture(scope="module")
def model() -> RiverMAE:
    torch.manual_seed(0)
    model = RiverMAE()
    torch.nn.init.normal_(model.write_patch.weight, std=0.1)
    return model.eval()


@pytest.mark.parametrize("kind", POINT_MISTAKES)
def test_a_point_mistake_changes_one_value_of_a_copy(river: River, kind: str) -> None:
    rng = np.random.default_rng(0)
    for survey in surveys_of([river]):
        before = survey.section.elevations.copy()
        wrong = POINT_MISTAKES[kind](survey, rng)
        changed = np.flatnonzero(wrong.section.elevations != before)
        assert changed.tolist() == [wrong.wrong_point]
        assert wrong.size == pytest.approx(
            abs(wrong.section.elevations - before)[wrong.wrong_point]
        )
        np.testing.assert_array_equal(survey.section.elevations, before)


def test_digits_are_changed_as_described(river: River) -> None:
    survey = surveys_of([river])[0]
    rng = np.random.default_rng(3)
    for _ in range(50):
        wrong = POINT_MISTAKES["swapped digits"](survey, rng)
        old, new = (
            f"{s.section.elevations[wrong.wrong_point]:.2f}".zfill(6) for s in (survey, wrong)
        )
        assert sorted(old) == sorted(new) and sum(a != b for a, b in zip(old, new)) == 2  # noqa: B905
    wrong = POINT_MISTAKES["missing decimal point"](survey, rng)
    i = wrong.wrong_point
    assert wrong.section.elevations[i] == pytest.approx(100 * survey.section.elevations[i])


def test_level_mistakes_change_every_value(river: River) -> None:
    rng = np.random.default_rng(0)
    survey = surveys_of([river])[2]
    shifted = LEVEL_MISTAKES["level shift"](survey, rng)
    change = shifted.section.elevations - survey.section.elevations
    np.testing.assert_allclose(np.abs(change), shifted.size)
    mixed = LEVEL_MISTAKES["feet and metres"](survey, rng)
    ratio = mixed.section.elevations / survey.section.elevations
    assert ratio.mean() == pytest.approx(3.2808, abs=0.01) or ratio.mean() == pytest.approx(
        0.3048, abs=0.001
    )


def test_all_checks_find_an_obvious_mistake(river: River, model: RiverMAE) -> None:
    survey = surveys_of([river])[3]
    levels = survey.section.elevations.copy()
    levels[12] += 30
    wrong = replace(survey, section=replace(survey.section, elevations=levels), wrong_point=12)
    expected = expect(model, SectionTable([river]), [wrong], hide=1)
    for scores in (
        spike_scores(wrong.section),
        robust_z(linear_residuals(wrong, river)),
        np.abs(residuals([wrong], expected)[0]),
    ):
        assert points_to_mistake(scores, wrong)


def test_the_model_does_not_see_the_part_it_judges(river: River, model: RiverMAE) -> None:
    survey = surveys_of([river])[3]
    table = SectionTable([river])
    levels = survey.section.elevations.copy()
    levels[1] += 30  # on the left overbank, in the first patches
    wrong = replace(survey, section=replace(survey.section, elevations=levels))
    whole = [expect(model, table, [s], hide=None).levels for s in (survey, wrong)]
    np.testing.assert_array_equal(*whole)  # nothing of the section is visible
    clean, other = (expect(model, table, [s], hide=1).levels[0] for s in (survey, wrong))
    # Point 1 lies in patch 0. That patch is hidden while it is judged.
    np.testing.assert_allclose(clean[:8], other[:8], atol=1e-3)
    assert not np.allclose(clean[8:], other[8:], atol=1e-3)  # elsewhere the mistake is visible


def test_a_huge_mistake_does_not_hide_itself() -> None:
    values = np.append(np.random.default_rng(0).normal(size=99), 1e6)
    assert robust_z(values)[-1] > 1e5
    assert abs(values[-1] - values.mean()) / values.std() < 10  # the usual z-score


def test_spike_rule_ignores_a_straight_slope_and_walls(river: River) -> None:
    section = river.sections[0]
    x, z = np.array([0.0, 1, 5, 6, 20]), np.array([0.0, 2, 10, 12, 40])
    assert spike_scores(replace(section, stations=x, elevations=z))[1:-1].max() < 1e-6
    wall = np.array([0.0, 1, 1, 1, 2])  # equal stations must not divide by zero
    assert np.isfinite(spike_scores(replace(section, stations=wall, elevations=z))).all()


def test_level_score_sees_a_shift_but_not_a_spike() -> None:
    noise = np.random.default_rng(0).normal(0, 0.2, 100)
    spike = noise.copy()
    spike[5] = 50
    assert level_score(noise + 2) > 5
    assert level_score(spike) < 1


def test_precision_and_recall_by_hand() -> None:
    # Alarms from high to low: right, clean, right, wrong place, clean.
    precision, recall = precision_recall(
        np.array([9.0, 7, 6]), np.array([True, True, False]), np.array([8.0, 1])
    )
    np.testing.assert_allclose(precision, [1, 1 / 2, 2 / 3, 2 / 4, 2 / 5])
    np.testing.assert_allclose(recall, [1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3])
    assert average_precision(precision, recall) == pytest.approx(1 / 3 + 1 / 3 * 2 / 3)


def test_equal_scores_raise_alarms_together() -> None:
    precision, _ = precision_recall(np.ones(3), np.ones(3, dtype=bool), np.ones(3))
    assert precision.tolist() == [0.5]


def test_surveys_have_two_neighbours(river: River) -> None:
    surveys: list[Survey] = surveys_of([river, make_river("b", 3, seed=2)])
    assert [s.position for s in surveys] == [1, 2, 3, 4, 5, 6, 7, 1]
