"""Conformal prediction. All numbers here are synthetic."""

import numpy as np
import pytest
import torch
from test_baselines import make_river

from rivermae.model.mae import RiverMAE
from rivermae.uncertainty.conformal import conformal_factor
from rivermae.uncertainty.spread import CONSTANT, at_places, fit_spread, model_cases


def test_one_score_per_river_is_the_textbook_formula() -> None:
    scores = np.random.default_rng(0).permutation(np.arange(1.0, 20.0))  # 1 to 19
    # The ceil(0.9 * (19 + 1)) = 18th smallest score.
    assert conformal_factor(scores, np.arange(19), 0.9) == 18


def test_too_few_rivers_give_an_infinite_range() -> None:
    # With 8 rivers, nobody can promise 90%, and the method must say so.
    assert conformal_factor(np.arange(8.0), np.arange(8), 0.9) == float("inf")
    assert conformal_factor(np.arange(9.0), np.arange(9), 0.9) == 8


def test_long_rivers_do_not_dominate() -> None:
    # 19 rivers with small errors, one with 1000 sections and huge errors.
    scores = np.concatenate([np.ones(19), np.full(1000, 100.0)])
    rivers = np.concatenate([np.arange(19), np.full(1000, 19)])
    assert conformal_factor(scores, rivers, 0.9) == 1
    assert np.quantile(scores, 0.9) == 100  # what plain pooling would say


def test_coverage_is_right_for_new_rivers_that_differ_from_each_other() -> None:
    rng = np.random.default_rng(1)
    hierarchical, pooled = [], []
    for _ in range(400):
        # Every river has its own size of error, and hard rivers are short.
        size = rng.exponential(1.0, 41)
        count = np.where(size > 1, 2, 60)
        rivers = np.repeat(np.arange(40), count[:40])
        scores = np.abs(rng.normal(0, size[rivers]))
        new = np.abs(rng.normal(0, size[40], 200))
        hierarchical.append((new <= conformal_factor(scores, rivers, 0.9)).mean())
        pooled.append((new <= np.quantile(scores, 0.9)).mean())
    assert 0.89 <= np.mean(hierarchical) <= 0.94
    assert np.mean(pooled) < 0.8


def test_agrees_with_mapie() -> None:
    # MAPIE is optional, and knows no rivers. With one score per river, both must agree.
    mapie = pytest.importorskip("mapie.regression")
    from sklearn.dummy import DummyRegressor

    rng = np.random.default_rng(2)
    x, y = np.zeros((137, 1)), rng.normal(size=137)
    zero = DummyRegressor(strategy="constant", constant=0.0).fit(x, y)
    theirs = mapie.SplitConformalRegressor(zero, confidence_level=0.9, prefit=True)
    theirs.conformalize(x, y)
    _, interval = theirs.predict_interval(x[:1])
    ours = conformal_factor(np.abs(y), np.arange(137), 0.9)
    np.testing.assert_allclose(np.ravel(interval), [-ours, ours])


def test_ranges_are_wider_where_errors_were_larger() -> None:
    torch.manual_seed(0)
    rivers = [make_river(f"r{i}", 12, seed=i) for i in range(6)]
    cases = model_cases(RiverMAE().eval(), rivers, 1)
    assert cases.levels.shape == (60, 64) and cases.errors().shape == (60, 200)
    cases.true_levels = cases.true_levels.copy()
    cases.true_levels[:, :40] += 5  # the left end becomes hard, and by symmetry the right
    spread = fit_spread(cases)(cases)
    assert spread[:, 0].mean() > 3 * spread[:, 32].mean()
    assert np.ptp(at_places(cases, CONSTANT(cases))) == 0


def test_the_shape_of_the_range_does_not_know_the_hidden_section() -> None:
    torch.manual_seed(0)
    model = RiverMAE().eval()
    river = make_river("a", 9, seed=1)
    before = model_cases(model, [river], 1)
    spread = fit_spread(before)
    other = make_river("b", 9, seed=50).sections[4]
    river.sections[4] = type(other)(**(vars(other) | {"distance": river.sections[4].distance}))
    after = model_cases(model, [river], 1)
    np.testing.assert_array_equal(spread(before)[3], spread(after)[3])  # row 3 hides section 4
    assert not np.array_equal(before.true_levels[3], after.true_levels[3])
