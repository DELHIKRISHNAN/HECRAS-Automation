"""Leakage, baselines, metrics and bootstrap. All rivers here are synthetic."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rivermae.baselines.linear import predict_linear, predict_linear_lowest
from rivermae.baselines.nearest import predict_nearest
from rivermae.baselines.pca_gp import PcaGp, fit_pca_gp
from rivermae.data.clean import River, Section
from rivermae.evaluate.gaps import Gap, Prediction, centred, make_gaps
from rivermae.evaluate.metrics import score
from rivermae.evaluate.summary import bootstrap_rivers, compare, with_intervals

Predict = Callable[[Gap], list[Prediction]]


def make_section(distance: float, bed: float, half_width: float, shift: float = 0.0) -> Section:
    """A valley with a channel of the given half width, 2 m deep, and sloping overbanks."""
    w = half_width
    x = np.array([-w - 50, -w, -w / 2, w / 2, w, w + 50]) + shift
    z = np.array([5.0, 2.0, 0.0, 0.0, 2.0, 5.0]) + bed
    banks = (shift - w, shift + w)
    manning = np.array([[x[0], 0.05]])
    return Section(str(distance), distance, x, z, banks, manning, None, "SYNTHETIC")


def make_river(name: str, count: int, seed: int) -> River:
    rng = np.random.default_rng(seed)
    sections = [
        make_section(100.0 * i, bed=0.1 * i + rng.normal(0, 0.05), half_width=rng.uniform(8, 12))
        for i in reversed(range(count))
    ]
    return River(name, name, "synthetic", {name}, 1.0, sections)


@pytest.fixture(scope="module")
def gp() -> PcaGp:
    return fit_pca_gp([make_river(f"train {i}", 12, i) for i in range(8)], seed=0)


@pytest.fixture(params=["nearest", "linear", "linear_lowest", "pca_gp"])
def predict(request: pytest.FixtureRequest, gp: PcaGp) -> Predict:
    return {
        "nearest": predict_nearest,
        "linear": predict_linear,
        "linear_lowest": predict_linear_lowest,
        "pca_gp": gp.predict,
    }[request.param]


# --- Leakage ---


@pytest.mark.parametrize("length", [1, 2, 3])
def test_changing_hidden_values_changes_no_prediction(predict: Predict, length: int) -> None:
    river = make_river("a", 12, seed=99)
    position = 4  # inside a hidden group for every gap length
    group = (position - 1) // length
    before = predict(make_gaps(river, length)[group][0])

    old = river.sections[position]
    fake = make_section(old.distance, bed=500.0, half_width=300.0, shift=5000.0)
    river.sections[position] = fake
    gap, hidden = make_gaps(river, length)[group]
    assert any(section is fake for section in hidden)
    for a, b in zip(before, predict(gap), strict=True):
        np.testing.assert_array_equal(a.offsets, b.offsets)
        np.testing.assert_array_equal(a.elevations, b.elevations)
        assert a.banks == b.banks


def test_hidden_sections_are_never_visible() -> None:
    river = make_river("a", 12, seed=1)
    for length in (1, 2, 3):
        for gap, hidden in make_gaps(river, length):
            visible = {id(section) for section in (*gap.upstream, *gap.downstream)}
            assert not visible & {id(section) for section in hidden}
            assert len(visible) + length == len(river.sections)
            assert gap.upstream[-1].distance > max(gap.distances)
            assert gap.downstream[0].distance < min(gap.distances)


def test_station_numbers_of_neighbours_do_not_matter(predict: Predict) -> None:
    # In the Texas files, station 5000 ft is always the channel. Nobody may use that.
    river = make_river("a", 6, seed=5)
    before = predict(make_gaps(river, 1)[1][0])[0]
    for i, s in enumerate(river.sections):
        shift = 1000.0 * i
        river.sections[i] = replace(
            s, stations=s.stations + shift, banks=(s.banks[0] + shift, s.banks[1] + shift)
        )
    after = predict(make_gaps(river, 1)[1][0])[0]
    np.testing.assert_allclose(after.offsets, before.offsets, atol=1e-6)
    np.testing.assert_allclose(after.elevations, before.elevations, atol=1e-6)


# --- Baselines ---


def test_each_section_is_hidden_at_most_once() -> None:
    river = make_river("a", 12, seed=1)
    assert [len(make_gaps(river, n)) for n in (1, 2, 3)] == [10, 5, 3]
    assert make_gaps(make_river("b", 3, seed=1), 2) == []


def test_nearest_copies_the_closer_neighbour() -> None:
    sections = [make_section(d, bed=d, half_width=10) for d in (100.0, 70.0, 0.0)]
    gap = make_gaps(River("a", "a", "s", {"w"}, 1.0, sections), 1)[0][0]
    assert predict_nearest(gap)[0].elevations.min() == 100.0


@pytest.mark.parametrize("method", [predict_linear, predict_linear_lowest])
def test_linear_is_exact_on_a_river_that_changes_linearly(method: Predict) -> None:
    # Bed and width both change evenly, and the gap is not in the middle.
    sections = [make_section(d, bed=d / 100, half_width=10 + d / 50) for d in (100.0, 30.0, 0.0)]
    gap, hidden = make_gaps(River("a", "a", "s", {"w"}, 1.0, sections), 1)[0]
    result = score(method(gap)[0], hidden[0])
    assert all(value == pytest.approx(0, abs=1e-9) for value in result.values())


def test_matching_the_lowest_point_keeps_a_moving_notch_deep() -> None:
    def notch(distance: float, place: float) -> Section:
        x = np.array([-60.0, -20, place - 1, place - 0.9, place + 0.9, place + 1, 20, 60])
        z = np.array([9.0, 4, 4, 0, 0, 4, 4, 9])
        banks = (-20.0, 20.0)
        manning = np.array([[-60.0, 0.05]])
        return Section(str(distance), distance, x, z, banks, manning, None, "SYNTHETIC")

    sections = [notch(200.0, -10.0), notch(100.0, 0.0), notch(0.0, 10.0)]
    gap, hidden = make_gaps(River("a", "a", "s", {"w"}, 1.0, sections), 1)[0]
    assert score(predict_linear(gap)[0], hidden[0])["bed_error_m"] == pytest.approx(2.0)
    assert score(predict_linear_lowest(gap)[0], hidden[0])["bed_error_m"] == pytest.approx(0.0)


def test_gp_is_less_certain_in_the_middle_of_a_longer_gap(gp: PcaGp) -> None:
    river = make_river("a", 12, seed=7)
    short, long = make_gaps(river, 1)[4][0], make_gaps(river, 3)[1][0]
    assert short.distances[0] == long.distances[1]
    std_short, std_long = gp.predict(short)[0].std, gp.predict(long)[1].std
    assert std_short is not None and std_long is not None
    assert std_long.mean() >= std_short.mean()


# --- Metrics ---


def test_a_perfect_prediction_scores_zero() -> None:
    section = make_section(0, bed=3, half_width=10, shift=1234)
    assert all(v == pytest.approx(0, abs=1e-9) for v in score(centred(section), section).values())


def test_a_section_that_is_one_metre_too_high() -> None:
    section = make_section(0, bed=0, half_width=10)
    truth = centred(section)
    result = score(replace(truth, elevations=truth.elevations + 1), section)
    assert result["rmse_m"] == result["mae_m"] == result["bed_error_m"] == pytest.approx(1)
    assert result["width_error"] == 0
    # Level 50% = 2.5 m. True area: channel 2 m deep = (10 + 20) / 2 * 2 = 30, then
    # 0.5 m above it, 20 wide plus two overbank triangles 0.5 / 3 * 50 = 8.333 wide.
    true_area = 30 + 0.5 * 20 + 2 * 0.5 * 0.5 * 25 / 3
    # Predicted: 1.5 m of water in the same channel, which is then 17.5 wide.
    assert result["area_error_50%"] == pytest.approx(1 - 1.5 * (10 + 17.5) / 2 / true_area)


def test_a_narrow_prediction_is_not_rewarded() -> None:
    section = make_section(0, bed=0, half_width=10)
    truth = centred(section)
    narrow = replace(truth, offsets=truth.offsets[1:-1], elevations=truth.elevations[1:-1])
    assert score(narrow, section)["rmse_m"] > 0.5


def test_coverage_counts_points_inside_the_range() -> None:
    section = make_section(0, bed=0, half_width=10)
    truth = centred(section)
    wrong = replace(truth, elevations=truth.elevations + 1)
    for std, covered in ((1.0, 1.0), (0.5, 0.0)):
        result = score(replace(wrong, std=np.full(6, std)), section)
        assert result["covered_90"] == covered
        assert result["interval_width_90_m"] == pytest.approx(2 * 1.645 * std)


# --- Bootstrap ---


def test_interval_matches_theory() -> None:
    values = np.random.default_rng(0).normal(10, 2, 400)
    low, high = with_intervals(values, seed=1)["mean_ci95"]
    assert high - low == pytest.approx(2 * 1.96 * values.std() / 20, rel=0.1)
    assert len(bootstrap_rivers(values, 1)[0]) == 2000


def test_paired_comparison_removes_the_difficulty_of_rivers() -> None:
    difficulty = np.random.default_rng(0).uniform(0, 100, 50)
    rows = [
        {"method": m, "gap": 1, "river_id": str(i), "x": d - better}
        for i, d in enumerate(difficulty)
        for m, better in (("ours", 1.0), ("theirs", 0.0))
    ]
    table = pd.DataFrame(rows).set_index(["method", "gap", "river_id"])
    result = compare(table, "ours", "theirs", "x", seed=1)["1"]
    assert result["mean"] == result["median"] == pytest.approx(-1)
    assert result["mean_ci95"] == pytest.approx([-1, -1])
