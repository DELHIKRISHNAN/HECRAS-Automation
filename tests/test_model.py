"""Leakage, masking and shapes of the transformer. All rivers here are synthetic."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_baselines import make_river, make_section

from rivermae.baselines.linear import predict_linear_lowest
from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.evaluate.gaps import make_gaps
from rivermae.evaluate.metrics import score
from rivermae.model import train as module
from rivermae.model.dataset import SectionTable, gap_batches, mirror, training_batches
from rivermae.model.infer import make_predictor, window_of
from rivermae.model.mae import RiverMAE
from rivermae.model.masking import patches, random_mask, stretch, whole_sections
from rivermae.model.tokens import Windows, level_at, point_offsets, prepare
from rivermae.model.train import ground_error, load_log, loss_of, train
from rivermae.model.window import PATCHES, TOKENS, section_numbers

SMALL = replace(CONFIG, encoder_dim=32, decoder_dim=32, encoder_layers=1, decoder_layers=1)


@pytest.fixture(scope="module")
def model() -> RiverMAE:
    """Random weights, also in the last layer, so that every input has an effect."""
    torch.manual_seed(0)
    model = RiverMAE(SMALL)
    for head in (model.write_patch, model.write_widths, model.write_bed):
        torch.nn.init.normal_(head.weight, std=0.1)
    return model.eval()


def cut_windows(length: int = 1) -> Windows:
    table = SectionTable([make_river("a", 12, seed=3), make_river("b", 5, seed=4)])
    return next(gap_batches(table, length, SMALL))[0]


# --- Leakage ---


@pytest.mark.parametrize("length", [1, 2, 3])
def test_changing_hidden_sections_changes_no_prediction(model: RiverMAE, length: int) -> None:
    river = make_river("a", 12, seed=99)
    position, predict = 4, make_predictor(model)
    group = (position - 1) // length
    before = predict(make_gaps(river, length)[group][0])
    old = river.sections[position]
    river.sections[position] = make_section(old.distance, 500.0, half_width=300.0, shift=5000.0)
    for a, b in zip(before, predict(make_gaps(river, length)[group][0]), strict=True):
        np.testing.assert_array_equal(a.offsets, b.offsets)
        np.testing.assert_array_equal(a.elevations, b.elevations)
        assert np.isfinite(b.elevations).all()


def test_no_input_depends_on_a_hidden_number_for_any_mask(model: RiverMAE) -> None:
    # Training windows do contain the hidden numbers, so this checks `prepare` itself.
    rng = np.random.default_rng(0)
    windows = cut_windows()
    for way in (whole_sections, stretch, patches):
        masks = np.stack([way(int(n), rng, SMALL) for n in windows.present.sum(1)])
        hidden = torch.from_numpy(masks)
        broken = replace(
            windows,
            hidden=hidden,
            levels=windows.levels.masked_fill(
                hidden[..., :PATCHES].repeat_interleave(CONFIG.patch_points, -1), torch.nan
            ),
            widths=windows.widths.masked_fill(hidden[..., PATCHES:], torch.nan),
        )
        good = replace(windows, hidden=hidden)
        for a, b in zip(vars(prepare(good)).values(), vars(prepare(broken)).values(), strict=True):
            assert torch.equal(a, b)
        assert torch.equal(model(good)[0].levels, model(broken)[0].levels)


def test_visible_sections_do_matter(model: RiverMAE) -> None:
    windows = cut_windows()
    changed = replace(windows, levels=windows.levels.clone())
    slot = int(windows.hidden[0].all(-1).nonzero()[0]) + 2  # not even the direct neighbour
    changed.levels[0, slot, :20] += 3
    a, b = model(windows)[0].levels, model(changed)[0].levels
    assert not torch.allclose(a[0], b[0])
    assert torch.allclose(a[1:], b[1:], atol=1e-5)  # other windows are not affected


def test_station_numbers_do_not_matter(model: RiverMAE) -> None:
    river, predict = make_river("a", 6, seed=5), make_predictor(model)
    before = predict(make_gaps(river, 1)[1][0])[0]
    for i, s in enumerate(river.sections):
        shift = 1000.0 * i
        river.sections[i] = replace(
            s, stations=s.stations + shift, banks=(s.banks[0] + shift, s.banks[1] + shift)
        )
    after = predict(make_gaps(river, 1)[1][0])[0]
    np.testing.assert_allclose(after.elevations, before.elevations, atol=1e-3)


# --- Numbers in and out ---


def test_untrained_model_is_linear_interpolation() -> None:
    river = make_river("a", 12, seed=8)
    predict = make_predictor(RiverMAE(SMALL))
    for length in (1, 3):
        for gap, hidden in make_gaps(river, length):
            pairs = zip(predict(gap), predict_linear_lowest(gap), hidden, strict=True)
            for ours, linear, section in pairs:
                a, b = score(ours, section), score(linear, section)
                assert a["rmse_m"] == pytest.approx(b["rmse_m"], abs=0.02)
                assert a["bed_error_m"] == pytest.approx(b["bed_error_m"], abs=0.002)


def test_prediction_and_training_use_the_same_windows(model: RiverMAE) -> None:
    river = make_river("a", 14, seed=2)
    batch = next(gap_batches(SectionTable([river]), 2, SMALL))[0]
    for i, (gap, _) in enumerate(make_gaps(river, 2)):
        window, _ = window_of(gap, SMALL.window)
        assert torch.equal(window.hidden[0], batch.hidden[i])
        assert torch.allclose(window.place[0], batch.place[i])
        one = Windows(**{k: v[i : i + 1] for k, v in vars(batch).items()})
        assert torch.allclose(model(window)[0].levels, model(one)[0].levels, atol=1e-3)


def test_level_at_equals_numpy() -> None:
    x = torch.tensor([[-5.0, -1.0, 0.0, 0.0, 4.0]])
    z = torch.tensor([[9.0, 2.0, 1.0, 3.0, 8.0]])
    at = torch.tensor([[-7.0, -5.0, -3.0, -0.5, 2.0, 4.0, 6.0]])
    expected = np.interp(at[0], x[0], z[0])
    np.testing.assert_allclose(level_at(x, z, at)[0], expected, rtol=1e-6)


def test_a_section_survives_the_way_into_tokens() -> None:
    section = make_section(0, bed=30, half_width=10, shift=777)
    levels, widths = section_numbers(section)
    offsets = point_offsets(torch.from_numpy(widths)[None])[0].numpy()
    assert offsets[0] == pytest.approx(-60) and offsets[-1] == pytest.approx(60)
    truth = np.interp(offsets, section.stations - 777, section.elevations)
    np.testing.assert_allclose(levels, truth, atol=1e-3)


def test_ground_view_shows_neighbours_at_equal_metres() -> None:
    windows = cut_windows()
    inputs = prepare(windows)
    slot = int(windows.hidden[0].all(-1).nonzero()[0])
    line, scale = inputs.line[0], inputs.scale[0]
    heights = (windows.levels[0, slot - 1] - line[slot - 1]) / scale
    own = point_offsets(windows.widths[0, slot - 1])
    wanted = inputs.offsets[0, slot]
    expected = np.interp(wanted, own, heights) - inputs.base_patches[0, slot].flatten().numpy()
    actual = inputs.ground[0, slot].flatten(0, 1)[:, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-4)


# --- Masks and training ---


def test_masks_keep_two_complete_sections() -> None:
    rng = np.random.default_rng(1)
    seen = set()
    for sections in range(3, 10):
        for _ in range(300):
            mask = random_mask(sections, rng, SMALL)
            touched = mask.any(1)
            assert touched.any() and not touched[sections:].any()
            assert sections - touched.sum() >= 2
            runs = np.flatnonzero(mask.all(1))
            if len(runs):
                assert runs[0] > 0 and runs[-1] < sections - 1
                assert len(runs) == np.ptp(runs) + 1 <= 3
                seen.add(len(runs))
    assert seen == {1, 2, 3}


def test_the_bed_output_is_the_lowest_level_and_gets_no_gradient_from_the_shape(
    model: RiverMAE,
) -> None:
    windows = cut_windows()
    whole = windows.hidden.all(-1)
    output, _ = model(windows)
    assert torch.allclose(output.levels[whole].min(-1).values, output.bed[whole])
    output.levels[whole].sum().backward()
    assert model.write_bed.weight.grad is None
    assert model.write_patch.weight.grad is not None
    model.zero_grad(set_to_none=True)


def test_loss_ignores_visible_parts(model: RiverMAE) -> None:
    table = SectionTable([make_river("a", 12, seed=3)])
    windows, truth, _ = next(gap_batches(table, 1, SMALL))
    output, inputs = model(windows)
    before = loss_of(output, inputs, windows, truth)
    visible = ~windows.hidden.all(-1)
    output.levels = output.levels + 100 * visible[..., None]
    output.patches = output.patches + 100 * visible[..., None, None]
    assert loss_of(output, inputs, windows, truth) == before


def test_ground_error_equals_the_metric(model: RiverMAE) -> None:
    river = make_river("a", 9, seed=6)
    windows, truth, _ = next(gap_batches(SectionTable([river]), 1, SMALL))
    rmse = ground_error(model(windows)[0], truth).square().mean(-1).sqrt()
    for i, (gap, hidden) in enumerate(make_gaps(river, 1)):
        expected = score(make_predictor(model)(gap)[0], hidden[0])["rmse_m"]
        assert float(rmse[i][windows.hidden[i].all(-1)][0].detach()) == pytest.approx(
            expected, abs=2e-3
        )


def test_mirroring_swaps_left_and_right() -> None:
    table = SectionTable([make_river("a", 12, seed=3)])
    windows, truth, _ = next(gap_batches(table, 1, SMALL))
    everything = torch.ones(len(windows.levels), dtype=torch.bool)
    flipped, flipped_truth = mirror(windows, truth, everything)
    a, b = point_offsets(windows.widths), point_offsets(flipped.widths)
    assert torch.allclose(a, -b.flip(-1), atol=1e-4)
    twice, _ = mirror(flipped, flipped_truth, everything)
    assert torch.equal(twice.levels, windows.levels) and torch.equal(twice.hidden, windows.hidden)
    assert flipped.hidden.shape[-1] == TOKENS


def test_training_resumes_exactly(tmp_path: Path) -> None:
    rivers = [make_river(f"r{i}", 6 + i, seed=i) for i in range(4)]
    config = replace(SMALL, epochs=3, batch_size=8, checkpoints_dir=tmp_path, patience=99)
    straight = train("straight", rivers, rivers[:2], config)

    class Stop(Exception):
        pass

    # Stop after the first epoch, then start the same run again.
    original, calls = module._save_all, []

    def save_and_stop(*args: object) -> None:
        original(*args)
        calls.append(1)
        if len(calls) == 1:
            raise Stop

    module._save_all = save_and_stop
    try:
        with pytest.raises(Stop):
            train("stopped", rivers, rivers[:2], config)
        resumed = train("stopped", rivers, rivers[:2], config)
    finally:
        module._save_all = original
    for a, b in zip(straight.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)
    log = load_log(tmp_path / "stopped" / "last.pt")
    assert [entry["epoch"] for entry in log] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="other settings"):
        train("stopped", rivers, rivers[:2], replace(config, learning_rate=1e-5))


def test_every_window_is_used_once_per_epoch() -> None:
    rivers: list[River] = [make_river("a", 12, seed=3), make_river("b", 5, seed=4)]
    table = SectionTable(rivers)
    rng = np.random.default_rng(0)
    sizes = [len(w.levels) for w, _ in training_batches(table, rng, replace(SMALL, batch_size=2))]
    assert sum(sizes) == (12 - 9 + 1) + 1
