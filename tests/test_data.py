"""Cleaning and splitting. Small rivers here are synthetic.

The last tests check the real split list, which is stored in the repository.
"""

import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rivermae.config import CONFIG, ROOT
from rivermae.data.clean import (
    River,
    Section,
    distances_from_downstream,
    reason_to_remove,
    remove_repeats,
    to_metres,
)
from rivermae.data.quality import flat_bed, linear_residuals
from rivermae.data.sources import unit_factor
from rivermae.data.split import remove_shared_ground, split_rivers, split_watersheds
from rivermae.data.store import load_dataset, save_dataset
from rivermae.geometry.parser import CrossSection, parse_file

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_river.g01"
WATERSHEDS = [f"watershed {i}" for i in range(8)]


def make_section(seed: int, distance: float = 0.0, y: float | None = None) -> Section:
    rng = np.random.default_rng(seed)
    y = seed * 1000.0 if y is None else y
    return Section(
        river_station=str(distance),
        distance=distance,
        stations=np.array([0.0, 10.0, 20.0, 30.0]),
        elevations=rng.uniform(0, 5, 4),
        banks=(10.0, 20.0),
        manning=np.array([[0.0, 0.05]]),
        cut_line=np.array([[0.0, y], [30.0, y]]),
        description="SYNTHETIC",
    )


def make_river(name: str, watershed: str, seeds: range) -> River:
    sections = [make_section(s, distance=100.0 * (seeds.stop - s)) for s in seeds]
    return River(name, name, "synthetic", {watershed}, 1.0, sections)


@pytest.fixture
def raw() -> list[CrossSection]:
    return parse_file(FIXTURE).cross_sections()


def test_interpolated_sections_are_removed(raw: list[CrossSection]) -> None:
    assert reason_to_remove(raw[0]) is None
    assert reason_to_remove(raw[3]) == "interpolated (marked *)"
    noted = replace(raw[0], description="Interpolated between 5 and 6")
    assert reason_to_remove(noted) == "interpolated (in description)"


def test_sections_without_banks_are_removed(raw: list[CrossSection]) -> None:
    assert reason_to_remove(raw[2]) == "bank unknown"


def test_distances_use_channel_lengths_of_all_sections(raw: list[CrossSection]) -> None:
    # Channel lengths in the file: 100, 200, 100, 0.
    assert distances_from_downstream(raw) == [400, 300, 100, 0]


def test_feet_become_metres(raw: list[CrossSection]) -> None:
    section = to_metres(raw[0], 400, 0.3048)
    assert section.distance == pytest.approx(121.92)
    assert section.stations[-1] == pytest.approx(12.192)
    assert section.banks == pytest.approx((3.048, 9.144))
    assert section.manning[1].tolist() == pytest.approx([3.048, 0.03])


def test_units_are_never_assumed() -> None:
    assert unit_factor("Title\nEnglish Units\n", "a") == 0.3048
    assert unit_factor("Title\nSI Units\n", "a") == 1.0
    with pytest.raises(ValueError, match="units"):
        unit_factor("Title\n", "a")


def test_a_river_stored_twice_is_kept_once_with_both_watersheds() -> None:
    long, copy = make_river("a", "one", range(1, 6)), make_river("b", "two", range(1, 4))
    removed: Counter[str] = Counter()
    rivers = remove_repeats([copy, long], removed)
    assert [river.name for river in rivers] == ["a"]
    assert rivers[0].watersheds == {"one", "two"}
    assert removed["exact duplicate"] == 3


def test_a_new_version_of_the_same_place_is_a_repeat() -> None:
    old = make_river("a", "one", range(1, 6))
    new = make_river("b", "two", range(1, 4))
    new.sections = [replace(s, elevations=s.elevations + 0.5) for s in new.sections]
    removed: Counter[str] = Counter()
    assert len(remove_repeats([old, new], removed)) == 1
    assert removed["same place, other version"] == 3


def test_sections_made_by_interpolation_are_noticed() -> None:
    river = make_river("a", "one", range(1, 4))
    up, middle, down = river.sections
    assert linear_residuals(river)[0] > CONFIG.copied_section_rmse
    river.sections[1] = replace(middle, elevations=(up.elevations + down.elevations) / 2)
    assert linear_residuals(river)[0] < CONFIG.copied_section_rmse


def test_a_flat_bed_is_recognised() -> None:
    section = make_section(1)
    assert flat_bed(section) is None
    drawn = replace(section, elevations=np.array([5.0, 1.0, 1.0, 5.0]))
    assert flat_bed(drawn) == (15.0, 10.0)
    two_channels = replace(section, elevations=np.array([1.0, 5.0, 5.0, 1.0]))
    assert flat_bed(two_channels) is None


def test_all_four_splits_exist_and_do_not_depend_on_order() -> None:
    result = split_watersheds(WATERSHEDS, seed=1)
    assert Counter(result.values()) == {"train": 5, "test": 1, "calibration": 1, "validation": 1}
    assert split_watersheds(reversed(WATERSHEDS), seed=1) == result


def test_too_few_watersheds_is_an_error() -> None:
    with pytest.raises(ValueError, match="too few"):
        split_watersheds(["a", "b", "c"], seed=1)


def test_a_river_in_several_watersheds_goes_to_train() -> None:
    rivers = [make_river(w, w, range(1, 4)) for w in WATERSHEDS]
    for watershed in WATERSHEDS:
        shared = make_river("shared", watershed, range(1, 4))
        shared.watersheds = {watershed, WATERSHEDS[0]} | {WATERSHEDS[1]}
        assert split_rivers([*rivers, shared], seed=1)["shared"] == "train"


def test_shared_ground_is_removed_from_train_not_from_test() -> None:
    test, train = make_river("t", "one", range(1, 4)), make_river("r", "two", range(11, 14))
    train.sections[1] = make_section(99, y=2000.0 + CONFIG.overlap_distance / 2)
    removed: Counter[str] = Counter()
    remove_shared_ground([test, train], {"t": "test", "r": "train"}, removed)
    assert (len(test.sections), len(train.sections)) == (3, 2)


def test_dataset_survives_saving(tmp_path: Path) -> None:
    rivers = [make_river("a", "one", range(1, 4)), make_river("b", "two", range(4, 9))]
    save_dataset(rivers, {"a": "train", "b": "test"}, tmp_path)
    loaded, splits = load_dataset(tmp_path)
    assert splits == {"a": "train", "b": "test"}
    assert [len(r.sections) for r in loaded] == [3, 5]
    for before, after in zip(rivers[1].sections, loaded[1].sections, strict=True):
        assert after.content_key() == before.content_key()
        assert (after.distance, after.banks) == (before.distance, before.banks)


# --- The real split ---


def read_splits() -> list[dict[str, str]]:
    with (ROOT / "data" / "splits.csv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_no_river_is_in_two_splits() -> None:
    rows = read_splits()
    assert len({row["river_id"] for row in rows}) == len(rows)
    assert {row["split"] for row in rows} == {"train", "validation", "calibration", "test"}


@pytest.mark.skipif(
    not (CONFIG.processed_data_dir / "sections.csv").exists(),
    reason="needs the dataset: run scripts/build_dataset.py",
)
def test_real_splits_share_no_section_place_or_watershed() -> None:
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    assert splits == {row["river_id"]: row["split"] for row in read_splits()}
    seen: dict[tuple[str, str], str] = {}
    for river in rivers:
        split = splits[river.river_id]
        keys = [("content", s.content_key()) for s in river.sections]
        keys += [("place", str(s.place_key())) for s in river.sections if s.place_key()]
        if len(river.watersheds) == 1:
            keys.append(("watershed", river.source + next(iter(river.watersheds))))
        for key in keys:
            assert seen.setdefault(key, split) == split
    removed: Counter[str] = Counter()
    remove_shared_ground(rivers, splits, removed)
    assert sum(removed.values()) == 0
