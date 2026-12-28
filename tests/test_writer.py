"""Changing geometry files, including the known problems of the old tool.

All river data in these tests is synthetic.
"""

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from rivermae.geometry.parser import Geometry, ManningZone, parse_bytes, parse_file
from rivermae.geometry.validate import check_banks, check_points, check_section
from rivermae.geometry.writer import (
    AmbiguousDistanceError,
    EditError,
    NewSection,
    format_number,
    insert_section,
    replace_section,
    save,
    split_lengths,
)

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_river.g01"
PLACE = ("Test River", "Main")
NEW = NewSection(
    stations=np.array([0.0, 5.0, 5.0, 12.345, 20.0]),  # 5.0 twice: a vertical wall
    elevations=np.array([15.0, 14.0, 4.0, 4.5, 16.0]),
    banks=(5.0, 12.345),
    manning=(ManningZone(0.0, 0.05), ManningZone(5.0, 0.035)),
)


@pytest.fixture
def geometry() -> Geometry:
    return parse_file(FIXTURE)


def insert(geometry: Geometry, station: str, new: NewSection = NEW) -> list[str]:
    return [i.code for i in insert_section(geometry, *PLACE, station, new, "SYNTHETIC new")]


# --- Problem 1: a new section made the river longer ---


def test_inserting_a_section_keeps_the_river_length(geometry: Geometry) -> None:
    insert(geometry, "970")  # 30% of the way from 1000 to 900
    upstream, new = parse_bytes(geometry.to_bytes()).cross_sections()[:2]
    assert new.river_station == "970"
    first, second = upstream.lengths, new.lengths
    assert (first.left, first.channel, first.right) == (27, 30, 33)
    assert (second.left, second.channel, second.right) == (63, 70, 77)


def test_split_lengths_always_add_up_exactly() -> None:
    lengths = ["433", "353.67", "0.1"]
    first, second = split_lengths(lengths, Decimal(1) / Decimal(3))
    assert [a + b for a, b in zip(first, second, strict=True)] == [Decimal(x) for x in lengths]


@pytest.mark.parametrize("station", ["1100", "500", "850", "750"])
def test_unclear_distances_are_refused(geometry: Geometry, station: str) -> None:
    # Beyond the upper end, beyond the lower end, and on each side of the bridge.
    with pytest.raises(AmbiguousDistanceError):
        insert(geometry, station)
    assert geometry.to_bytes() == FIXTURE.read_bytes()


@pytest.mark.parametrize("lengths", [["", "5", "5"], ["5", "0", "5"]])
def test_blank_or_zero_lengths_are_refused(lengths: list[str]) -> None:
    with pytest.raises(AmbiguousDistanceError):
        split_lengths(lengths, Decimal("0.5"))


# --- Problem 2: station order was not checked ---


def test_decreasing_stations_are_refused_not_sorted(geometry: Geometry) -> None:
    wrong = replace(NEW, stations=np.array([0.0, 5.0, 4.0, 12.345, 20.0]))
    with pytest.raises(EditError, match="station order"):
        replace_section(geometry, *PLACE, "1000", wrong)
    assert geometry.to_bytes() == FIXTURE.read_bytes()


def test_equal_stations_are_allowed() -> None:
    assert check_points(np.array([0.0, 5.0, 5.0]), np.array([3.0, 2.0, 1.0])) == []


# --- Problem 3: missing banks were filled in silently ---


def test_missing_banks_are_flagged(geometry: Geometry) -> None:
    section = geometry.cross_sections()[2]
    assert [i.code for i in check_section(section)] == ["bank unknown"]


@pytest.mark.parametrize("edit", ["replace", "insert"])
def test_missing_banks_are_never_written(geometry: Geometry, edit: str) -> None:
    unknown = replace(NEW, banks=None)
    with pytest.raises(EditError, match="bank unknown"):
        if edit == "replace":
            replace_section(geometry, *PLACE, "1000", unknown)
        else:
            insert(geometry, "970", unknown)
    assert geometry.to_bytes() == FIXTURE.read_bytes()


def test_banks_at_both_ends_are_flagged_as_suspicious() -> None:
    assert [i.code for i in check_banks(np.array([0.0, 5.0]), (0.0, 5.0))] == ["bank at ends"]


# --- Problem 4: data that depends on the stations was left behind unnoticed ---


def test_replacing_points_flags_data_that_may_no_longer_fit(geometry: Geometry) -> None:
    issues = replace_section(geometry, *PLACE, "1000", NEW)
    text = " ".join(issue.message for issue in issues)
    assert "#XS Ineff" in text
    assert "XS GIS Cut Line" in text


# --- General behaviour ---


def test_replaced_values_can_be_read_back(geometry: Geometry) -> None:
    replace_section(geometry, *PLACE, "1000", NEW)
    section = parse_bytes(geometry.to_bytes()).cross_sections()[0]
    np.testing.assert_array_equal(section.stations, NEW.stations)
    np.testing.assert_array_equal(section.elevations, NEW.elevations)
    assert section.banks == NEW.banks
    assert section.manning == NEW.manning


@pytest.mark.parametrize(
    "edit",
    [
        lambda g: replace_section(g, *PLACE, "1000", NEW),
        lambda g: insert_section(g, *PLACE, "970", NEW, "SYNTHETIC new"),
    ],
)
def test_edits_change_nothing_after_the_edited_place(
    geometry: Geometry, edit: Callable[[Geometry], object]
) -> None:
    edit(geometry)
    before, after = FIXTURE.read_bytes(), geometry.to_bytes()
    start = before.index(b"Type RM Length L Ch R = 1 ,900")  # includes the bridge
    assert after.endswith(before[start:])
    head = before.index(b"Type RM Length L Ch R = 1 ,1000")
    assert after.startswith(before[:head])
    assert after.count(b"\n") == after.count(b"\r\n")


def test_new_section_does_not_copy_its_neighbour(geometry: Geometry) -> None:
    assert "no cut line" in insert(geometry, "970")
    block = next(b for b in geometry.blocks if ",970 " in b.lines[0])
    assert block.find("#XS Ineff") is None
    assert block.find("XS GIS Cut Line") is None


def test_unusual_spacing_is_flagged() -> None:
    data = FIXTURE.read_bytes().replace(b",90,100,110", b",90,300,110")
    assert "spacing mismatch" in insert(parse_bytes(data), "970")


def test_existing_or_unknown_sections_are_refused(geometry: Geometry) -> None:
    with pytest.raises(EditError, match="already exists"):
        insert(geometry, "900")
    with pytest.raises(EditError, match="Found 0"):
        replace_section(geometry, *PLACE, "123", NEW)
    with pytest.raises(EditError, match="Found 0"):
        replace_section(geometry, *PLACE, "800", NEW)  # this is the bridge


def test_the_original_file_is_never_overwritten(geometry: Geometry, tmp_path: Path) -> None:
    path = tmp_path / "river.g01"
    save(geometry, path)
    with pytest.raises(FileExistsError):
        save(geometry, path)
    assert path.read_bytes() == FIXTURE.read_bytes()


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (453.0, "     453"),
        (0.05, "     .05"),
        (-0.05, "    -.05"),
        (-0.0001, "       0"),
        (12.3456, "  12.346"),
        (10000.25, "10000.25"),
        (100.0, "     100"),
        (12345678.0, "12345678"),
    ],
)
def test_numbers_fill_exactly_eight_characters(value: float, text: str) -> None:
    assert format_number(value) == text


@pytest.mark.parametrize("value", [123456789.0, 1234567.56])
def test_numbers_that_would_lose_precision_are_refused(value: float) -> None:
    with pytest.raises(EditError):
        format_number(value)
