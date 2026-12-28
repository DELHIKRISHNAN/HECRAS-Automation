"""Reading geometry files. All river data in these tests is synthetic."""

from pathlib import Path

import numpy as np
import pytest

from rivermae.geometry.parser import GeometryError, parse_bytes, parse_file, read_fixed_width
from rivermae.geometry.validate import check_section

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_river.g01"


def test_round_trip_is_identical_byte_for_byte() -> None:
    assert parse_file(FIXTURE).to_bytes() == FIXTURE.read_bytes()


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\n",
        b"no newline at the end",
        b"mixed\r\nline\nendings\r\n",
        b"rare \x0b\x0c\x1c\x85 characters\r\n",
        bytes(range(256)),
    ],
)
def test_round_trip_survives_strange_content(data: bytes) -> None:
    assert parse_bytes(data).to_bytes() == data


def test_only_normal_cross_sections_are_read() -> None:
    sections = parse_file(FIXTURE).cross_sections()
    assert [s.river_station for s in sections] == ["1000", "900", "700", "600.5"]


def test_all_values_of_a_section_are_read() -> None:
    section = parse_file(FIXTURE).cross_sections()[0]
    assert (section.river, section.reach) == ("Test River", "Main")
    assert section.description == "SYNTHETIC upstream section"
    lengths = section.lengths
    assert (lengths.left, lengths.channel, lengths.right) == (90, 100, 110)
    np.testing.assert_array_equal(section.stations, [0, 10, 10, 30, 30, 40])
    np.testing.assert_array_equal(section.elevations, [20, 10, 5, 5, 10, 20])
    assert section.banks == (10, 30)
    assert [(z.start_station, z.n) for z in section.manning] == [(0, 0.06), (10, 0.03), (30, 0.06)]
    assert section.cut_line is not None
    np.testing.assert_array_equal(section.cut_line, [[900, 2000], [1100, 2000]])


def test_numbers_that_touch_are_separated() -> None:
    section = parse_file(FIXTURE).cross_sections()[1]
    np.testing.assert_array_equal(section.stations, [10000.25, 10010.25, 10020.25, 10030.25])
    np.testing.assert_array_equal(section.elevations, [10001.75, 10002.75, 10003.75, 10004.75])


def test_interpolated_sections_are_marked() -> None:
    assert [s.interpolated for s in parse_file(FIXTURE).cross_sections()] == [False] * 3 + [True]


def test_missing_banks_and_cut_line_are_none_not_guessed() -> None:
    section = parse_file(FIXTURE).cross_sections()[2]
    assert section.banks is None
    assert section.cut_line is None


def test_a_blank_number_is_not_read_as_zero() -> None:
    # Found in real files: people save sections before they are finished.
    data = FIXTURE.read_bytes().replace(b"       0       9       5", b"       0               5")
    sections = parse_bytes(data).cross_sections()
    assert len(sections) == 4  # the other sections can still be read
    assert np.isnan(sections[2].elevations[0])
    assert "not a number" in [i.code for i in check_section(sections[2])]


@pytest.mark.parametrize("lines", [[], ["       1     abc"]])
def test_missing_lines_and_broken_numbers_are_an_error(lines: list[str]) -> None:
    with pytest.raises(GeometryError):
        read_fixed_width(lines, count=2, width=8, per_row=10)
