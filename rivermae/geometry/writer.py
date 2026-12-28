"""Change cross-sections and write geometry files.

Every function here refuses to guess. If a value is missing or the right answer
is unclear, it raises an error and leaves the geometry as it was.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from rivermae.config import CONFIG
from rivermae.geometry.parser import (
    CROSS_SECTION_TYPE,
    FIELD_WIDTH,
    MANNING_VALUES_PER_ROW,
    NODE_KEY,
    VALUES_PER_ROW,
    Block,
    Geometry,
    ManningZone,
    table_row_count,
)
from rivermae.geometry.validate import (
    Issue,
    Severity,
    check_banks,
    check_manning,
    check_points,
)

# These use the stations or the position of a section. When the points change,
# they may no longer fit, and only a person can decide what is right.
STATION_DEPENDENT_KEYS = (
    "#XS Ineff",
    "#Block Obstruct",
    "Levee=",
    "Vertical n",
    "XS GIS Cut Line",
)


class EditError(ValueError):
    """The edit was refused because the input is wrong or incomplete."""


class AmbiguousDistanceError(EditError):
    """The reach lengths cannot be split without a decision by the user."""


@dataclass(frozen=True)
class NewSection:
    """The surveyed values to put into the file, in the units of the file."""

    stations: np.ndarray
    elevations: np.ndarray
    banks: tuple[float, float] | None
    manning: tuple[ManningZone, ...]


def save(geometry: Geometry, path: Path) -> None:
    """Write a new file. Mode 'x' fails if it exists, so originals are safe."""
    with path.open("xb") as file:
        file.write(geometry.to_bytes())


def replace_section(
    geometry: Geometry, river: str, reach: str, river_station: str, new: NewSection
) -> list[Issue]:
    """Replace points, banks and Manning's n of a section. Returns points to review."""
    issues = _check_new(new)
    block = geometry.blocks[_find_section(geometry, river, reach, river_station)]
    lines = _replace_table(block.lines, "#Sta/Elev=", 2, VALUES_PER_ROW, _point_lines(new))
    lines = _replace_table(lines, "#Mann=", 3, MANNING_VALUES_PER_ROW, _manning_lines(new))
    lines = _replace_table(lines, "Bank Sta=", 0, 1, [_bank_line(new)])
    issues += [
        Issue("check after edit", f"'{key.rstrip('=')}' was kept, but may not fit the new points")
        for key in STATION_DEPENDENT_KEYS
        if block.find(key) is not None
    ]
    # Assigned last: if anything above fails, the geometry is unchanged.
    block.lines = lines
    return issues


def insert_section(
    geometry: Geometry,
    river: str,
    reach: str,
    river_station: str,
    new: NewSection,
    description: str,
) -> list[Issue]:
    """Add a section between two others, keeping the total river length the same.

    The section is built from the new values only. Copying a neighbour would also
    copy its levees, obstructions and map position, which are wrong here.
    """
    issues = _check_new(new)
    up, down = _neighbours(geometry, river, reach, river_station)
    upstream, downstream = geometry.blocks[up], geometry.blocks[down]
    fraction = _fraction_from_upstream(upstream, downstream, river_station)
    kept, given = split_lengths(_header(upstream)[2:5], fraction)
    issues += _check_spacing(geometry, up, down)

    text = [line for line in description.splitlines() if line.strip()]
    if any(line.startswith("END DESCRIPTION") for line in text):
        raise EditError("The description may not contain 'END DESCRIPTION'")
    expansion = upstream.find("Exp/Cntr=")
    lines = [
        _header_line(f" {CROSS_SECTION_TYPE} ", f"{river_station.strip():<8}", given),
        "BEGIN DESCRIPTION:",
        *text,
        "END DESCRIPTION:",
        *_point_lines(new),
        *_manning_lines(new),
        _bank_line(new),
        "XS Rating Curve= 0 ,0",
        *([upstream.lines[expansion].rstrip("\r")] if expansion is not None else []),
        "",
    ]
    if len(f"{river_station.strip():<8}") > FIELD_WIDTH:
        raise EditError(f"River station {river_station!r} is longer than 8 characters")
    if upstream.find("XS GIS Cut Line") is not None:
        issues.append(Issue("no cut line", "The new section has no position on the map"))

    ending = "\r" if geometry.newline == "\r\n" else ""
    kind, station, *_ = _header(upstream)
    upstream.lines[0] = _header_line(kind, station, kept) + ending
    new_block = Block([line + ending for line in lines], upstream.river, upstream.reach)
    geometry.blocks.insert(down, new_block)
    return issues


def split_lengths(
    lengths: Sequence[str], fraction: Decimal
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """Split left, channel and right lengths into (upstream part, new part).

    The second part is a subtraction, not a second multiplication, so the two
    always add up to exactly the original. Decimal avoids binary rounding.
    """
    if any(not text.strip() for text in lengths):
        raise AmbiguousDistanceError("The upstream section has a blank reach length")
    totals = [Decimal(text.strip()) for text in lengths]
    if any(total <= 0 for total in totals):
        raise AmbiguousDistanceError("The upstream section has a zero or negative reach length")
    first = tuple((total * fraction).quantize(Decimal("0.001")) for total in totals)
    return first, tuple(total - part for total, part in zip(totals, first, strict=True))


def format_number(value: float) -> str:
    """Write a number in exactly 8 characters, with as many decimals as fit."""
    for decimals in range(CONFIG.max_decimals, -1, -1):
        text = f"{value:.{decimals}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        if text.startswith(("0.", "-0.")):
            text = text.replace("0.", ".", 1)  # HEC-RAS itself writes .05, not 0.05
        if text == "-0":
            text = "0"
        if len(text) <= FIELD_WIDTH:
            if abs(float(text) - value) > CONFIG.max_rounding_error:
                break
            return text.rjust(FIELD_WIDTH)
    raise EditError(f"{value} does not fit in {FIELD_WIDTH} characters precisely enough")


def _check_new(new: NewSection) -> list[Issue]:
    """Stop on errors and on unknown banks. Return what still needs a review."""
    issues = [
        *check_points(new.stations, new.elevations),
        *check_banks(new.stations, new.banks),
        *check_manning(new.stations, new.manning),
    ]
    # HEC-RAS needs banks to compute, so writing none or guessed ones is not safe.
    blocking = [i for i in issues if i.severity is Severity.ERROR or i.code == "bank unknown"]
    if blocking:
        raise EditError("; ".join(f"{issue.code}: {issue.message}" for issue in blocking))
    return issues


def _header(block: Block) -> list[str]:
    fields = block.node_fields
    if fields is None or len(fields) != 5:
        raise EditError(f"Unexpected header: {block.lines[0]!r}")
    return fields


def _header_line(kind: str, station: str, lengths: Sequence[Decimal]) -> str:
    return f"{NODE_KEY} ={kind},{station}," + ",".join(_plain(length) for length in lengths)


def _plain(value: Decimal) -> str:
    text = f"{value:f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _station_number(text: str) -> Decimal:
    try:
        number = Decimal(text.strip().rstrip("*").strip())
    except ArithmeticError:
        raise EditError(f"River station {text!r} is not a number") from None
    if not number.is_finite():
        raise EditError(f"River station {text!r} is not a number")
    return number


def _reach_nodes(geometry: Geometry, river: str, reach: str) -> list[int]:
    """Indexes of all nodes (sections and structures) of one reach, in file order."""
    nodes = [
        i
        for i, block in enumerate(geometry.blocks)
        if block.node_fields is not None and (block.river, block.reach) == (river, reach)
    ]
    if not nodes:
        raise EditError(f"River {river!r}, reach {reach!r} is not in the file")
    return nodes


def _find_section(geometry: Geometry, river: str, reach: str, river_station: str) -> int:
    wanted = _station_number(river_station)
    matches = [
        i
        for i in _reach_nodes(geometry, river, reach)
        if geometry.blocks[i].is_cross_section
        and _station_number(_header(geometry.blocks[i])[1]) == wanted
    ]
    if len(matches) != 1:
        raise EditError(f"Found {len(matches)} sections with river station {river_station}")
    return matches[0]


def _neighbours(geometry: Geometry, river: str, reach: str, river_station: str) -> tuple[int, int]:
    """Find the nodes directly upstream and downstream of a new station."""
    nodes = _reach_nodes(geometry, river, reach)
    numbers = [_station_number(_header(geometry.blocks[i])[1]) for i in nodes]
    if not all(a > b for a, b in zip(numbers, numbers[1:], strict=False)):
        raise AmbiguousDistanceError("River stations do not decrease downstream in this reach")
    wanted = _station_number(river_station)
    if wanted in numbers:
        raise EditError(f"River station {river_station} already exists")
    position = sum(number > wanted for number in numbers)
    if position in (0, len(nodes)):
        raise AmbiguousDistanceError("The new section is beyond the end of the reach")
    up, down = nodes[position - 1], nodes[position]
    if not (geometry.blocks[up].is_cross_section and geometry.blocks[down].is_cross_section):
        raise AmbiguousDistanceError("There is a bridge or other structure next to the new section")
    return up, down


def _fraction_from_upstream(upstream: Block, downstream: Block, river_station: str) -> Decimal:
    """How far the new section is along the gap: 0 = at upstream, 1 = at downstream."""
    high, low = (_station_number(_header(block)[1]) for block in (upstream, downstream))
    return (high - _station_number(river_station)) / (high - low)


def _check_spacing(geometry: Geometry, up: int, down: int) -> list[Issue]:
    """Warn if this gap's station difference does not match its channel length.

    Stations may be in feet, miles or any other unit, so the gap is compared with
    the other gaps of the same reach instead of with a fixed number.
    """
    block = geometry.blocks[up]
    nodes = _reach_nodes(geometry, block.river, block.reach)
    ratios = {}
    for a, b in zip(nodes, nodes[1:], strict=False):
        first, second = _header(geometry.blocks[a]), _header(geometry.blocks[b])
        length = first[3].strip()
        if length and Decimal(length) > 0:
            gap = _station_number(first[1]) - _station_number(second[1])
            ratios[(a, b)] = float(gap / Decimal(length))
    typical = float(np.median(list(ratios.values())))
    if abs(ratios[(up, down)] / typical - 1) <= CONFIG.spacing_tolerance:
        return []
    return [Issue("spacing mismatch", "Station difference and channel length do not agree here")]


def _fixed_width_lines(values: Sequence[float], per_row: int) -> list[str]:
    cells = [format_number(float(value)) for value in values]
    return ["".join(cells[i : i + per_row]) for i in range(0, len(cells), per_row)]


def _point_lines(new: NewSection) -> list[str]:
    values = np.column_stack([new.stations, new.elevations]).ravel()
    return [f"#Sta/Elev= {len(new.stations)} ", *_fixed_width_lines(values, VALUES_PER_ROW)]


def _manning_lines(new: NewSection) -> list[str]:
    values = [value for zone in new.manning for value in (zone.start_station, zone.n, 0.0)]
    # "-1 , 0" is what almost all real files use when n changes across the section.
    rows = _fixed_width_lines(values, MANNING_VALUES_PER_ROW)
    return [f"#Mann= {len(new.manning)} ,-1 , 0 ", *rows]


def _bank_line(new: NewSection) -> str:
    assert new.banks is not None  # _check_new has already refused unknown banks
    # Same rounding as the points, so that a bank still lies exactly on its point.
    return "Bank Sta=" + ",".join(format_number(bank).strip() for bank in new.banks)


def _replace_table(
    lines: list[str], key: str, columns: int, per_row: int, new_lines: list[str]
) -> list[str]:
    """Return a copy of the lines with one table replaced and its line ending kept."""
    start = next((i for i, line in enumerate(lines) if line.startswith(key)), None)
    if start is None:
        raise EditError(f"The section has no '{key}' line to replace")
    rows = 0
    if columns:
        count = int(lines[start].split("=", 1)[1].split(",")[0])
        rows = table_row_count(count * columns, per_row)
    ending = "\r" if lines[start].endswith("\r") else ""
    return [
        *lines[:start],
        *(line + ending for line in new_lines),
        *lines[start + 1 + rows :],
    ]
