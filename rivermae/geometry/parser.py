"""Read HEC-RAS geometry files without losing a single byte.

The file is cut into blocks of untouched text lines. Numbers are read from those
lines, but the lines themselves are kept. An edit replaces only its own lines, so
everything we do not understand (bridges, culverts, new keywords) is written back
exactly as it was.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# latin-1 maps each of the 256 byte values to one character and back again, so
# decoding can never fail or change a byte. UTF-8 can do both.
ENCODING = "latin-1"

NODE_KEY = "Type RM Length L Ch R"
BLOCK_STARTS = (NODE_KEY, "River Reach=", "Junct Name=")
CROSS_SECTION_TYPE = 1

FIELD_WIDTH = 8  # stations, elevations, Manning's n
VALUES_PER_ROW = 10  # five station/elevation pairs
MANNING_VALUES_PER_ROW = 9  # three (station, n, variation) triplets
CUT_LINE_FIELD_WIDTH = 16  # map coordinates need more digits
CUT_LINE_VALUES_PER_ROW = 4


class GeometryError(ValueError):
    """The file breaks the format, so reading on would mean guessing."""


@dataclass
class Block:
    """Some consecutive lines of the file, belonging to one river feature."""

    lines: list[str]
    river: str = ""
    reach: str = ""

    @property
    def node_fields(self) -> list[str] | None:
        """Header fields (type, station, three lengths), or None if not a node."""
        if not self.lines[0].startswith(NODE_KEY):
            return None
        return self.lines[0].split("=", 1)[1].rstrip("\r").split(",")

    @property
    def is_cross_section(self) -> bool:
        """True only for normal cross-sections, not bridges or other structures."""
        fields = self.node_fields
        return fields is not None and fields[0].strip() == str(CROSS_SECTION_TYPE)

    def find(self, key: str) -> int | None:
        """Index of the first line starting with key, or None."""
        return next((i for i, line in enumerate(self.lines) if line.startswith(key)), None)


@dataclass(frozen=True)
class ReachLengths:
    """Distances to the next section downstream. None means blank in the file."""

    left: float | None
    channel: float | None
    right: float | None


@dataclass(frozen=True)
class ManningZone:
    """Manning's n, valid from this station to the start of the next zone."""

    start_station: float
    n: float


@dataclass(frozen=True)
class CrossSection:
    """The values of one cross-section, in the units of the file."""

    river: str
    reach: str
    river_station: str
    interpolated: bool
    lengths: ReachLengths
    stations: np.ndarray
    elevations: np.ndarray
    banks: tuple[float, float] | None
    manning: tuple[ManningZone, ...]
    cut_line: np.ndarray | None
    description: str


@dataclass
class Geometry:
    """A whole geometry file, as a list of blocks in their original order."""

    blocks: list[Block]
    source: Path | None = None
    newline: str = "\r\n"

    def to_bytes(self) -> bytes:
        """Join the lines again. Without edits this equals the original file."""
        return "\n".join(line for block in self.blocks for line in block.lines).encode(ENCODING)

    def cross_sections(self) -> list[CrossSection]:
        """Read the values of every normal cross-section."""
        return [read_cross_section(block) for block in self.blocks if block.is_cross_section]


def parse_bytes(data: bytes, source: Path | None = None) -> Geometry:
    """Cut the content of a file into blocks."""
    # Split only on "\n" and leave any "\r" on the line. str.splitlines() would
    # also split on rarer characters that we could not put back.
    lines = data.decode(ENCODING).split("\n")
    blocks = [Block([])]
    river = reach = ""
    for line in lines:
        if line.startswith(BLOCK_STARTS):
            if line.startswith("River Reach="):
                river, reach = _read_river_reach(line)
            blocks.append(Block([], river, reach))
        blocks[-1].lines.append(line)
    newline = "\r\n" if b"\r\n" in data else "\n"
    return Geometry([b for b in blocks if b.lines], source, newline)


def parse_file(path: Path) -> Geometry:
    """Read a geometry file from disk."""
    return parse_bytes(path.read_bytes(), path)


def read_cross_section(block: Block) -> CrossSection:
    """Read the numbers of one cross-section block."""
    fields = block.node_fields
    if fields is None or len(fields) < 5:
        raise GeometryError(f"Unexpected cross-section header: {block.lines[0]!r}")
    raw_station = fields[1].strip()
    points = _read_table(block, "#Sta/Elev=", 2, FIELD_WIDTH, VALUES_PER_ROW)
    zones = _read_table(block, "#Mann=", 3, FIELD_WIDTH, MANNING_VALUES_PER_ROW)
    cut_line = _read_table(
        block, "XS GIS Cut Line=", 2, CUT_LINE_FIELD_WIDTH, CUT_LINE_VALUES_PER_ROW
    )
    if points is None:
        raise GeometryError(f"Section {raw_station} has no #Sta/Elev= block")
    return CrossSection(
        river=block.river,
        reach=block.reach,
        river_station=raw_station.rstrip("*").strip(),
        interpolated=raw_station.endswith("*"),
        lengths=ReachLengths(*(_optional_float(text) for text in fields[2:5])),
        stations=points[:, 0],
        elevations=points[:, 1],
        banks=_read_banks(block),
        manning=tuple(ManningZone(row[0], row[1]) for row in zones) if zones is not None else (),
        cut_line=cut_line,
        description=_read_description(block),
    )


def table_row_count(values: int, per_row: int) -> int:
    """Number of text lines needed for a table with this many values."""
    return -(-values // per_row)


def read_fixed_width(lines: list[str], count: int, width: int, per_row: int) -> list[float]:
    """Read numbers by their position in the line.

    Splitting on spaces would fail, because a number that fills its field touches
    the one before it, for example "10000.2510001.75" is 10000.25 and 10001.75.
    """
    values: list[float] = []
    for line in lines:
        text = line.rstrip("\r")
        for column in range(min(per_row, count - len(values))):
            cell = text[column * width : (column + 1) * width]
            values.append(_number_or_nan(cell))
    if len(values) != count:
        raise GeometryError(f"Expected {count} numbers, found {len(values)}")
    return values


def _read_table(
    block: Block, key: str, columns: int, width: int, per_row: int
) -> np.ndarray | None:
    """Read a block such as '#Sta/Elev= 103' as an array with one row per item."""
    start = block.find(key)
    if start is None:
        return None
    header = block.lines[start].split("=", 1)[1]
    match = re.match(r"\s*(\d+)", header)
    if match is None:
        raise GeometryError(f"No count in {block.lines[start]!r}")
    count = int(match[1]) * columns
    rows = block.lines[start + 1 : start + 1 + table_row_count(count, per_row)]
    return np.array(read_fixed_width(rows, count, width, per_row)).reshape(-1, columns)


def _read_banks(block: Block) -> tuple[float, float] | None:
    """Return the bank stations, or None (bank unknown). Never invents a value."""
    index = block.find("Bank Sta=")
    if index is None:
        return None
    cells = block.lines[index].split("=", 1)[1].split(",")
    left, right = (_optional_float(cell) for cell in (cells + ["", ""])[:2])
    return None if left is None or right is None else (left, right)


def _read_description(block: Block) -> str:
    start, end = block.find("BEGIN DESCRIPTION"), block.find("END DESCRIPTION")
    if start is None or end is None:
        return ""
    return "\n".join(line.rstrip("\r") for line in block.lines[start + 1 : end])


def _read_river_reach(line: str) -> tuple[str, str]:
    river, _, reach = line.split("=", 1)[1].partition(",")
    return river.strip(), reach.strip()


def _number_or_nan(cell: str) -> float:
    """Read one field. A blank becomes NaN, which the checks report.

    HEC-RAS lets people save unfinished sections. Reading a blank as 0 would dig a
    deep hole in the river, and stopping would lose every other section.
    """
    if not cell.strip():
        return float("nan")
    try:
        return float(cell)
    except ValueError:
        raise GeometryError(f"Expected a number, found {cell!r}") from None


def _optional_float(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        raise GeometryError(f"Expected a number or a blank, found {text!r}") from None
