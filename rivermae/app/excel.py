"""Read surveyed sections from an Excel sheet with one row per point.

Columns: River, Reach, River Station, Station, Elevation. Optional: Left Bank, Right Bank.
The values must be in the units of the geometry file. The multi-row "WRD" layout of the
earlier tool is not supported, because no example of it is available here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
import pandas as pd

NEEDED = ("river", "reach", "river station", "station", "elevation")
BANKS = ("left bank", "right bank")


@dataclass(frozen=True)
class SurveyedSection:
    """One section from the sheet, exactly as written there."""

    river: str
    reach: str
    river_station: str
    stations: np.ndarray
    elevations: np.ndarray
    banks: tuple[float, float] | None


def read_surveys(file: BinaryIO) -> list[SurveyedSection]:
    """Read the first sheet. Points stay in their order, so mistakes in it can be reported."""
    table = pd.read_excel(file)
    table.columns = [str(name).strip().lower().replace("_", " ") for name in table.columns]
    missing = [name for name in NEEDED if name not in table.columns]
    if missing:
        raise ValueError(f"The sheet has no column {', '.join(missing)}")
    table = table.dropna(how="all")
    keys = ["river", "reach", "river station"]
    if table[keys].isna().any().any():
        raise ValueError("River, reach and river station must be filled in every row")
    result = []
    for (river, reach, station), rows in table.groupby(keys, sort=False):
        # Text in a number column becomes NaN here, and the checks report it.
        x, z = (
            pd.to_numeric(rows[name], errors="coerce").to_numpy(float)
            for name in ("station", "elevation")
        )
        result.append(
            SurveyedSection(
                str(river).strip(), str(reach).strip(), _plain(station), x, z, _banks(rows)
            )
        )
    return result


def _plain(station: object) -> str:
    """Excel turns 1200 into 1200.0."""
    text = str(station).strip()
    return text[:-2] if text.endswith(".0") else text


def _banks(rows: pd.DataFrame) -> tuple[float, float] | None:
    """The banks if both are given and the same in all rows. Otherwise unknown."""
    if any(name not in rows.columns for name in BANKS):
        return None
    left, right = (rows[name].dropna().unique() for name in BANKS)
    if len(left) != 1 or len(right) != 1:
        return None
    return float(left[0]), float(right[0])
