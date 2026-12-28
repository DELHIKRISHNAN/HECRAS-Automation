"""Save the clean dataset and load it again."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivermae.data.clean import River, Section

ARRAYS = ("points", "manning", "cut_line")


def save_dataset(rivers: list[River], splits: dict[str, str], folder: Path) -> None:
    """Write one row per section, plus its arrays joined end to end.

    Sections have different numbers of points, so the table stores how many
    values belong to each section.
    """
    rows = []
    arrays: dict[str, list[np.ndarray]] = {name: [] for name in ARRAYS}
    for river in rivers:
        for section in river.sections:
            assert section.banks is not None
            points = np.column_stack([section.stations, section.elevations])
            cut_line = section.cut_line if section.cut_line is not None else np.empty((0, 2))
            values = {"points": points, "manning": section.manning, "cut_line": cut_line}
            for name in ARRAYS:
                arrays[name].append(values[name])
            rows.append(
                {
                    "river_id": river.river_id,
                    "river_name": river.name,
                    "source": river.source,
                    "watersheds": "|".join(sorted(river.watersheds)),
                    "map_to_metres": river.map_to_metres,
                    "split": splits[river.river_id],
                    "river_station": section.river_station,
                    "distance_m": section.distance,
                    "left_bank_m": section.banks[0],
                    "right_bank_m": section.banks[1],
                    "description": section.description,
                }
                | {f"n_{name}": len(values[name]) for name in ARRAYS}
            )
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "sections.csv", index=False)
    np.savez_compressed(
        folder / "arrays.npz", **{name: np.concatenate(parts) for name, parts in arrays.items()}
    )


def load_dataset(folder: Path) -> tuple[list[River], dict[str, str]]:
    """Read the dataset back as rivers and their splits."""
    text = {"river_station": str, "description": str, "river_name": str}
    table = pd.read_csv(folder / "sections.csv", dtype=text, keep_default_na=False)
    with np.load(folder / "arrays.npz") as saved:
        parts = {name: np.split(saved[name], np.cumsum(table[f"n_{name}"])[:-1]) for name in ARRAYS}
    rivers: dict[str, River] = {}
    splits: dict[str, str] = {}
    for i, row in enumerate(table.itertuples(index=False)):
        if row.river_id not in rivers:
            watersheds = set(row.watersheds.split("|"))
            rivers[row.river_id] = River(
                row.river_id, row.river_name, row.source, watersheds, row.map_to_metres
            )
            splits[row.river_id] = row.split
        points, cut_line = parts["points"][i], parts["cut_line"][i]
        rivers[row.river_id].sections.append(
            Section(
                river_station=row.river_station,
                distance=row.distance_m,
                stations=points[:, 0],
                elevations=points[:, 1],
                banks=(row.left_bank_m, row.right_bank_m),
                manning=parts["manning"][i],
                cut_line=cut_line if len(cut_line) else None,
                description=row.description,
            )
        )
    return list(rivers.values()), splits
