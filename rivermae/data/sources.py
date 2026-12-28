"""Find the right geometry file of every river model inside an archive."""

from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FEET_TO_METRES = 0.3048


@dataclass(frozen=True)
class Source:
    """One downloaded archive and what we know about it."""

    name: str
    archive: str  # path below data/raw/
    watershed_level: int  # which folder in the archive names the watershed
    section_origin: str  # "terrain", "surveyed" or "unknown"


SOURCES = (
    # FEMA describes Base Level Engineering as built from ground elevation data.
    Source("ble_12090301", "ble_12090301/12090301_Models.zip", 1, "terrain"),
)


@dataclass(frozen=True)
class ModelFile:
    """The geometry file of one river model."""

    source: str
    watershed: str
    folder: str
    name: str
    data: bytes
    to_metres: float


def read_models(source: Source, raw_dir: Path) -> Iterator[ModelFile]:
    """Yield the geometry that each project really uses.

    Folders also hold old copies and backups. The project file names its current
    plan, and the plan names its geometry, so we follow that chain.
    """
    with zipfile.ZipFile(raw_dir / source.archive) as archive:
        names = set(archive.namelist())
        for project in sorted(n for n in names if n.lower().endswith(".prj")):
            text = archive.read(project).decode("latin-1")
            geometry = current_geometry(project, text, names, archive)
            if geometry is None:
                continue
            path = PurePosixPath(project)
            yield ModelFile(
                source=source.name,
                watershed=path.parts[source.watershed_level],
                folder=str(path.parent),
                name=PurePosixPath(geometry).name,
                data=archive.read(geometry),
                to_metres=unit_factor(text, project),
            )


def current_geometry(
    project: str, text: str, names: set[str], archive: zipfile.ZipFile
) -> str | None:
    """Follow project -> current plan -> geometry. None if a link is missing."""
    base = project[: -len(".prj")]
    plan = re.search(r"^Current Plan=(\w+)", text, re.MULTILINE)
    if plan is None or f"{base}.{plan[1]}" not in names:
        return None
    plan_text = archive.read(f"{base}.{plan[1]}").decode("latin-1")
    geometry = re.search(r"^Geom File=(\w+)", plan_text, re.MULTILINE)
    if geometry is None or f"{base}.{geometry[1]}" not in names:
        return None
    return f"{base}.{geometry[1]}"


def unit_factor(project_text: str, name: str) -> float:
    """Factor from the project's units to metres. Never assumes a unit."""
    if re.search(r"^English Units", project_text, re.MULTILINE):
        return FEET_TO_METRES
    if re.search(r"^SI Units", project_text, re.MULTILINE):
        return 1.0
    raise ValueError(f"{name} does not state its units")
