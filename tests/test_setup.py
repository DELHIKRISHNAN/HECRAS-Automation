"""Phase 0 checks: private files stay private, and runs are repeatable."""

import dataclasses
import random
import subprocess

import numpy as np
import pytest

from rivermae.config import CONFIG, ROOT
from rivermae.seeding import seed_everything


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize(
    "path",
    ["private/BRIEF.md", "private/legacy/tool.py", "survey.xlsx", "river.g01", "data/raw/a.zip"],
)
def test_confidential_or_large_paths_are_ignored(path: str) -> None:
    assert git("check-ignore", "--no-index", "-q", path).returncode == 0


@pytest.mark.parametrize("path", ["tests/fixtures/small.g01", "data/MANIFEST.csv", "README.md"])
def test_needed_paths_are_not_ignored(path: str) -> None:
    # Exit code 1 means "not ignored"; 128 would mean that git itself failed.
    assert git("check-ignore", "--no-index", "-q", path).returncode == 1


def test_no_private_file_is_tracked() -> None:
    result = git("ls-files", "private")
    assert result.returncode == 0
    assert result.stdout == ""


def test_git_never_changes_hecras_line_endings() -> None:
    assert git("check-attr", "text", "tests/fixtures/small.g01").stdout.strip().endswith("unset")


def test_config_cannot_be_changed_during_a_run() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONFIG.seed = 1  # type: ignore[misc]


def test_same_seed_gives_same_numbers() -> None:
    def draw(seed: int) -> tuple[float, float, float]:
        rng = seed_everything(seed)
        return rng.random(), random.random(), float(np.random.random())

    assert draw(CONFIG.seed) == draw(CONFIG.seed)
    assert draw(CONFIG.seed) != draw(CONFIG.seed + 1)
