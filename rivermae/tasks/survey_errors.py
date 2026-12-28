"""Find mistakes in surveyed sections. This only flags. It never changes a value.

Two checks, because there are two kinds of mistakes:
- the point check looks for single wrong values, such as a mistyped digit
- the level check looks for whole sections that are too high or too low

Each check gives a suspicion score. An alarm is a score above a limit that is chosen on
validation rivers, so that about 5 of 100 clean sections raise a false alarm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from rivermae.baselines.linear import predict_linear
from rivermae.config import CONFIG
from rivermae.data.clean import River, Section
from rivermae.evaluate.gaps import Gap, centred
from rivermae.evaluate.metrics import elevation_at
from rivermae.model.dataset import SectionTable, window_around
from rivermae.model.mae import RiverMAE
from rivermae.model.tokens import PATCHES, TOKENS, VIEWS, point_offsets, section_numbers
from rivermae.uncertainty.spread import Cases, Spread

FEET_PER_METRE = 1 / 0.3048
MAD_TO_STD = 1.4826  # turns a median absolute deviation into a standard deviation


@dataclass(frozen=True)
class Survey:
    """A section as it was handed in, with its place in the river."""

    river: int
    position: int
    section: Section
    wrong_point: int | None = None  # which value was changed, if a single one
    size: float = 0.0  # metres between the wrong and the right value


# --- Making mistakes. Everything below is SYNTHETIC and used only to test the checks. ---


def surveys_of(rivers: list[River]) -> list[Survey]:
    """Every section with two neighbours, written with 2 decimals like a survey sheet."""
    return [
        Survey(r, i, replace(s, elevations=np.round(s.elevations, 2)))
        for r, river in enumerate(rivers)
        for i, s in enumerate(river.sections)
        if 0 < i < len(river.sections) - 1
    ]


def _change_point(survey: Survey, point: int, value: float) -> Survey:
    levels = survey.section.elevations.copy()
    size = abs(value - levels[point])
    levels[point] = value
    return replace(
        survey, section=replace(survey.section, elevations=levels), wrong_point=point, size=size
    )


def wrong_digit(survey: Survey, rng: np.random.Generator) -> Survey:
    """One digit of one value is replaced by another digit: 123.45 becomes 128.45."""
    point = int(rng.integers(len(survey.section.elevations)))
    text = list(f"{survey.section.elevations[point]:.2f}")
    place = int(rng.choice([i for i, sign in enumerate(text) if sign.isdigit()]))
    text[place] = str(rng.choice([d for d in "0123456789" if d != text[place]]))
    return _change_point(survey, point, float("".join(text)))


def swapped_digits(survey: Survey, rng: np.random.Generator) -> Survey:
    """Two neighbouring digits change places: 123.45 becomes 132.45."""
    for point in rng.permutation(len(survey.section.elevations)):
        text = f"{survey.section.elevations[point]:.2f}"
        digits = [i for i, sign in enumerate(text) if sign.isdigit()]
        pairs = [(a, b) for a, b in zip(digits, digits[1:], strict=False) if text[a] != text[b]]
        if pairs:
            a, b = pairs[rng.integers(len(pairs))]
            swapped = list(text)
            swapped[a], swapped[b] = text[b], text[a]
            return _change_point(survey, int(point), float("".join(swapped)))
    raise ValueError("All values consist of one repeated digit")


def missing_decimal_point(survey: Survey, rng: np.random.Generator) -> Survey:
    """123.45 becomes 12345."""
    point = int(rng.integers(len(survey.section.elevations)))
    return _change_point(survey, point, round(survey.section.elevations[point] * 100))


def level_shift(survey: Survey, rng: np.random.Generator) -> Survey:
    """The whole section is too high or too low, as after a wrong benchmark."""
    shift = float(rng.choice(CONFIG.level_shifts))
    levels = survey.section.elevations + shift * rng.choice([-1, 1])
    return replace(survey, section=replace(survey.section, elevations=levels), size=shift)


def feet_and_metres(survey: Survey, rng: np.random.Generator) -> Survey:
    """The elevations of one section are in the wrong unit. Half the time each way."""
    factor = FEET_PER_METRE if rng.random() < 0.5 else 1 / FEET_PER_METRE
    old = survey.section.elevations
    levels = np.round(old * factor, 2)
    size = float(np.median(np.abs(levels - old)))
    return replace(survey, section=replace(survey.section, elevations=levels), size=size)


POINT_MISTAKES = {
    "wrong digit": wrong_digit,
    "swapped digits": swapped_digits,
    "missing decimal point": missing_decimal_point,
}
LEVEL_MISTAKES = {"level shift": level_shift, "feet and metres": feet_and_metres}


# --- Finding mistakes ---


def robust_z(values: np.ndarray) -> np.ndarray:
    """Distance from the median, in units of the usual distance.

    Mean and standard deviation would not do: one huge mistake would raise both, and
    hide itself.
    """
    centre = np.median(values)
    noise = MAD_TO_STD * np.median(np.abs(values - centre))
    return np.abs(values - centre) / max(noise, CONFIG.min_noise)


def spike_scores(section: Section) -> np.ndarray:
    """Baseline without neighbours: distance from the line between the points beside it."""
    x, z = section.stations, section.elevations
    bend = np.zeros(len(z))
    width = x[2:] - x[:-2]
    share = np.where(width > 0, (x[1:-1] - x[:-2]) / np.where(width > 0, width, 1), 0.5)
    bend[1:-1] = z[1:-1] - (z[:-2] + share * (z[2:] - z[:-2]))
    bend[0], bend[-1] = z[0] - z[1], z[-1] - z[-2]
    return robust_z(bend)


def linear_residuals(survey: Survey, river: River) -> np.ndarray:
    """Measured minus linear interpolation of the two neighbouring sections."""
    sections, i = river.sections, survey.position
    gap = Gap((sections[i - 1],), (sections[i + 1],), (sections[i].distance,))
    guess, shape = predict_linear(gap)[0], centred(survey.section)
    return shape.elevations - np.interp(shape.offsets, guess.offsets, guess.elevations)


@dataclass(frozen=True)
class Expected:
    """What the model expects of each section, at its 64 points. One row per survey."""

    offsets: np.ndarray
    levels: np.ndarray
    scale: np.ndarray  # as in Phase 5: steep rivers and
    disagreement: np.ndarray  # unlike neighbours make larger errors normal


@torch.no_grad()
def expect(
    model: RiverMAE, table: SectionTable, surveys: list[Survey], hide: int | None
) -> Expected:
    """Hide parts of each section in turn and predict them.

    `hide` patches are hidden at once, and the middle one is kept. None hides the whole
    section. The model never sees the part that it is asked about.
    """
    size, turns = model.config.window, PATCHES if hide else 1
    parts = []
    for begin in range(0, len(surveys), 64):
        batch = surveys[begin : begin + 64]
        numbers = [section_numbers(s.section) for s in batch]
        first, count, slots = [], [], []
        for s in batch:
            start, length = window_around(s.position, 1, int(table.counts[s.river]), size)
            first.append(table.first[s.river] + start)
            count.append(length)
            slots.append(s.position - start)
        masks = np.zeros((turns, len(batch), size, TOKENS), dtype=bool)
        rows, slot = np.arange(len(batch)), np.array(slots)
        for turn in range(turns):
            if hide:
                low, high = max(turn - hide // 2, 0), min(turn + hide // 2, PATCHES - 1)
                masks[turn, rows, slot, low : high + 1] = True
            else:
                masks[turn, rows, slot] = True
        windows, _ = table.cut(
            np.tile(first, turns), np.tile(count, turns), masks.reshape(-1, size, TOKENS)
        )
        every, at = np.arange(turns * len(batch)), np.tile(slot, turns)
        # The table holds the clean section. Put the surveyed one, mistake included, there.
        windows.levels[every, at] = torch.from_numpy(np.tile([a for a, _ in numbers], (turns, 1)))
        windows.widths[every, at] = torch.from_numpy(np.tile([b for _, b in numbers], (turns, 1)))
        output, inputs = model(windows)
        levels = output.levels[every, at].reshape(turns, len(batch), PATCHES, -1)
        ground = inputs.ground.flatten(2, 3)[every, at]
        scale = inputs.scale[:, None]
        apart = (ground[..., 0] - ground[..., VIEWS // 2]).abs() * scale
        if hide:
            turn = torch.arange(PATCHES)
            chosen = levels[turn, :, turn].transpose(0, 1).flatten(1)
            offsets = point_offsets(windows.widths[every, at])[: len(batch)]
        else:
            chosen = levels[0].flatten(1)
            offsets = point_offsets(output.widths[every, at])
        parts.append(
            (
                offsets.numpy(),
                chosen.numpy(),
                scale[: len(batch)].expand(-1, 64).numpy(),
                apart[: len(batch)].numpy(),
            )
        )
    return Expected(*(np.concatenate(p) for p in zip(*parts, strict=True)))


def residuals(surveys: list[Survey], expected: Expected) -> list[np.ndarray]:
    """Measured minus expected, at the surveyed points themselves."""
    result = []
    for s, x, z in zip(surveys, expected.offsets, expected.levels, strict=True):
        shape = centred(s.section)
        result.append(shape.elevations - np.interp(shape.offsets, x, z))
    return result


def as_cases(surveys: list[Survey], expected: Expected) -> Cases:
    """The same information in the form of Phase 5, so that its ranges can be reused."""
    shapes = [centred(s.section) for s in surveys]
    places = np.stack(
        [np.linspace(s.offsets[0], s.offsets[-1], CONFIG.score_points) for s in shapes]
    )
    return Cases(
        rivers=np.array([s.river for s in surveys]),
        offsets=expected.offsets,
        levels=expected.levels,
        scale=expected.scale,
        disagreement=expected.disagreement,
        true_offsets=places,
        true_levels=np.stack(
            [elevation_at(s, place) for s, place in zip(shapes, places, strict=True)]
        ),
    )


def range_scores(surveys: list[Survey], expected: Expected, spread: Spread) -> list[np.ndarray]:
    """How far outside the model's range each point lies: error / typical error."""
    sizes = spread(as_cases(surveys, expected))
    return [
        np.abs(r) / np.interp(centred(s.section).offsets, x, size)
        for s, r, x, size in zip(
            surveys, residuals(surveys, expected), expected.offsets, sizes, strict=True
        )
    ]


def level_score(residual: np.ndarray) -> float:
    """Is the whole section off? The usual difference, compared with its scatter."""
    centre = np.median(residual)
    noise = MAD_TO_STD * np.median(np.abs(residual - centre))
    return float(abs(centre) / max(noise, CONFIG.min_noise))


def points_to_mistake(scores: np.ndarray, survey: Survey) -> bool:
    """Does the most suspicious point lead a person to the mistake (or the point beside it)?"""
    assert survey.wrong_point is not None
    return abs(int(np.argmax(scores)) - survey.wrong_point) <= 1


def precision_recall(
    wrong: np.ndarray, found: np.ndarray, clean: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall for every possible limit, with as many clean as wrong sections.

    `wrong` and `clean` are scores of sections, `found` says whether the alarm would point
    to the mistake. An alarm at the wrong place in a wrong section counts as false.
    """
    scores = np.concatenate([wrong, clean])
    right = np.concatenate([found, np.zeros(len(clean), dtype=bool)])
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(right[order])
    last = np.append(np.diff(scores[order]) != 0, True)  # equal scores alarm together
    return (hits / np.arange(1, len(scores) + 1))[last], (hits / len(wrong))[last]


def average_precision(precision: np.ndarray, recall: np.ndarray) -> float:
    """Area under the precision-recall curve. 1 is perfect."""
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))
