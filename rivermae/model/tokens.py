"""Turn river sections into numbers for the transformer, and back.

Every section becomes 64 points and 4 widths, exactly as for the PCA baseline: 16
points in each of left overbank, channel left and right of the lowest point, and
right overbank. The channel is much narrower than the overbanks, so its points lie
closer together. Neighbouring points are grouped into patches of 8.

Shapes: B windows, S sections in a window, P patches in a section, 8 points in a patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from rivermae.baselines.pca_gp import PARTS, PLACES, describe
from rivermae.config import CONFIG
from rivermae.data.clean import Section

POINTS = PARTS * CONFIG.gp_points_per_part
PATCHES = POINTS // CONFIG.patch_points
TOKENS = PATCHES + 1  # the last token of a section holds its widths
MIN_SCALE = 0.5  # metres; very flat rivers would otherwise blow up small errors
VIEWS = 6  # neighbours in the ground view: the 3 nearest upstream and 3 downstream


@dataclass
class Windows:
    """A batch of river stretches, in metres. Empty slots fill up short rivers."""

    levels: Tensor  # B S 64, elevation of every point
    widths: Tensor  # B S 4, width of every part
    place: Tensor  # B S, distance along the river
    present: Tensor  # B S, False for empty slots
    hidden: Tensor  # B S TOKENS, True where the model may not look


@dataclass
class Inputs:
    """What the model receives. Computed from visible tokens only."""

    patches: Tensor  # B S P 8, scaled heights, zero where hidden
    widths: Tensor  # B S 4, logarithm, zero where hidden
    place: Tensor  # B S, km from the middle of the window
    base_patches: Tensor  # B S P 8, linear interpolation between visible sections
    base_widths: Tensor  # B S 4, the same, as a logarithm
    line: Tensor  # B S, height of the straight river line, in metres
    scale: Tensor  # B, metres per unit of scaled height
    offsets: Tensor  # B S 64, where the points of `base` lie, metres from the channel centre
    ground: Tensor  # B S P 8 VIEWS, neighbours at the same offsets, minus `base_patches`
    ground_place: Tensor  # B S VIEWS, km to each of these neighbours
    ground_known: Tensor  # B S VIEWS, False if there is no such neighbour


def section_numbers(section: Section) -> tuple[np.ndarray, np.ndarray]:
    """64 elevations and 4 widths, in metres."""
    numbers, bed = describe(section)
    return (numbers[:-PARTS] + bed).astype(np.float32), np.exp(numbers[-PARTS:]).astype(np.float32)


def prepare(windows: Windows, use_distance: bool = True) -> Inputs:
    """Hide, remove the slope, scale, and interpolate. The order matters.

    Hidden numbers are deleted first. Everything after that, such as the slope and the
    scale, can therefore not contain them.
    """
    hidden_patches, hidden_widths = windows.hidden[..., :PATCHES], windows.hidden[..., PATCHES]
    levels = windows.levels.unflatten(-1, (PATCHES, -1))
    levels = levels.masked_fill(hidden_patches[..., None], 0.0)
    widths = windows.widths.masked_fill(hidden_widths[..., None], 1.0)
    place = windows.place if use_distance else _order_as_place(windows.place)

    complete = windows.present & ~windows.hidden.any(-1)  # only these give slope and scale
    line = _river_line(levels.flatten(-2), place, complete)
    heights = (levels - line[..., None, None]) * windows.present[..., None, None]
    weight = complete.float()
    variance = (heights.flatten(-2).square().mean(-1) * weight).sum(-1) / weight.sum(-1)
    scale = variance.sqrt().clamp(min=MIN_SCALE)
    heights = (heights / scale[:, None, None, None]).masked_fill(hidden_patches[..., None], 0.0)

    seen = windows.present[..., None] & ~windows.hidden
    base_patches = _between(heights, place, seen[..., :PATCHES])
    base_widths = _between(widths[:, :, None], place, seen[..., PATCHES:])[:, :, 0]
    offsets = point_offsets(base_widths)
    slots, known = _neighbours(complete)
    ground = _ground_view(heights.flatten(-2), offsets, slots) - base_patches.flatten(-2)[..., None]
    middle = (place * windows.present).sum(-1) / windows.present.sum(-1)
    return Inputs(
        patches=heights,
        widths=widths.log(),
        place=(place - middle[:, None]) / 1000 * windows.present,
        base_patches=base_patches,
        base_widths=base_widths.log(),
        line=line,
        scale=scale,
        offsets=offsets,
        ground=(ground * known[:, :, None]).unflatten(2, (PATCHES, -1)),
        ground_place=(_take(place, slots) - place[..., None]) / 1000 * known,
        ground_known=known,
    )


def _order_as_place(place: Tensor) -> Tensor:
    """Pretend that all sections are 150 m apart, so only their order is known."""
    order = torch.arange(place.shape[1], device=place.device, dtype=place.dtype)
    return (-150.0 * order).expand_as(place)


def _river_line(levels: Tensor, place: Tensor, complete: Tensor) -> Tensor:
    """Straight line through the lowest points of the complete sections (least squares)."""
    weight = complete.float()
    count = weight.sum(-1, keepdim=True)
    bed = levels.min(-1).values * weight
    mean_bed = bed.sum(-1, keepdim=True) / count
    mean_place = (place * weight).sum(-1, keepdim=True) / count
    offset = place - mean_place
    slope = (offset * (bed - mean_bed) * weight).sum(-1, keepdim=True)
    slope = slope / (offset.square() * weight).sum(-1, keepdim=True).clamp(min=1.0)
    return mean_bed + slope * offset


def _between(values: Tensor, place: Tensor, seen: Tensor) -> Tensor:
    """Linear interpolation of every token between the nearest visible sections.

    If a token is visible on one side only, that one is copied. For a visible token,
    the result is the token itself.
    """
    slots = torch.arange(values.shape[1], device=values.device)[None, :, None]
    before = torch.where(seen, slots, -1).cummax(1).values
    far = values.shape[1]
    after = torch.where(seen, slots, far).flip(1).cummin(1).values.flip(1)
    before, after = (
        torch.where(before < 0, after, before),
        torch.where(after == far, before, after),
    )
    # A token that is visible nowhere has no neighbours at all. Slot 0 is then zero.
    before, after = before.clamp(0, far - 1), after.clamp(0, far - 1)
    spread_place = place[..., None].expand_as(seen)
    start, end = spread_place.gather(1, before), spread_place.gather(1, after)
    gap = end - start
    weight = torch.where(gap == 0, 0.0, (spread_place - start) / torch.where(gap == 0, 1.0, gap))
    index = before[..., None].expand_as(values), after[..., None].expand_as(values)
    low, high = values.gather(1, index[0]), values.gather(1, index[1])
    return low + weight[..., None] * (high - low)


def _neighbours(complete: Tensor) -> tuple[Tensor, Tensor]:
    """For every slot, the slots of the 3 nearest complete sections on each side."""
    size = complete.shape[1]
    listed = complete.int().argsort(dim=1, descending=True, stable=True)  # complete ones first
    total = complete.sum(1)[:, None, None]
    before = (complete.cumsum(1) - complete.int())[..., None]
    steps = torch.arange(1, VIEWS // 2 + 1, device=complete.device)
    position = torch.cat([before - steps, before + complete[..., None].int() + steps - 1], -1)
    known = (position >= 0) & (position < total)
    return _take(listed, position.clamp(0, size - 1)), known


def _take(values: Tensor, slots: Tensor) -> Tensor:
    """Look up one value per slot number. B S and B S K -> B S K."""
    return values.gather(1, slots.flatten(1)).view_as(slots)


def _ground_view(heights: Tensor, offsets: Tensor, slots: Tensor) -> Tensor:
    """Height of other sections at the same distance in metres from the channel.

    The points of a section are relative places, such as "halfway up the left overbank".
    In a wide neighbour that is another spot than in a narrow one. This view compares
    equal distances instead. Result: B S 64 K.
    """
    batch, _, views = slots.shape
    rows = torch.arange(batch, device=slots.device)[:, None, None]
    wanted = offsets[:, :, None].expand(-1, -1, views, -1)
    return level_at(offsets[rows, slots], heights[rows, slots], wanted).transpose(2, 3)


def point_offsets(widths: Tensor) -> Tensor:
    """Metres from the channel centre for each of the 64 points."""
    borders = torch.cat([torch.zeros_like(widths[..., :1]), widths.cumsum(-1)], -1)
    borders = borders - (borders[..., 1:2] + borders[..., 3:4]) / 2
    places = torch.as_tensor(PLACES, dtype=widths.dtype, device=widths.device)
    return (borders[..., :-1, None] + places * widths[..., None]).flatten(-2)


def level_at(offsets: Tensor, levels: Tensor, wanted: Tensor) -> Tensor:
    """Elevation at the wanted offsets, like numpy.interp but with gradients."""
    right = torch.searchsorted(offsets.detach().contiguous(), wanted.contiguous())
    right = right.clamp(1, offsets.shape[-1] - 1)
    x0, x1 = offsets.gather(-1, right - 1), offsets.gather(-1, right)
    z0, z1 = levels.gather(-1, right - 1), levels.gather(-1, right)
    weight = ((wanted - x0) / (x1 - x0).clamp(min=1e-6)).clamp(0, 1)
    return z0 + weight * (z1 - z0)
