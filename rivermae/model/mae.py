"""The masked autoencoder.

The encoder reads only the visible tokens. The decoder gets the encoded tokens back
in their places, with one learned "missing" token everywhere else, and fills those in.
All tokens of a window look at each other directly (full attention): 9 sections with 9
tokens are only 81 tokens, so there is no need to split attention into two directions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rivermae.baselines.pca_gp import PARTS
from rivermae.config import CONFIG, Config
from rivermae.model.tokens import VIEWS, Inputs, Windows, prepare
from rivermae.model.window import PATCHES, POINTS, TOKENS

WAVELENGTHS_KM = torch.logspace(math.log10(0.2), math.log10(50), 12)
TYPICAL_LOG_WIDTH = 4.0  # brings the logarithm of the widths near zero
LOWEST = POINTS // 2  # the two middle points are the lowest place, seen from left and right
MAX_LOG_CHANGE = 3.0  # a width can change by at most a factor of 20


@dataclass
class Output:
    """Predicted sections, for hidden and visible tokens alike."""

    patches: Tensor  # B S P 8, scaled heights
    levels: Tensor  # B S 64, metres
    widths: Tensor  # B S 4, metres
    bed: Tensor  # B S, lowest level in metres


class Position(nn.Module):
    """Where a token is: its place across the section, and its distance along the river."""

    def __init__(self, dim: int) -> None:
        """Waves of many lengths let the model measure both short and long distances."""
        super().__init__()
        self.across = nn.Parameter(torch.randn(TOKENS, dim) * 0.02)
        self.along = nn.Linear(2 * len(WAVELENGTHS_KM), dim)
        self.register_buffer("frequency", 2 * math.pi / WAVELENGTHS_KM, persistent=False)

    def forward(self, place: Tensor) -> Tensor:
        """B S -> B S TOKENS dim."""
        angle = place[..., None] * self.frequency
        along = self.along(torch.cat([angle.sin(), angle.cos()], -1))
        return along[:, :, None] + self.across


def _transformer(dim: int, layers: int, config: Config) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        dim,
        config.heads,
        4 * dim,
        config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, layers, nn.LayerNorm(dim), enable_nested_tensor=False)


class RiverMAE(nn.Module):
    """Encoder for visible tokens, decoder for hidden ones."""

    def __init__(self, config: Config = CONFIG) -> None:
        """All sizes come from the config."""
        super().__init__()
        self.config = config
        self.keep_all_slots = False  # True for the export, which needs fixed sizes
        wide, narrow = config.encoder_dim, config.decoder_dim
        self.read_patch = nn.Linear(config.patch_points, wide)
        # The width token also carries the scale, or the model could not know metres.
        self.read_widths = nn.Linear(PARTS + 1, wide)
        self.encoder_position = Position(wide)
        self.encoder = _transformer(wide, config.encoder_layers, config)
        self.to_decoder = nn.Linear(wide, narrow)
        self.missing = nn.Parameter(torch.randn(narrow) * 0.02)
        self.read_ground = nn.Sequential(
            nn.Linear(config.patch_points * (VIEWS + 2) + 2 * VIEWS + 1, 2 * narrow),
            nn.GELU(),
            nn.Linear(2 * narrow, narrow),
        )
        self.decoder_position = Position(narrow)
        self.decoder = _transformer(narrow, config.decoder_layers, config)
        self.write_patch = nn.Linear(narrow, config.patch_points)
        self.write_widths = nn.Linear(narrow, PARTS)
        self.write_bed = nn.Linear(narrow, 1)
        for head in (self.write_patch, self.write_widths, self.write_bed):
            # Starting at zero means starting exactly at linear interpolation.
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, windows: Windows) -> tuple[Output, Inputs]:
        """Fill in the hidden tokens. Hidden values are deleted in `prepare`."""
        inputs = prepare(windows, self.config.use_distance)
        present = windows.present[..., None].expand_as(windows.hidden)
        encoded = self._encode(inputs, present & ~windows.hidden)
        missing = self.missing.expand_as(encoded)
        if self.config.use_ground_view:
            missing = missing + self._ground_tokens(inputs)
        tokens = torch.where(windows.hidden[..., None], missing, encoded)
        tokens = (tokens + self.decoder_position(inputs.place)).flatten(1, 2)
        tokens = self.decoder(tokens, src_key_padding_mask=~present.flatten(1))
        tokens = tokens.unflatten(1, windows.hidden.shape[1:])
        return self._write(tokens, inputs, windows.hidden.all(-1)), inputs

    def _encode(self, inputs: Inputs, seen: Tensor) -> Tensor:
        """Run the encoder on the visible tokens only, then put them back in place."""
        batch, sections = seen.shape[:2]
        size = inputs.scale.log()[:, None, None].expand(batch, sections, 1)
        widths = self.read_widths(torch.cat([inputs.widths - TYPICAL_LOG_WIDTH, size], -1))
        tokens = torch.cat([self.read_patch(inputs.patches), widths[:, :, None]], 2)
        tokens = (tokens + self.encoder_position(inputs.place)).flatten(1, 2)
        flat = seen.flatten(1)
        # Windows hide different numbers of tokens. Visible ones are moved to the front
        # and cut to the longest, and the attention ignores what is left over.
        slots = torch.arange(flat.shape[1], device=flat.device)
        longest = flat.shape[1] if self.keep_all_slots else int(flat.sum(1).max())
        order = (slots + flat.shape[1] * (~flat)).argsort(dim=1)[:, :longest]
        wide = order[..., None].expand(-1, -1, tokens.shape[-1])
        kept = flat.gather(1, order)
        encoded = self.encoder(tokens.gather(1, wide), src_key_padding_mask=~kept)
        encoded = self.to_decoder(encoded) * kept[..., None]
        full = encoded.new_zeros(batch, flat.shape[1], encoded.shape[-1])
        full = full.scatter(1, order[..., None].expand_as(encoded), encoded)
        return full.unflatten(1, (sections, TOKENS))

    def _ground_tokens(self, inputs: Inputs) -> Tensor:
        """Tell each missing patch what visible neighbours look like at the same spot."""
        offsets = inputs.offsets.unflatten(-1, (PATCHES, -1))
        size = inputs.scale.log()[:, None, None].expand(*inputs.place.shape, 1)
        section = torch.cat([inputs.ground_place, inputs.ground_known.float(), size], -1)
        parts = [
            inputs.ground.flatten(-2),
            inputs.base_patches,
            offsets.sign() * offsets.abs().add(1).log() / 5,
            section[:, :, None].expand(-1, -1, PATCHES, -1),
        ]
        patches = self.read_ground(torch.cat(parts, -1))
        return nn.functional.pad(patches, (0, 0, 0, 1))  # nothing for the width token

    def _write(self, tokens: Tensor, inputs: Inputs, whole: Tensor) -> Output:
        """Numbers of every token, in metres. Usually a correction to linear interpolation."""
        patches = self.write_patch(tokens[:, :, :PATCHES]).float()
        log_widths = self.write_widths(tokens[:, :, PATCHES]).float()
        log_widths = MAX_LOG_CHANGE * torch.tanh(log_widths / MAX_LOG_CHANGE)
        if self.config.predict_correction:
            patches = patches + inputs.base_patches
            log_widths = log_widths + inputs.base_widths
        else:
            log_widths = log_widths + TYPICAL_LOG_WIDTH
        levels = patches.flatten(-2) * inputs.scale[:, None, None] + inputs.line[..., None]
        bed = self.write_bed(tokens[:, :, PATCHES]).float()[..., 0]
        if self.config.predict_correction:
            bed = bed + inputs.base_patches.flatten(-2)[..., LOWEST]
        bed = bed * inputs.scale[:, None] + inputs.line
        if self.config.use_bed_head:
            levels = torch.where(whole[..., None], _put_bed(levels, bed), levels)
        return Output(patches, levels, log_widths.exp(), bed)


def _put_bed(levels: Tensor, bed: Tensor) -> Tensor:
    """Make the given level the lowest one of the section.

    The points alone predict beds that are too high. If the model is unsure where a narrow
    channel lies, the best guess for each point is an average of "channel" and "no channel",
    which fills it up. The error of the points must not pull the bed up again, so no
    gradient flows from here into the bed.
    """
    bed = bed.detach()[..., None]
    middle = torch.arange(levels.shape[-1], device=levels.device)
    middle = (middle == LOWEST - 1) | (middle == LOWEST)
    return torch.where(middle, bed, torch.maximum(levels, bed))
