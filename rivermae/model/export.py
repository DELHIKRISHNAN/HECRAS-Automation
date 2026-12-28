"""Export the trained model to ONNX, so that the tool runs without PyTorch."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from rivermae.baselines.pca_gp import PARTS
from rivermae.model.mae import RiverMAE
from rivermae.model.tokens import VIEWS, Windows, point_offsets
from rivermae.model.window import POINTS, TOKENS

INPUTS = ("levels", "widths", "place", "present", "hidden")
OUTPUTS = ("offsets", "elevations", "part_widths", "scale", "disagreement")


class Exportable(nn.Module):
    """Plain tensors in, plain tensors out. The preparation of the numbers is included."""

    def __init__(self, model: RiverMAE) -> None:
        """Uses the weights of the given model."""
        super().__init__()
        self.model = model.eval()
        self.model.keep_all_slots = True

    def forward(
        self, levels: Tensor, widths: Tensor, place: Tensor, present: Tensor, hidden: Tensor
    ) -> tuple[Tensor, ...]:
        """One window. The last two outputs are the clues for the size of the ranges."""
        output, inputs = self.model(Windows(levels, widths, place, present, hidden))
        ground = inputs.ground.flatten(2, 3)
        scale = inputs.scale[:, None, None]
        disagreement = (ground[..., 0] - ground[..., VIEWS // 2]).abs() * scale
        offsets = point_offsets(output.widths)
        return offsets, output.levels, output.widths, inputs.scale, disagreement


def export(model: RiverMAE, path: Path) -> None:
    """Write one file that holds the model and its weights."""
    size = model.config.window
    hidden = torch.zeros(1, size, TOKENS, dtype=torch.bool)
    hidden[:, size // 2] = True
    example = (
        torch.linspace(0, 5, POINTS).expand(1, size, POINTS).clone(),
        torch.full((1, size, PARTS), 20.0),
        torch.arange(size, 0, -1, dtype=torch.float32)[None] * 100,
        torch.ones(1, size, dtype=torch.bool),
        hidden,
    )
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)  # the fast path has no ONNX version
    try:
        torch.onnx.export(
            Exportable(model).eval(),
            example,
            str(path),
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            dynamo=True,
            external_data=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
        model.keep_all_slots = False
