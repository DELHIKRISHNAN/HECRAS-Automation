"""Run the exported model with ONNX Runtime, on the processor and without PyTorch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime

from rivermae.config import CONFIG
from rivermae.evaluate.gaps import Gap, Prediction
from rivermae.model.window import window_arrays
from rivermae.uncertainty.conformal import typical_error


@dataclass(frozen=True)
class Suggested:
    """A predicted section with its 90% range. All lengths are in metres."""

    prediction: Prediction
    margin: np.ndarray  # half the width of the range, at each point


class Predictor:
    """The model and the numbers that turn its clues into ranges."""

    def __init__(self, model: Path, calibration: Path) -> None:
        """Read both files once."""
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.calibration = json.loads(calibration.read_text(encoding="utf-8"))

    def __call__(self, gap: Gap) -> list[Suggested]:
        """Predict 1 to 3 missing sections between their neighbours."""
        arrays, hidden = window_arrays(gap, CONFIG.window)
        offsets, levels, widths, scale, disagreement = self.session.run(None, arrays)
        # Longer gaps are harder, and have their own calibration.
        sizes = self.calibration[str(len(gap.distances))]
        rows = range(hidden.start, hidden.stop)
        result = []
        for row in rows:
            error = typical_error(
                sizes["profile"],
                sizes["weights"],
                np.full(offsets.shape[-1], scale[0]),
                disagreement[0, row],
            )
            half = float(widths[0, row, 1] + widths[0, row, 2]) / 2
            x = np.maximum.accumulate(offsets[0, row].astype(np.float64))
            z = levels[0, row].astype(np.float64)
            result.append(Suggested(Prediction(x, z, (-half, half)), sizes["place_factor"] * error))
        return result
