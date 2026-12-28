"""Export the model to ONNX, compare it with PyTorch, and measure its speed.

Usage: python scripts/export_onnx.py

Needs: python -m pip install onnx onnxscript onnxruntime
"""

import json
import os
import platform
import time

import numpy as np
import onnxruntime
import torch

from rivermae.app.predict import Predictor
from rivermae.config import CONFIG
from rivermae.data.store import load_dataset
from rivermae.evaluate.gaps import make_gaps
from rivermae.model.export import export
from rivermae.model.infer import make_predictor
from rivermae.model.train import load_model
from rivermae.uncertainty.spread import Spread, model_cases

SPEED_RUNS = 300


def main() -> None:
    """Every hidden section of the validation rivers goes through both versions."""
    folder = CONFIG.checkpoints_dir / CONFIG.app_model
    model = load_model(folder / "best.pt")
    export(model, folder / "model.onnx")
    calibration = CONFIG.results_dir / "phase5_calibration.json"
    predictor, reference = Predictor(folder / "model.onnx", calibration), make_predictor(model)
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    rivers = [river for river in rivers if splits[river.river_id] == "validation"]

    level, offset, margin, sections, gaps = 0.0, 0.0, 0.0, 0, []
    sizes = json.loads(calibration.read_text(encoding="utf-8"))
    for length in CONFIG.gap_lengths:
        size = sizes[str(length)]
        cases = model_cases(model, rivers, length)
        spread = Spread(tuple(size["profile"]), tuple(size["weights"]))(cases)
        row = 0
        for river in rivers:
            for gap, _ in make_gaps(river, length):
                gaps.append(gap)
                for ours, theirs in zip(predictor(gap), reference(gap), strict=True):
                    a = ours.prediction
                    level = max(level, float(np.abs(a.elevations - theirs.elevations).max()))
                    offset = max(offset, float(np.abs(a.offsets - theirs.offsets).max()))
                    wanted = size["place_factor"] * spread[row]
                    margin = max(margin, float(np.abs(ours.margin - wanted).max()))
                    row += 1
        sections += row

    rng = np.random.default_rng(CONFIG.seed)
    chosen = [gaps[i] for i in rng.choice(len(gaps), SPEED_RUNS, replace=False)]
    speed = {}
    for name, predict in (("onnx", predictor), ("pytorch", reference)):
        predict(chosen[0])  # the first call also loads things
        times = []
        for gap in chosen:
            start = time.perf_counter()
            predict(gap)
            times.append(1000 * (time.perf_counter() - start))
        speed[name] = {
            "median_ms": round(float(np.median(times)), 1),
            "p95_ms": round(float(np.quantile(times, 0.95)), 1),
        }
    result = {
        "compared_sections": sections,
        "largest_difference_m": {"elevation": level, "offset": offset, "range": margin},
        "file_megabytes": round((folder / "model.onnx").stat().st_size / 1e6, 1),
        "time_per_gap": speed,
        "computer": {"system": platform.system(), "processors": os.cpu_count(), "gpu": False},
        "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
    }
    path = CONFIG.results_dir / "phase8_onnx.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
