"""Train the transformer.

Usage: python scripts/train_mae.py overfit      can it learn 20 sections by heart?
       python scripts/train_mae.py main         the model that is compared with the baselines
       python scripts/train_mae.py main 43      the same with another seed
       python scripts/train_mae.py ablations    the same model with one thing removed each time

Finished models are skipped. A stopped run continues from its last epoch when the same
command is started again.
"""

import json
import sys
from dataclasses import replace

import numpy as np
import torch

from rivermae.config import CONFIG, Config
from rivermae.data.clean import River
from rivermae.data.store import load_dataset
from rivermae.model.dataset import SectionTable, gap_batches
from rivermae.model.mae import RiverMAE
from rivermae.model.train import ground_error, load_log, loss_of, train
from rivermae.seeding import seed_everything

ABLATIONS = {
    "whole_sections_only": {"mask_chances": (1.0, 0.0, 0.0)},
    "no_distance": {"use_distance": False},
    "rivers_50": {"training_share": 0.5},
    "rivers_25": {"training_share": 0.25},
    "no_ground_view": {"use_ground_view": False},
}
OVERFIT_SECTIONS, OVERFIT_STEPS = 20, 600


def overfit(rivers: list[River]) -> None:
    """A model that cannot learn 20 sections by heart has a bug."""
    seed_everything(CONFIG.seed)
    torch.manual_seed(CONFIG.seed)
    river = next(river for river in rivers if len(river.sections) == OVERFIT_SECTIONS + 2)
    windows, truth, _ = next(gap_batches(SectionTable([river]), 1, CONFIG))
    model = RiverMAE(replace(CONFIG, dropout=0.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    whole, history = windows.hidden.all(-1), {}
    for step in range(OVERFIT_STEPS + 1):
        output, inputs = model(windows)
        if step % 100 == 0:
            rmse = ground_error(output, truth)[whole].detach().square().mean(-1).sqrt().mean()
            history[step] = round(float(rmse), 4)
            print(f"step {step}: {history[step]} m", flush=True)
        optimizer.zero_grad()
        loss_of(output, inputs, windows, truth).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    result = {"sections": int(whole.sum()), "mean_rmse_m_by_step": history}
    path = CONFIG.results_dir / "phase4_overfit.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def run(name: str, train_rivers: list[River], validation: list[River], config: Config) -> None:
    """Train one model and keep its history as a small file in results/."""
    path = CONFIG.results_dir / f"phase4_training_{name}.json"
    if path.exists() and (config.checkpoints_dir / name / "best.pt").exists():
        print(f"{name} is already trained. Delete {path.name} to train it again.")
        return
    model = train(name, train_rivers, validation, config)
    # The history of all epochs is in last.pt. best.pt stops at the best epoch.
    log = load_log(config.checkpoints_dir / name / "last.pt")
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": min(log, key=lambda e: e["validation"]["mean"])["epoch"],
        "epochs": log,
    }
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main(what: str, seed: int) -> None:
    """Only training and validation rivers are used here, never test rivers."""
    rivers, splits = load_dataset(CONFIG.processed_data_dir)
    train_rivers = [river for river in rivers if splits[river.river_id] == "train"]
    validation = [river for river in rivers if splits[river.river_id] == "validation"]
    print(f"Threads {torch.get_num_threads()}, GPU: {torch.cuda.is_available()}")
    if what == "overfit":
        overfit(train_rivers)
    elif what == "main":
        run(f"main_{seed}", train_rivers, validation, replace(CONFIG, seed=seed))
    else:
        for name, change in ABLATIONS.items():
            run(name, train_rivers, validation, replace(CONFIG, seed=seed, **change))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("overfit", "main", "ablations"):
        sys.exit(__doc__)
    np.seterr(all="raise", under="ignore")
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else CONFIG.seed)
