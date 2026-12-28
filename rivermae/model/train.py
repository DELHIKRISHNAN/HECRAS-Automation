"""Train the masked autoencoder, with checkpoints that can resume."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from rivermae.config import CONFIG, Config
from rivermae.data.clean import River
from rivermae.model.dataset import SectionTable, Truth, gap_batches, training_batches
from rivermae.model.mae import Output, RiverMAE
from rivermae.model.tokens import Inputs, Windows, level_at, point_offsets
from rivermae.model.window import PATCHES
from rivermae.seeding import seed_everything

Batch = tuple[Windows, Truth]


def ground_error(output: Output, truth: Truth) -> Tensor:
    """Predicted minus true elevation in metres, at 200 places of every section.

    Heights and widths are judged together here: a right shape with a wrong width puts
    the banks in the wrong place, and that is an error in metres.
    """
    return level_at(point_offsets(output.widths), output.levels, truth.offsets) - truth.levels


def loss_of(output: Output, inputs: Inputs, windows: Windows, truth: Truth) -> Tensor:
    """Error of the hidden parts only, measured in units of each river's own height."""
    hidden, scale = windows.hidden, inputs.scale[:, None, None]
    true_patches = (windows.levels - inputs.line[..., None]) / scale
    patch_error = output.patches - true_patches.unflatten(-1, (PATCHES, -1))
    parts = [_huber(patch_error)[hidden[..., :PATCHES]].mean()]
    if hidden[..., PATCHES].any():
        width_error = output.widths.log() - windows.widths.log()
        parts.append(0.1 * _huber(width_error)[hidden[..., PATCHES]].mean())
    whole = hidden.all(-1)
    if whole.any():
        error = (ground_error(output, truth) / scale)[whole]
        parts.append((error.square().mean(-1) + 1e-6).sqrt().mean())
        true_bed = windows.levels.min(-1).values
        parts.append(0.5 * ((output.bed - true_bed) / inputs.scale[:, None])[whole].abs().mean())
    return torch.stack(parts).sum()


def _huber(error: Tensor) -> Tensor:
    """Squared for small errors, straight for large ones, so outliers do not rule."""
    return nn.functional.huber_loss(error, torch.zeros_like(error), reduction="none")


@torch.no_grad()
def validate(model: RiverMAE, table: SectionTable, config: Config) -> dict[str, float]:
    """RMSE in metres per gap length, averaged per river first. Equals the main metric.

    The error of the lowest level is reported too, but does not choose the best epoch.
    """
    model.eval()
    result, beds = {}, []
    for length in CONFIG.gap_lengths:
        total, count = np.zeros(len(table.counts)), np.zeros(len(table.counts))
        for windows, truth, owner in gap_batches(table, length, config):
            windows, truth = _move(windows, model), _move(truth, model)
            output, _ = model(windows)
            rmse = ground_error(output, truth).square().mean(-1).sqrt()
            whole = windows.hidden.all(-1)
            beds.append((output.levels - windows.levels.min(-1, True).values).min(-1).values[whole])
            np.add.at(total, owner, (rmse * whole).sum(-1).cpu().double().numpy())
            np.add.at(count, owner, whole.sum(-1).cpu().numpy())
        seen = count > 0
        result[str(length)] = float((total[seen] / count[seen]).mean())
    result["mean"] = float(np.mean(list(result.values())))
    result["bed"] = float(torch.cat(beds).abs().mean())
    return result


def _move(data: Windows | Truth, model: nn.Module) -> Windows | Truth:
    device = next(model.parameters()).device
    return type(data)(**{name: value.to(device) for name, value in vars(data).items()})


def make_optimizer(model: nn.Module, config: Config) -> torch.optim.AdamW:
    """AdamW. Biases, norms and position tables are not pulled towards zero."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay}, {"params": rest, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)


def rate_at(step: int, steps: int, config: Config) -> float:
    """Warm-up, then a cosine down to zero. A share of the full learning rate."""
    warmup = max(1, int(config.warmup_share * steps))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def train_step(
    model: RiverMAE, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler, batch: Batch
) -> float:
    """One update of the weights."""
    windows, truth = _move(batch[0], model), _move(batch[1], model)
    device = windows.levels.device.type
    kind = torch.float16 if device == "cuda" else torch.bfloat16
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device, dtype=kind):  # mixed precision
        output, inputs = model(windows)
    loss = loss_of(output, inputs, windows, truth)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def pick_rivers(rivers: list[River], share: float, seed: int) -> list[River]:
    """A random share of the training rivers. Smaller shares are parts of larger ones."""
    order = np.random.default_rng(seed).permutation(len(rivers))
    return [rivers[i] for i in order[: max(1, round(share * len(rivers)))]]


def train(name: str, rivers: list[River], validation: list[River], config: Config) -> RiverMAE:
    """Train one model, continue if a checkpoint exists, and return the best version."""
    rng = seed_everything(config.seed)
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RiverMAE(config).to(device)
    optimizer = make_optimizer(model, config)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    table = SectionTable(pick_rivers(rivers, config.training_share, CONFIG.seed))
    check = SectionTable(validation)
    folder = config.checkpoints_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    epoch, log = 0, [{"epoch": 0, "validation": validate(model, check, config)}]
    if (folder / "last.pt").exists():
        epoch, log = _resume(folder / "last.pt", model, optimizer, scaler, rng, config)
        print(f"{name}: continuing after epoch {epoch}")
    steps_per_epoch = sum(1 for _ in _starts(table, config))
    steps = config.epochs * steps_per_epoch
    while epoch < config.epochs and not _should_stop(log, config):
        started, losses = time.perf_counter(), []
        model.train()
        for i, batch in enumerate(training_batches(table, rng, config)):
            rate = config.learning_rate * rate_at(epoch * steps_per_epoch + i, steps, config)
            for group in optimizer.param_groups:
                group["lr"] = rate
            losses.append(train_step(model, optimizer, scaler, batch))
        epoch += 1
        entry = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation": validate(model, check, config),
            "seconds": round(time.perf_counter() - started, 1),
        }
        log.append(entry)
        scores = " ".join(f"{k}:{v:.4f}" for k, v in entry["validation"].items())
        text = f"{name} epoch {epoch} loss {entry['train_loss']:.5f} validation {scores}"
        print(f"{text} ({entry['seconds']} s)", flush=True)
        if _best(log) is entry:
            save_model(folder / "best.pt", model, log)
        _save_all(folder / "last.pt", model, optimizer, scaler, rng, epoch, log)
    if not (folder / "best.pt").exists():
        save_model(folder / "best.pt", model, log)
    return load_model(folder / "best.pt")


def _starts(table: SectionTable, config: Config) -> Iterator[int]:
    windows = int(np.maximum(1, table.counts - config.window + 1).sum())
    return iter(range(0, windows, config.batch_size))


def _best(log: list[dict]) -> dict:
    return min(log, key=lambda entry: entry["validation"]["mean"])


def _should_stop(log: list[dict], config: Config) -> bool:
    return log[-1]["epoch"] - _best(log)["epoch"] >= config.patience


def _plain(config: Config) -> dict:
    """Settings without paths, so that a checkpoint works on another computer."""
    return {k: v for k, v in asdict(config).items() if not isinstance(v, Path)}


def save_model(path: Path, model: RiverMAE, log: list[dict]) -> None:
    """Weights, settings and training history."""
    content = {"weights": model.state_dict(), "config": json.dumps(_plain(model.config))}
    torch.save(content | {"log": json.dumps(log)}, path)


def load_model(path: Path) -> RiverMAE:
    """Rebuild a model with the settings it was trained with."""
    content = torch.load(path, map_location="cpu", weights_only=True)
    saved = json.loads(content["config"])
    lists = {k: tuple(v) for k, v in saved.items() if k in ("mask_chances", "gap_lengths")}
    known = {k: v for k, v in saved.items() if not isinstance(v, list)}
    model = RiverMAE(Config(**(known | lists)))
    model.load_state_dict(content["weights"])
    return model.eval()


def load_log(path: Path) -> list[dict]:
    """Training history of a saved model."""
    return json.loads(torch.load(path, map_location="cpu", weights_only=True)["log"])


def _save_all(
    path: Path,
    model: RiverMAE,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    epoch: int,
    log: list[dict],
) -> None:
    """Everything needed to continue exactly where training stopped."""
    state = {
        "weights": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "numpy": json.dumps(rng.bit_generator.state),
        "torch": torch.get_rng_state(),
        "config": json.dumps(_plain(model.config)),
        "epoch": epoch,
        "log": json.dumps(log),
    }
    # Written to a second file first: a crash while saving must not destroy the old one.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _resume(
    path: Path,
    model: RiverMAE,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    config: Config,
) -> tuple[int, list[dict]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != json.dumps(_plain(config)):
        raise ValueError(f"{path} was made with other settings. Move it away or rename the run.")
    model.load_state_dict(state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.bit_generator.state = json.loads(state["numpy"])
    torch.set_rng_state(state["torch"])
    return state["epoch"], json.loads(state["log"])
