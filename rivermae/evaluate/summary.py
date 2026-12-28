"""Summarise scores per river, with confidence intervals from a bootstrap over rivers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rivermae.config import CONFIG
from rivermae.data.clean import River
from rivermae.evaluate.gaps import Predictor, make_gaps
from rivermae.evaluate.metrics import score


def evaluate(method: str, predict: Predictor, rivers: list[River]) -> pd.DataFrame:
    """One row of scores for each hidden section and gap length."""
    rows = []
    for length in CONFIG.gap_lengths:
        for river in rivers:
            for gap, hidden in make_gaps(river, length):
                predictions = predict(gap)
                for section, prediction in zip(hidden, predictions, strict=True):
                    rows.append(
                        {
                            "method": method,
                            "gap": length,
                            "river_id": river.river_id,
                            "river_station": section.river_station,
                        }
                        | score(prediction, section)
                    )
    return pd.DataFrame(rows)


def per_river(scores: pd.DataFrame) -> pd.DataFrame:
    """Average the sections of each river first, so long rivers do not dominate."""
    return (
        scores.drop(columns="river_station")
        .groupby(["method", "gap", "river_id"])
        .mean()
        .sort_index()
    )


def bootstrap_rivers(values: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw whole rivers again and again. Returns mean and median of each draw.

    Sections of one river resemble each other. Drawing single sections would
    pretend that we have far more independent evidence than we do.
    """
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(values), size=(CONFIG.bootstrap_draws, len(values)))
    return values[draws].mean(axis=1), np.median(values[draws], axis=1)


def with_intervals(values: np.ndarray, seed: int) -> dict:
    """Mean and median over rivers, each with its 95% confidence interval.

    The mean can be ruled by a few rivers with a tiny flow area, where a small
    error in metres is a huge error in percent. The median shows the usual river.
    """
    means, medians = bootstrap_rivers(values, seed)
    return {
        "mean": float(values.mean()),
        "mean_ci95": [float(v) for v in np.quantile(means, [0.025, 0.975])],
        "median": float(np.median(values)),
        "median_ci95": [float(v) for v in np.quantile(medians, [0.025, 0.975])],
        "rivers": len(values),
    }


def summarise(rivers: pd.DataFrame, seed: int) -> dict:
    """Mean and median over rivers: {gap: {method: {metric: ...}}}."""
    result: dict = {}
    for (method, gap), group in rivers.groupby(level=["method", "gap"]):
        metrics = {}
        for metric in group.columns:
            values = group[metric].dropna().to_numpy()
            if len(values):
                metrics[metric] = with_intervals(values, seed)
        result.setdefault(str(gap), {})[method] = metrics
    return result


def compare(rivers: pd.DataFrame, method: str, reference: str, metric: str, seed: int) -> dict:
    """Difference (method minus reference) on the same rivers, for each gap length.

    Paired: each river is compared with itself, so hard rivers cancel out. If the
    whole interval is below zero, the method is better than the reference.
    """
    result = {}
    for gap in rivers.index.unique("gap"):
        pair = pd.concat(
            [rivers.loc[(name, gap)][metric] for name in (method, reference)], axis=1
        ).dropna()
        difference = (pair.iloc[:, 0] - pair.iloc[:, 1]).to_numpy()
        result[str(gap)] = with_intervals(difference, seed)
    return result
