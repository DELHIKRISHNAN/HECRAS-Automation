"""Build the clean dataset, the splits and the data report.

Usage: python scripts/build_dataset.py
"""

import csv
import json
from collections import Counter

from rivermae.config import CONFIG, ROOT
from rivermae.data.clean import (
    River,
    remove_repeats,
    remove_short_rivers,
    rivers_from_model,
)
from rivermae.data.report import describe, example_sections, plot_sections, to_markdown
from rivermae.data.sources import SOURCES, read_models
from rivermae.data.split import remove_shared_ground, split_rivers
from rivermae.data.store import save_dataset


def main() -> None:
    """Run all steps in order. The result depends only on the archives and the config."""
    removed: Counter[str] = Counter()
    rivers: list[River] = []
    for source in SOURCES:
        for model in read_models(source, CONFIG.raw_data_dir):
            rivers += rivers_from_model(model, removed)
    rivers = remove_repeats(rivers, removed)
    rivers = remove_short_rivers(rivers, removed)
    splits = split_rivers(rivers, CONFIG.seed)
    remove_shared_ground(rivers, splits, removed)
    rivers = remove_short_rivers(rivers, removed)
    rivers.sort(key=lambda river: river.river_id)

    save_dataset(rivers, splits, CONFIG.processed_data_dir)
    with (ROOT / "data" / "splits.csv").open("w", newline="\n", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["river_id", "split"])
        writer.writerows((river.river_id, splits[river.river_id]) for river in rivers)

    report = describe(rivers, splits, removed)
    text = json.dumps(report, indent=2) + "\n"
    (CONFIG.results_dir / "phase2_data_report.json").write_text(text, encoding="utf-8")
    (CONFIG.results_dir / "phase2_data_report.md").write_text(to_markdown(report), encoding="utf-8")
    figure = plot_sections(example_sections(rivers, splits, CONFIG.seed))
    figure.savefig(CONFIG.results_dir / "phase2_six_sections.png", dpi=130)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
