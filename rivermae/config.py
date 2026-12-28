"""All project settings, in one place, so that a result can be traced to its settings.

Settings are added in the phase that first uses them.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    """Project settings. Frozen, so no script can change one halfway through a run."""

    seed: int = 42
    raw_data_dir: Path = ROOT / "data" / "raw"
    processed_data_dir: Path = ROOT / "data" / "processed"
    results_dir: Path = ROOT / "results"
    checkpoints_dir: Path = ROOT / "checkpoints"
    private_dir: Path = ROOT / "private"

    # Phase 1: geometry files (values are in the units of the file)
    max_points: int = 500  # HEC-RAS limit per cross-section
    max_decimals: int = 3
    max_rounding_error: float = 0.01  # largest change allowed to fit 8 characters
    spacing_tolerance: float = 0.05  # station gap against channel length

    # Phase 2: dataset
    min_sections_per_river: int = 3  # one to hide, one upstream, one downstream
    test_share: float = 0.15  # shares of watersheds, at least one each
    calibration_share: float = 0.15
    validation_share: float = 0.15
    copied_section_rmse: float = 0.01  # metres; closer to linear than this is suspicious
    overlap_distance: float = 30.0  # metres between sections of different splits

    # Phase 3: evaluation
    gap_lengths: tuple[int, ...] = (1, 2, 3)  # sections hidden in a row
    score_points: int = 200  # evenly spaced places where elevations are compared
    depth_shares: tuple[float, ...] = (0.25, 0.5, 0.75)  # of the depth at overflow
    min_full_depth: float = 0.5  # metres; flatter sections get no area error
    z_90: float = 1.645  # a normal distribution has 90% within +-1.645 std
    bootstrap_draws: int = 2000
    # Chosen on validation rivers, before any test result was seen.
    headline: tuple[tuple[str, str], ...] = (
        ("rmse_m", "mean"),
        ("channel_rmse_m", "mean"),
        ("bed_error_m", "mean"),
        ("area_error_50%", "median"),
        ("conveyance_error_50%", "median"),
    )

    # Phase 3: PCA + Gaussian process
    gp_points_per_part: int = 16
    gp_components: int = 12
    gp_neighbours: int = 8  # visible sections used on each side
    gp_training_rivers: int = 100

    # Phase 4: what the model sees
    window: int = 9  # neighbouring sections looked at together
    patch_points: int = 8  # points per token; a section has 64 points, so 8 patches
    max_hidden_run: int = 3  # whole sections hidden in a row during training
    min_visible_sections: int = 2  # needed to find the slope of the river
    # Chances of the three ways to hide: whole sections, one stretch, random patches.
    mask_chances: tuple[float, float, float] = (0.6, 0.2, 0.2)
    use_distance: bool = True  # False: the model is told only the order of sections
    use_ground_view: bool = True  # show neighbours at equal metres from the channel, too
    use_bed_head: bool = True  # predict the lowest level on its own, not only as a point
    predict_correction: bool = True  # False: predict heights directly, not on top of linear

    # Phase 4: size of the model
    encoder_dim: int = 192
    encoder_layers: int = 4
    decoder_dim: int = 128
    decoder_layers: int = 2
    heads: int = 4
    dropout: float = 0.1

    # Phase 4: training
    batch_size: int = 64
    epochs: int = 15
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    warmup_share: float = 0.05  # of all steps
    patience: int = 5  # epochs without improvement on validation before stopping
    training_share: float = 1.0  # of the training rivers, for the "more data" test

    # Phase 5: uncertainty
    coverage: float = 0.9  # share of the truth that the ranges should contain
    min_spread: float = 0.02  # metres; no elevation is known better than this
    choice_repeats: int = 50  # random halves of the validation rivers

    # Phase 6: survey errors
    false_alarms: float = 0.05  # wanted share of clean sections with an alarm
    level_shifts: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0)  # metres, up or down
    error_sizes: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0)  # metres, borders of the groups
    min_noise: float = 0.05  # metres; stops very smooth sections from raising alarms

    # Phase 7: are the bank stations real?
    level_tolerance_ft: float = 0.1  # between a bank and a computed water level

    # Phase 8: the tool
    gap_factor: float = 1.5  # a gap this much longer than usual may miss a section
    app_model: str = "main_42"


CONFIG = Config()
