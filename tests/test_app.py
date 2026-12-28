"""The tool: never touch the original, write only what was accepted. Synthetic river."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rivermae.app.excel import SurveyedSection, read_surveys
from rivermae.app.predict import Suggested
from rivermae.app.project import (
    ACCEPTED,
    GENERATED,
    OPEN,
    REJECTED,
    WARNING,
    Project,
    log_text,
)
from rivermae.config import CONFIG, ROOT
from rivermae.evaluate.gaps import Gap, Prediction
from rivermae.geometry.parser import parse_bytes

FEET = 0.3048
LIMITS = {
    "single values": {"spike": 25.0},
    "level of the section": {"linear": 1.44},
}


def section(station: int, length: str, bed: float, banks: str = "Bank Sta=480,520") -> str:
    """A valley with 41 points in the fixed columns of HEC-RAS."""
    x = np.linspace(300, 700, 41)
    z = bed + np.abs(x - 500) / 10 + 0.05 * np.sin(x)
    cells = [f"{v:8.2f}" for pair in zip(x, z, strict=True) for v in pair]
    rows = ["".join(cells[i : i + 10]) for i in range(0, len(cells), 10)]
    return "\n".join(
        [
            f"Type RM Length L Ch R = 1 ,{station:<8},{length}",
            "#Sta/Elev= 41 ",
            *rows,
            "#Mann= 3 ,-1 , 0 ",
            "     300     .06       0     480     .03       0     520     .08       0",
            *([banks] if banks else []),
            "Exp/Cntr=0.3,0.1",
            "",
        ]
    )


def river_file() -> bytes:
    """Sections every 500 ft, and one gap of 1200 ft between 2700 and 1500."""
    text = "Geom Title=SYNTHETIC\n\nRiver Reach=Test            ,Main            \n\n" + "\n".join(
        [
            section(3700, "490,500,510", 110),
            section(3200, "490,500,510", 108),
            section(2700, "1100,1200,1300", 106),
            section(1500, "490,500,510", 101),
            section(1000, "490,500,510", 99),
            section(500, "0,0,0", 97),
        ]
    )
    return text.replace("\n", "\r\n").encode()


def fake_predict(gap: Gap) -> list[Suggested]:
    """A simple valley instead of the model, so that the test needs no trained weights."""
    up, down = gap.upstream[-1], gap.downstream[0]
    result = []
    for distance in gap.distances:
        share = (distance - down.distance) / (up.distance - down.distance)
        bed = share * up.elevations.min() + (1 - share) * down.elevations.min()
        parts = [(-60, -6), (-6, 0), (0, 6), (6, 60)]
        x = np.concatenate([np.linspace(a, b, CONFIG.gp_points_per_part) for a, b in parts])
        shape = Prediction(x, bed + np.abs(x) / 10, (-6.0, 6.0))
        result.append(Suggested(shape, np.full(len(x), 0.5)))
    return result


@pytest.fixture
def project() -> Project:
    return Project(river_file(), "test.g01", FEET, LIMITS)


def test_nothing_accepted_changes_nothing(project: Project) -> None:
    project.suggest_missing(fake_predict, longest_gap=750)
    assert [s.decision for s in project.generated] == [OPEN]
    data, log = project.result()
    assert data == river_file()
    assert [s["written"] for s in log["suggestions"]] == [False]


def test_an_accepted_section_is_written_and_marked(project: Project) -> None:
    project.suggest_missing(fake_predict, longest_gap=750)
    suggestion = project.generated[0]
    assert suggestion.kind == GENERATED and suggestion.between == ("2700", "1500")
    suggestion.decision = ACCEPTED
    data, log = project.result()
    assert project.data == river_file()  # the original is untouched
    assert project.new_name == "test_rivermae.g01" != project.name

    before = {s.river_station: s for s in parse_bytes(river_file()).cross_sections()}
    after = {s.river_station: s for s in parse_bytes(data).cross_sections()}
    assert list(after) == ["3700", "3200", "2700", "2100", "1500", "1000", "500"]
    new = after["2100"]
    assert WARNING in new.description and "NOT SURVEYED" in new.description
    assert new.banks is not None and set(new.banks) <= set(new.stations)
    assert sum(new.banks) / 2 == pytest.approx(500, abs=0.1)  # the channel of the neighbours
    assert [zone.n for zone in new.manning] == [0.06, 0.03, 0.08]
    for side in ("left", "channel", "right"):
        parts = [getattr(after[s].lengths, side) for s in ("2700", "2100")]
        assert sum(parts) == pytest.approx(getattr(before["2700"].lengths, side))
    for station, old in before.items():
        np.testing.assert_array_equal(old.elevations, after[station].elevations)

    entry = log["suggestions"][0]
    assert entry["decision"] == ACCEPTED and entry["written"]
    assert entry["values_from_the_model"] == ["stations", "elevations", "bank stations"]
    np.testing.assert_allclose(entry["elevations"], new.elevations)
    assert json.loads(log_text(log))["original_sha256"] != log["new_sha256"]


def test_only_accepted_sections_of_a_gap_are_written(project: Project) -> None:
    project.suggest_missing(fake_predict, longest_gap=500)
    assert [s.river_station for s in project.generated] == ["2300", "1900"]
    project.generated[0].decision, project.generated[1].decision = REJECTED, ACCEPTED
    data, log = project.result()
    stations = [s.river_station for s in parse_bytes(data).cross_sections()]
    assert "1900" in stations and "2300" not in stations
    assert [s["decision"] for s in log["suggestions"]] == [REJECTED, ACCEPTED]


def test_a_huge_gap_needs_a_survey(project: Project) -> None:
    refused = project.suggest_missing(fake_predict, longest_gap=200)
    assert [f.kind for f in refused if f.river_station == "2700 to 1500"] == ["gap too long"]


def test_checks_flag_and_never_change(project: Project) -> None:
    assert project.findings() == []
    levels = project.original.cross_sections()[2].elevations.copy()
    assert levels.shape == (41,)
    text = river_file().decode()
    wrong = text.replace(f"{levels[10]:8.2f}", f"{levels[10] + 40:8.2f}", 1)
    broken = Project(wrong.encode(), "test.g01", FEET, LIMITS)
    kinds = {(f.river_station, f.kind) for f in broken.findings()}
    assert any(kind == "suspicious value" for _, kind in kinds)
    assert broken.result()[0] == wrong.encode()


def test_unknown_banks_are_flagged_and_not_guessed() -> None:
    text = river_file().decode().replace("Bank Sta=480,520", "Bank Sta=,", 1)
    project = Project(text.encode(), "test.g01", FEET, LIMITS)
    assert [f.kind for f in project.findings()] == ["bank unknown"]


# --- Surveys from Excel ---


def sheet(rows: list[dict]) -> BytesIO:
    file = BytesIO()
    pd.DataFrame(rows).to_excel(file, index=False)
    file.seek(0)
    return file


def survey_rows(station: object, bed: float, **more: float) -> list[dict]:
    return [
        {"River": "Test", "Reach": "Main", "River Station": station, "Station": x}
        | {"Elevation": bed + abs(x - 500) / 10}
        | more
        for x in np.linspace(300, 700, 41)
    ]


def test_excel_is_read_in_order() -> None:
    rows = survey_rows(3200, 108) + survey_rows(2100, 104, **{"Left Bank": 480, "Right Bank": 520})
    first, second = read_surveys(sheet(rows))
    assert (first.river_station, first.banks) == ("3200", None)
    assert (second.river_station, second.banks) == ("2100", (480, 520))
    assert len(first.stations) == 41
    with pytest.raises(ValueError, match="no column elevation"):
        read_surveys(sheet([{"River": 1, "Reach": 1, "River Station": 1, "Station": 1}]))


def test_a_survey_replaces_or_adds_a_section(project: Project) -> None:
    rows = survey_rows(3200, 108.2) + survey_rows(
        2100, 103.5, **{"Left Bank": 480, "Right Bank": 520}
    )
    assert project.add_surveys(read_surveys(sheet(rows))) == []
    assert [s.is_new_place for s in project.surveys] == [False, True]
    for s in project.surveys:
        s.decision = ACCEPTED
    after = {s.river_station: s for s in parse_bytes(project.result()[0]).cross_sections()}
    assert after["3200"].elevations.min() == pytest.approx(108.2)
    assert "SURVEYED" in after["2100"].description
    assert WARNING not in after["2100"].description
    # The new section closes the gap, so there is nothing left to predict.
    project.suggest_missing(fake_predict, longest_gap=750)
    assert project.generated == []


def test_a_survey_with_a_mistake_is_flagged_before_the_decision(project: Project) -> None:
    rows = survey_rows(3200, 108)
    rows[7]["Elevation"] += 50
    project.add_surveys(read_surveys(sheet(rows)))
    assert "suspicious value" in {f.kind for f in project.surveys[0].findings}
    rows = survey_rows(3200, 108 + 8)
    project.add_surveys(read_surveys(sheet(rows)))
    assert "suspicious level" in {f.kind for f in project.surveys[0].findings}


def test_unusable_surveys_are_refused_with_a_reason(project: Project) -> None:
    x = np.linspace(300, 700, 9)
    bad = [
        SurveyedSection("Test", "Main", "2100", x, x, None),  # new place, no banks
        SurveyedSection("Test", "Main", "3200", x[::-1], x, (480, 520)),  # stations decrease
        SurveyedSection("Other", "Main", "3200", x, x, (480, 520)),
    ]
    reasons = [f.message for f in project.add_surveys(bad)]
    assert project.surveys == [] and len(reasons) == 3
    assert "bank unknown" in reasons[0] and "station order" in reasons[1]


# --- The exported model and the interface ---

MODEL = CONFIG.checkpoints_dir / CONFIG.app_model / "model.onnx"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/export_onnx.py first")


def test_export_gives_the_same_numbers(tmp_path: Path) -> None:
    pytest.importorskip("onnxscript")
    import torch
    from test_baselines import make_river

    from rivermae.app.predict import Predictor
    from rivermae.evaluate.gaps import make_gaps
    from rivermae.model.export import export
    from rivermae.model.infer import make_predictor
    from rivermae.model.mae import RiverMAE

    torch.manual_seed(0)
    model = RiverMAE().eval()
    for head in (model.write_patch, model.write_widths, model.write_bed):
        torch.nn.init.normal_(head.weight, std=0.05)
    export(model, tmp_path / "model.onnx")
    calibration = CONFIG.results_dir / "phase5_calibration.json"
    predictor, reference = Predictor(tmp_path / "model.onnx", calibration), make_predictor(model)
    for count in (3, 6, 14):  # also rivers that are shorter than a window
        for length in (1, 2, 3):
            for gap, _ in make_gaps(make_river("a", count, seed=count), length):
                for a, b in zip(predictor(gap), reference(gap), strict=True):
                    np.testing.assert_allclose(a.prediction.elevations, b.elevations, atol=1e-3)
                    np.testing.assert_allclose(a.prediction.offsets, b.offsets, atol=1e-2)
                    assert (a.margin > 0).all()


@needs_model
def test_the_app_from_upload_to_download() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "rivermae" / "app" / "main.py"), default_timeout=60)
    app.run()
    assert not app.exception
    app.sidebar.file_uploader[0].set_value(("test.g01", river_file(), "text/plain"))
    app.sidebar.radio[0].set_value("Feet")
    app.run()
    assert not app.exception
    next(b for b in app.button if "predict" in b.label).click().run()
    assert not app.exception
    assert any("not measurements" in e.value for e in app.error)
    decision = next(r for r in app.radio if r.label == "Decision")
    decision.set_value(ACCEPTED).run()
    assert not app.exception
    assert any("1 accepted" in m.value for m in app.markdown)
    data, _ = app.session_state["project"].result()
    assert WARNING.encode() in data
