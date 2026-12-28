"""The user interface. All work is done in `project.py`.

Start: python -m streamlit run rivermae/app/main.py
"""

import json
from io import BytesIO

import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rivermae.app.excel import read_surveys  # noqa: E402
from rivermae.app.predict import Predictor  # noqa: E402
from rivermae.app.project import (  # noqa: E402
    ACCEPTED,
    GENERATED,
    OPEN,
    REJECTED,
    Project,
    Suggestion,
    log_text,
)
from rivermae.config import CONFIG  # noqa: E402
from rivermae.geometry.parser import CrossSection  # noqa: E402

VIOLET, ORANGE, INK, GREY, GRID = "#6c3fc5", "#f47230", "#191919", "#9a9a9a", "#e4e4e4"
MODEL = CONFIG.checkpoints_dir / CONFIG.app_model / "model.onnx"
UNITS = {"Feet": 0.3048, "Metres": 1.0}
CHOICES = {OPEN: "Not decided", ACCEPTED: "Accept", REJECTED: "Reject"}


@st.cache_resource
def load_predictor() -> Predictor:
    """Load the model once, not on every click."""
    return Predictor(MODEL, CONFIG.results_dir / "phase5_calibration.json")


def load_limits() -> dict:
    """Alarm limits, chosen on validation rivers in Phase 6."""
    path = CONFIG.results_dir / "phase6_survey_errors.json"
    return json.loads(path.read_text(encoding="utf-8"))["limits"]


def find(project: Project, river: str, reach: str, station: str | None) -> CrossSection | None:
    """A section of the file as it is now."""
    return next(
        (
            s
            for s in project.current().cross_sections()
            if (s.river, s.reach, s.river_station) == (river, reach, station)
        ),
        None,
    )


def new_axis(unit: str) -> tuple[plt.Figure, plt.Axes]:
    """An empty chart."""
    figure, axis = plt.subplots(figsize=(9, 3.6), layout="constrained")
    axis.set_xlabel(f"Station ({unit.lower()})", fontsize=9)
    axis.set_ylabel(f"Elevation ({unit.lower()})", fontsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.spines[:].set_visible(False)
    axis.tick_params(labelsize=8, length=0)
    return figure, axis


def show(figure: plt.Figure, axis: plt.Axes) -> None:
    """Draw it and free the memory."""
    axis.legend(fontsize=8, frameon=False)
    st.pyplot(figure)
    plt.close(figure)


def plot_suggestion(project: Project, s: Suggestion, unit: str) -> None:
    """The suggested section with its range, its neighbours or the old version."""
    figure, axis = new_axis(unit)
    x, z = s.new.stations, s.new.elevations
    if s.margin is not None:
        axis.fill_between(
            x, z - s.margin, z + s.margin, color=VIOLET, alpha=0.2, linewidth=0, label="90% range"
        )
    for station, line in zip(s.between or (), ("--", ":"), strict=False):
        other = find(project, s.river, s.reach, station)
        if other is not None and other.banks is not None:
            shift = sum(s.new.banks or (0, 0)) / 2 - sum(other.banks) / 2
            axis.plot(
                other.stations + shift,
                other.elevations,
                line,
                color=GREY,
                label=f"Section {station}",
            )
    if not s.is_new_place:
        old = next(
            c
            for c in project.original.cross_sections()
            if (c.river, c.reach) == (s.river, s.reach)
            and float(c.river_station) == float(s.river_station)
        )
        axis.plot(old.stations, old.elevations, color=GREY, label="In the file now")
    label = "Generated, not surveyed" if s.kind == GENERATED else "Survey from Excel"
    axis.plot(x, z, color=VIOLET, linewidth=2, label=label)
    if s.new.banks:
        axis.plot(s.new.banks, np.interp(s.new.banks, x, z), "o", color=ORANGE, label="Banks")
    show(figure, axis)


def decide(project: Project, s: Suggestion, unit: str) -> None:
    """One suggestion: picture, notes, and the choice of the user."""
    st.markdown(f"**{s.kind.capitalize()} {s.river_station}** ({s.river}, {s.reach})")
    plot_suggestion(project, s, unit)
    for finding in s.findings:
        st.warning(f"{finding.kind}: {finding.message}")
    st.caption(" ".join(s.notes))
    options = list(CHOICES)
    choice = st.radio(
        "Decision",
        options,
        index=options.index(s.decision),
        format_func=CHOICES.get,
        key=s.key,
        horizontal=True,
        label_visibility="collapsed",
    )
    if choice != s.decision:
        s.decision = choice
        if s.kind != GENERATED:
            project.generated = []  # they were predicted from the old sections
    st.divider()


def check_tab(project: Project, unit: str) -> None:
    """List of findings, and a picture of the chosen one."""
    findings = project.findings()
    st.write("The checks only flag. They never change a value.")
    if not findings:
        st.success("Nothing suspicious was found. This does not prove that all values are right.")
        return
    names = ("river", "reach", "river_station", "kind", "message")
    st.dataframe([{n: getattr(f, n) for n in names} for f in findings], hide_index=True)
    st.caption(
        "In tests, about 3 to 5 of 100 correct sections were flagged by each check. Single "
        "mistakes below 0.5 m were not found."
    )
    shown = [f for f in findings if f.river_station]
    if not shown:
        return
    f = st.selectbox(
        "Show a section", shown, format_func=lambda f: f"{f.river} {f.river_station}: {f.kind}"
    )
    section = find(project, f.river, f.reach, f.river_station)
    if section is None:
        return
    figure, axis = new_axis(unit)
    axis.plot(section.stations, section.elevations, color=INK, marker=".", label="In the file")
    if f.point is not None:
        point = (section.stations[f.point], section.elevations[f.point])
        axis.plot(*point, "o", color=ORANGE, markersize=9, label="Suspicious value")
    show(figure, axis)


def missing_tab(project: Project, unit: str) -> None:
    """Predict missing sections and let the user decide."""
    lengths = [s.lengths.channel for s in project.current().cross_sections() if s.lengths.channel]
    if not lengths:
        st.info("The file has no channel lengths, so gaps cannot be found.")
        return
    usual = float(np.median(lengths))
    st.write(f"The usual distance between sections is {usual:.0f} {unit.lower()}.")
    longest = st.number_input(
        "Suggest a section where the distance is longer than",
        min_value=1.0,
        value=float(round(CONFIG.gap_factor * usual)),
    )
    if st.button("Find gaps and predict", type="primary"):
        st.session_state.refused = project.suggest_missing(load_predictor(), longest)
        st.session_state.searched = True
    for finding in st.session_state.get("refused", []):
        st.warning(f"{finding.river} {finding.river_station}: {finding.message}")
    if st.session_state.get("searched") and not project.generated:
        st.info("There are no suggestions at the moment.")
    if project.generated:
        st.error(
            "These sections are predictions, not measurements. They do not replace a survey. "
            "The model was tested on one region in Texas, with channels made by software."
        )
    for suggestion in project.generated:
        decide(project, suggestion, unit)


def save_tab(project: Project) -> None:
    """Write the new file and the log."""
    everything = [*project.surveys, *project.generated]
    accepted = [s for s in everything if s.decision == ACCEPTED]
    waiting = [s for s in everything if s.decision == OPEN]
    st.write(f"{len(accepted)} accepted, {len(waiting)} not decided, {len(everything)} in total.")
    if waiting:
        st.warning("Suggestions without a decision are not written.")
    if not accepted:
        st.info("Accept at least one suggestion to write a new file.")
        return
    data, log = project.result()
    st.write(f"The original file stays as it is. The new file is called **{project.new_name}**.")
    st.download_button("Download the new geometry file", data, project.new_name, type="primary")
    st.download_button("Download the log", log_text(log), f"{project.new_name}.log.json")


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="RiverMAE", layout="wide")
    st.title("RiverMAE")
    st.caption("Check a HEC-RAS geometry file and suggest missing cross-sections.")
    with st.sidebar:
        file = st.file_uploader("Geometry file", type=[f"g{i:02d}" for i in range(1, 100)])
        unit = st.radio("Units of the file", list(UNITS), index=None, horizontal=True)
        sheet = st.file_uploader("Survey from Excel (optional)", type=["xlsx"])
        st.caption("Files stay on this computer.")
    if not MODEL.exists():
        st.error("The model is missing. Run scripts/export_onnx.py first.")
        return
    if file is None or unit is None:
        st.info("Choose a geometry file and its units on the left.")
        return
    opened = (file.file_id, unit, sheet.file_id if sheet else None)
    if st.session_state.get("opened") != opened:
        for name in ("project", "refused", "searched", "unusable"):
            st.session_state.pop(name, None)
        try:
            project = Project(file.getvalue(), file.name, UNITS[unit], load_limits())
            unusable = project.add_surveys(read_surveys(BytesIO(sheet.getvalue()))) if sheet else []
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state.update(project=project, unusable=unusable, opened=opened)
    project = st.session_state.project
    tabs = st.tabs(["1. Check", "2. Surveys", "3. Missing sections", "4. Save"])
    with tabs[0]:
        check_tab(project, unit)
    with tabs[1]:
        for finding in st.session_state.unusable:
            st.warning(f"{finding.river} {finding.river_station}: {finding.message}")
        if not project.surveys:
            st.info("No surveys. The sheet needs one row per point. See the README.")
        for suggestion in project.surveys:
            decide(project, suggestion, unit)
    with tabs[2]:
        missing_tab(project, unit)
    with tabs[3]:
        save_tab(project)


if __name__ == "__main__":
    main()
