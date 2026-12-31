"""Exercise the Streamlit app in process, with and without saved study results."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.app import PAGES
from dashboard.data import Study

ROOT = Path(__file__).resolve().parents[1]


def launch() -> AppTest:
    return AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=25).run()


def visit(app: AppTest, section: str) -> None:
    app.sidebar.radio[0].set_value(section).run()
    assert not app.exception, (section, app.exception)
    assert len(app.title) == 1


def test_dashboard_before_study_runs(tmp_path, monkeypatch):
    empty = Study(tmp_path, tmp_path / "results", tmp_path / "processed")
    monkeypatch.setattr(Study, "load", lambda root: empty)
    app = launch()
    for section in PAGES:
        visit(app, section)
        assert app.info, section
        assert not app.metric
        assert not app.get("plotly_chart")


def test_untrusted_trial_cannot_escape_data_directory(tmp_path):
    study = Study(tmp_path, tmp_path / "results", tmp_path / "processed")
    with pytest.raises(ValueError, match="trial identifier"):
        study.trial_dir("../elsewhere")


def test_dashboard_saved_results():
    study = Study.load(ROOT)
    trials = study.table("trials")
    if trials.empty:
        pytest.skip("Run the main study for the real-data dashboard integration test")
    app = launch()
    assert not app.exception
    assert len(app.sidebar.selectbox) == 2
    trial = app.sidebar.selectbox[1].value
    selected = trials.set_index("trial").loc[trial]
    assert selected.split == "test"
    assert app.metric[0].value == f"{selected.mean_gct_ms:.1f} ms"
    has_force = not study.signal(trial, "force").empty
    has_movement = not study.signal(trial, "movement").empty
    for page in PAGES:
        visit(app, page)
        charts = app.get("plotly_chart")
        if page == "Force Plate Analysis" and has_force:
            assert charts and len(app.metric) == 5
            app.toggle[0].set_value(True).run()
            assert not app.exception and not app.metric
        elif page == "Movement Analysis" and has_movement:
            assert charts
            app.main.radio[0].set_value("Right").run()
            assert not app.exception and app.get("plotly_chart")
        elif page == "Algorithm Comparison" and not study.table("events").empty:
            assert charts and app.dataframe
            app.checkbox[0].set_value(True).run()
            assert not app.exception
        elif page == "Neural Network" and not study.table("history").empty:
            assert len(charts) >= 1 + has_movement
        elif page == "Research Experiments":
            for choice in app.main.selectbox[0].options:
                app.main.selectbox[0].set_value(choice).run()
                assert not app.exception, (choice, app.exception)
                assert app.get("plotly_chart") or app.info
            app.main.selectbox[1].set_value("gct_rmse_ms").run()
            assert not app.exception
        elif page == "Statistical Validation" and not study.table("events").empty:
            assert len(charts) >= 3
            assert any("Largest contact error" in item.label for item in app.expander)
            app.main.radio[0].set_value("position").run()
            assert not app.exception and app.dataframe
        elif page == "Export":
            assert app.get("download_button")
    visit(app, "Overview")
    new_runner = trials.loc[trials.split == "train", "participant"].min()
    app.sidebar.selectbox[0].set_value(new_runner).run()
    assert not app.exception
    assert (
        trials.set_index("trial").loc[app.sidebar.selectbox[1].value].participant
        == new_runner
    )
