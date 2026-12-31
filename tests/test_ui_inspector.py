"""Exercise the inspector's read-only adapter separately from the browser."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from dashboard import inspector
from dashboard.data import Study

TRIAL = "RBDS003runT25"
OTHER = "RBDS006runT25"


def _steps(count):
    strike = np.arange(count) / 2 + 0.125
    return pd.DataFrame(
        {
            "strike": strike,
            "toe_off": strike + 0.25,
            "side": np.where(np.arange(count) % 2, "R", "L"),
            "gct_ms": 250.0,
            "flight_ms": np.nan,
            "step_ms": 500.0,
            "stride_ms": np.nan,
            "peak_n": 1234.56789,
            "impulse_ns": 229.566,
        },
        index=np.arange(count) * 2 + 101,
    )


def _force(count=1):
    time = np.arange(4 * count + 1) / 8
    return pd.DataFrame({"time": time, "force_n": time * 2, "raw_n": time * 3})


def _events(steps, trial=TRIAL):
    return pd.DataFrame(
        {
            "trial": trial,
            "method": "network",
            "status": "matched",
            "ref_strike": steps.strike,
            "ref_toe_off": steps.toe_off,
            "ref_gct_ms": steps.gct_ms,
            "pred_gct_ms": steps.gct_ms,
            "gct_error_ms": 0.0,
        }
    )


@pytest.mark.parametrize("count", [0, 1, 5000])
def test_chronological_identity_survives_independent_event_order(count):
    steps = _steps(count)
    events = _events(steps).iloc[::-1]
    original = steps.copy()
    rows = inspector.step_rows(steps, events, TRIAL)
    pd.testing.assert_frame_equal(steps, original)
    assert len(rows) == count
    assert [item["number"] for item in rows] == list(range(1, count + 1))
    np.testing.assert_array_equal([item["strike"] for item in rows], steps.strike)
    np.testing.assert_array_equal([item["toe_off"] for item in rows], steps.toe_off)
    assert all(item["matches"]["network"]["error"] == 0 for item in rows)
    assert all(item["flight_ms"] is None for item in rows)
    json.dumps(rows, allow_nan=False)
    if count:
        force = _force(count)
        state = {"trial": TRIAL, "row": count - 1, "start": 0, "end": count / 2}
        selected = inspector.accepted_selection(state, TRIAL, steps, force)
        assert selected == {
            **state,
            "strike": steps.iloc[-1].strike,
            "toe_off": steps.iloc[-1].toe_off,
        }


def test_matches_use_exact_trial_and_strike_with_no_nearest_time_fallback():
    steps = _steps(2)
    first = _events(steps).iloc[:1]
    events = pd.concat(
        [
            first.assign(pred_gct_ms=242.875, gct_error_ms=-7.125),
            first.assign(
                method="position",
                status="missed",
                pred_gct_ms=np.nan,
                gct_error_ms=np.nan,
            ),
            first.assign(method="rules", ref_strike=np.nextafter(0.125, 1.0)),
            first.assign(trial=OTHER, pred_gct_ms=271.125, gct_error_ms=21.125),
            first.assign(
                status="false",
                ref_strike=np.nan,
                ref_toe_off=np.nan,
                ref_gct_ms=np.nan,
                gct_error_ms=np.nan,
            ),
        ],
        ignore_index=True,
    )
    saved = events.copy()
    row, unscored = inspector.step_rows(steps, events, TRIAL)
    pd.testing.assert_frame_equal(events, saved)
    assert row["matches"] == {
        "network": {"status": "matched", "duration": 242.875, "error": -7.125},
        "position": {"status": "missed", "duration": None, "error": None},
    }
    assert unscored["matches"] == {}


@pytest.mark.parametrize(
    "invalid",
    [
        {"trial": OTHER},
        {"row": -1},
        {"row": 2},
        {"row": 1.0},
        {"row": True},
        {"start": False},
        {"end": True},
        {"start": "0"},
        {"start": None},
        {"end": np.nan},
        {"start": -np.inf},
        {"end": np.inf},
        {"end": 10**100},
        {"start": -0.001},
        {"end": 1.001},
        {"start": 0.5, "end": 0.5},
        {"start": 0.75, "end": 0.25},
    ],
)
def test_invalid_selection_is_rejected_without_indexing_a_step(invalid):
    state = {"trial": TRIAL, "row": 0, "start": 0.0, "end": 1.0, **invalid}
    assert inspector.accepted_selection(state, TRIAL, _steps(2), _force(2)) is None


def test_absent_or_malformed_selection_and_missing_recordings():
    force, steps = _force(), _steps(1)
    for state in [None, {}, "invalid", [1], {"trial": TRIAL}]:
        assert inspector.accepted_selection(state, TRIAL, steps, force) is None
    valid = {"trial": TRIAL, "row": 0, "start": 0, "end": 0.5}
    assert inspector.accepted_selection(valid, TRIAL, _steps(0), force) is None
    assert inspector.accepted_selection(valid, TRIAL, steps, pd.DataFrame()) is None


@pytest.fixture
def viewer(monkeypatch):
    """Intercept the final component boundary without starting a Streamlit runtime."""

    class Session(dict):
        __setattr__ = dict.__setitem__

    study = Mock(spec=Study)
    force, steps = _force(), _steps(1)
    signals = {"force": force, "steps": steps}
    study.signal.side_effect = lambda trial, kind: signals[kind]
    study.table.return_value = _events(steps)
    trial = pd.Series({"trial": TRIAL, "split": "test", "threshold_n": 20.0})
    messages = []
    state = Session()
    mount = Mock()
    monkeypatch.setattr(inspector, "_mount", mount)
    monkeypatch.setattr(
        inspector, "st", SimpleNamespace(info=messages.append, session_state=state)
    )
    return SimpleNamespace(
        study=study,
        signals=signals,
        trial=trial,
        state=state,
        messages=messages,
        mount=mount,
        render=lambda: inspector.render(study, trial),
    )


@pytest.mark.parametrize("samples", [0, 1])
def test_unusable_force_trace_never_mounts_a_stale_plot(viewer, samples):
    viewer.signals["force"] = _force().iloc[:samples]
    viewer.render()
    assert viewer.messages
    viewer.mount.assert_not_called()


def test_no_detected_steps_keeps_the_saved_signal_and_discards_old_focus(viewer):
    viewer.signals["steps"] = pd.DataFrame()
    viewer.state["gait_focus"] = {"trial": TRIAL, "row": 0, "start": 0, "end": 0.5}
    viewer.render()
    assert viewer.messages
    payload = viewer.mount.call_args.args[0]
    assert payload["focus"] is None
    assert payload["steps"] == []
    np.testing.assert_array_equal(payload["force"], viewer.signals["force"].force_n)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_other_trials_and_splits_never_supply_predictions_or_selection(viewer, split):
    viewer.trial["split"] = split
    viewer.study.table.return_value = _events(viewer.signals["steps"], OTHER)
    viewer.state["gait_focus"] = {"trial": OTHER, "row": 0, "start": 0, "end": 0.5}
    viewer.render()
    payload = viewer.mount.call_args.args[0]
    assert payload["focus"] == viewer.state["gait_focus"]
    assert payload["focus"]["trial"] == TRIAL
    assert payload["focus"]["row"] == 0
    assert payload["focus"]["strike"] == viewer.signals["steps"].iloc[0].strike
    assert not payload["isTest"]
    assert payload["steps"][0]["matches"] == {}
    if split != "test":
        viewer.study.table.assert_not_called()


def test_first_focus_and_explicit_zoom_are_kept_within_the_current_trial(viewer):
    viewer.signals.update(steps=_steps(9), force=_force(9))
    viewer.study.table.return_value = pd.DataFrame()
    viewer.render()
    first = viewer.mount.call_args.args[0]
    assert not first["isTest"]
    focus = first["focus"]
    assert focus == viewer.state["gait_focus"]
    assert focus["start"] <= focus["strike"] < focus["toe_off"] <= focus["end"]
    viewer.state["gait_focus"] = {"trial": TRIAL, "row": 6, "start": 3, "end": 4}
    viewer.render()
    selected = viewer.mount.call_args.args[0]["focus"]
    assert selected == {
        "trial": TRIAL,
        "row": 6,
        "start": 3,
        "end": 4,
        "strike": 3.125,
        "toe_off": 3.375,
    }


def test_component_preserves_extreme_finite_values_and_missing_fields(viewer):
    signal = viewer.signals["force"]
    signal["force_n"] = [0.0, 1e-10, 1e12, 123.123456789, -0.12345]
    viewer.signals["steps"].loc[101, "peak_n"] = 1e12
    viewer.state["method"] = "rules"
    viewer.render()
    payload = viewer.mount.call_args.args[0]
    exported = json.loads(json.dumps(payload, allow_nan=False))
    assert exported["method"] == "rules"
    assert exported["isTest"]
    assert exported["time"] == signal.time.tolist()
    assert exported["force"] == signal.force_n.tolist()
    assert exported["raw"] == signal.raw_n.tolist()
    assert exported["steps"][0]["peak_n"] == 1e12
    assert exported["steps"][0]["flight_ms"] is None
    assert exported["steps"][0]["matches"]["network"]["error"] == 0.0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_force_fails_before_the_component_receives_data(viewer, bad):
    viewer.signals["force"].loc[2, "force_n"] = bad
    with pytest.raises(ValueError):
        viewer.render()
    viewer.mount.assert_not_called()


@pytest.mark.parametrize("fault", ["count", "bounds", "reference"])
def test_mismatched_trial_artifacts_stop_before_drawing(viewer, fault):
    if fault == "count":
        viewer.trial["contacts"] = 99
    elif fault == "bounds":
        viewer.signals["force"] = _force().iloc[:2]
    else:
        viewer.study.table.return_value["ref_toe_off"] += 0.01
    with pytest.raises(inspector.StudyDataError):
        viewer.render()
    viewer.mount.assert_not_called()


def test_saved_test_trial_links_reproduce_each_original_event_assignment():
    study = Study.load(Path(__file__).resolve().parents[1])
    events = study.table("events")
    if events.empty:
        pytest.skip("Saved event table unavailable")
    checked = 0
    for trial, group in events.groupby("trial"):
        steps = study.signal(trial, "steps")
        if steps.empty:
            continue
        rows = inspector.step_rows(steps, group, trial)
        by_strike = {item["strike"]: item for item in rows}
        assigned = group.loc[group.status != "false"]
        assert sum(len(item["matches"]) for item in rows) == len(assigned)
        for event in assigned.itertuples():
            checked += 1
            step = by_strike[event.ref_strike]
            assert step["toe_off"] == event.ref_toe_off
            match = step["matches"][event.method]
            assert match["status"] == event.status
            if event.status == "matched":
                assert match["duration"] == event.pred_gct_ms
                assert match["error"] == event.gct_error_ms
            else:
                assert match["duration"] is match["error"] is None
    if not checked:
        pytest.skip("No saved reference contacts have corresponding trial traces")
