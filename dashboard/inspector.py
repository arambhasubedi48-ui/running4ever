"""Read-only trial adapter. No force processing or event matching is performed here."""

import json
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.data import Study, StudyDataError

ASSETS = Path(__file__).with_name("frontend")


def _source(name):
    return (ASSETS / name).read_text(encoding="utf-8")


_inspector = st.components.v2.component(
    "running4ever.inspector",
    html=_source("inspector.html"),
    css=_source("inspector.css"),
    js="\n".join(_source(name) for name in ("trace.js", "steps.js", "inspector.js")),
)


def step_rows(steps: pd.DataFrame, events: pd.DataFrame, trial: str) -> list[dict]:
    """Attach existing alignment rows by exact trial/reference strike identity."""
    if steps.empty:
        return []
    rows = []
    for i, row in enumerate(steps.to_dict("records")):
        item = {k: None if pd.isna(v) else v for k, v in row.items()}
        rows.append(dict(item, number=i + 1, matches={}))
    lookup = {step["strike"]: step for step in rows}
    if not events.empty:
        for event in events[events.trial == trial].itertuples():
            if event.status == "false" or event.ref_strike not in lookup:
                continue
            lookup[event.ref_strike]["matches"][event.method] = {
                "status": event.status,
                "duration": event.pred_gct_ms if pd.notna(event.pred_gct_ms) else None,
                "error": event.gct_error_ms if pd.notna(event.gct_error_ms) else None,
            }
    return rows


def accepted_selection(state, trial, steps, force):
    """Only accept a selection belonging to this trial, with valid row and bounds."""
    if not isinstance(state, Mapping) or state.get("trial") != trial or force.empty:
        return None
    row = state.get("row")
    if type(row) is not int or not 0 <= row < len(steps):
        return None
    start, end = state.get("start"), state.get("end")
    if not all(
        (type(x) is int or (type(x) is float and isfinite(x))) for x in (start, end)
    ):
        return None
    if not force.time.iloc[0] <= start < end <= force.time.iloc[-1]:
        return None
    return {
        "trial": trial,
        "row": row,
        "start": start,
        "end": end,
        "strike": float(steps.iloc[row].strike),
        "toe_off": float(steps.iloc[row].toe_off),
    }


@st.fragment
def _mount(payload, trial, steps, force):
    # Only committed choices travel to Python, never a hover or drag preview.
    def commit():
        value = st.session_state.get("gait_inspector", {}).get("selection")
        focus = accepted_selection(value, trial, steps, force)
        if focus:
            st.session_state["gait_focus"] = focus
            if value.get("method") in ("position", "rules", "network"):
                st.session_state["method"] = value["method"]

    _inspector(key="gait_inspector", data=payload, on_selection_change=commit)


def read_trace(study: Study, trial: pd.Series):
    """Block mismatched fragments of a recording before displaying an overlay."""
    force = study.signal(trial.trial, "force")
    steps = study.signal(trial.trial, "steps")
    if len(force) < 2 or steps.empty:
        st.session_state.pop("gait_focus", None)
        if steps.empty and trial.get("contacts", 0):
            st.info(
                "The trial index lists contacts, but steps.csv is missing or empty. Only the saved trace is available."
            )
        return force, steps
    if len(steps) != trial.get("contacts", len(steps)) or (
        steps.strike.iloc[0] < force.time.iloc[0]
        or steps.toe_off.max() > force.time.iloc[-1]
    ):
        st.session_state.pop("gait_focus", None)
        raise StudyDataError(
            Path(trial.trial) / "steps.csv",
            "Contact count or time bounds disagree with the saved trial. Check the index and force trace.",
        )
    return force, steps


def render(study: Study, trial: pd.Series):
    name = trial.trial
    force, steps = read_trace(study, trial)
    if force.empty or len(force) < 2:
        st.info(
            "Force trace unavailable. Check the processed force.csv for this trial. Saved study comparisons are still available."
        )
        return
    if steps.empty and not trial.get("contacts", 0):
        st.info(
            "No complete gait events are available for this trial. Inspect the trace or select another recording."
        )
    events = study.table("events") if trial.split == "test" else pd.DataFrame()
    if not events.empty:
        events = events.loc[events.trial == name]
        if not steps.empty:
            refs = events.loc[events.status != "false"]
            saved = steps.set_index("strike").toe_off
            if refs.ref_strike.map(saved).ne(refs.ref_toe_off).any():
                raise StudyDataError(
                    Path(name) / "events.csv",
                    "Reference times do not match steps.csv. Check both files before comparing estimates.",
                )
    focus = accepted_selection(st.session_state.get("gait_focus"), name, steps, force)
    if not focus and not steps.empty:
        # Start at a complete contact in the initial window, including on first navigation.
        start = float(force.time.iloc[0])
        end = min(start + 2.4, float(force.time.iloc[-1]))
        visible = steps.loc[(steps.strike >= start) & (steps.toe_off <= end)]
        row = min(2, max(0, len(visible) - 1))
        focus = accepted_selection(
            {"trial": name, "row": row, "start": start, "end": end}, name, steps, force
        )
        if focus:
            st.session_state.gait_focus = focus
    payload = {
        "trial": name,
        "threshold": float(trial.threshold_n),
        "focus": focus,
        "method": st.session_state.get("method", "network"),
        "steps": step_rows(steps, events, name),
        "time": force.time.tolist(),
        "force": force.force_n.tolist(),
        "raw": force.raw_n.tolist() if "raw_n" in force else [],
        "isTest": trial.split == "test" and not events.empty,
    }
    # Reject invalid serialized values before a chart can display stale data.
    json.dumps(payload, allow_nan=False)
    _mount(payload, name, steps, force)
