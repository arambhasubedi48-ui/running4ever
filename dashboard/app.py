"""Explore running4ever's saved trial traces and held-out evaluation in Streamlit."""

import mimetypes
import sys
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import charts, inspector
from dashboard.commands import command_bar
from dashboard.data import Study, StudyDataError, read_csv, read_json

PAGES = {
    "Overview": "grid_view",
    "Trial Explorer": "manage_search",
    "Force Plate Analysis": "monitor_heart",
    "Movement Analysis": "directions_run",
    "Algorithm Comparison": "compare_arrows",
    "Neural Network": "hub",
    "Research Experiments": "science",
    "Statistical Validation": "scatter_plot",
    "Export": "download",
    "Documentation": "menu_book",
}
LABELS = {
    "method": "Method",
    "participant": "Runner",
    "speed": "Speed (m/s)",
    "condition": "Condition",
    "matched": "Matched",
    "missed": "Missed",
    "false": "False",
    "precision": "Precision",
    "recall": "Recall",
    "gct_bias_ms": "Contact bias (ms)",
    "status": "Status",
    "ref_strike": "Ref. strike (s)",
    "pred_strike": "Est. strike (s)",
    "ref_toe_off": "Ref. toe-off (s)",
    "pred_toe_off": "Est. toe-off (s)",
    "gct_error_ms": "Contact error (ms)",
    "strike_error_ms": "Strike error (ms)",
    "toe_off_error_ms": "Toe-off error (ms)",
    **charts.SCORES,
}
EMPTY_TRIAL = "No trial is available yet. Run the study to generate the trial index."
EMPTY_TRACE = "This trial's processed signal is unavailable. Reproduce the study to generate the local traces."


def eyebrow(text: str) -> None:
    kind = "eyebrow trial" if "m/s" in text else "eyebrow"
    st.html(f'<div class="{kind}">{escape(text)}</div>')


def header(title: str, scope: str, description: str) -> None:
    with st.container(key="pageHead"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            with st.container(key="moduleTitle"):
                st.title(title, anchor=False)
            with st.container(width=143):
                command_bar(
                    PAGES,
                    st.session_state["_index"],
                    st.session_state["_record"],
                    st.session_state.dark,
                )
            if title != "Export":
                st.button(
                    "Export",
                    icon=":material/download:",
                    on_click=open_export,
                    key="quickExport",
                )
        if scope:
            st.html('<div class="scope">' + escape(scope) + "</div>")
        if description:
            st.caption(description)


def open_export():
    st.session_state.navigation = "Export"


def shared_view(fig):
    focus = st.session_state.get("gait_focus")
    if focus and focus["trial"] == st.session_state.get("trial"):
        charts.highlight(
            fig, focus["strike"], focus["toe_off"], focus["start"], focus["end"]
        )
    return fig


def plot(fig: go.Figure, name: str) -> None:
    st.plotly_chart(
        shared_view(fig)
        if name in ("movement", "contact_states", "contact_probability")
        else fig,
        theme=None,
        width="stretch",
        alt=name.replace("_", " ").capitalize(),
        config={
            "displaylogo": False,
            "doubleClick": "autosize",
            "showSendToCloud": False,
            "scrollZoom": False,
            "displayModeBar": "hover",
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
            "toImageButtonOptions": {"filename": f"running4ever_{name}", "scale": 2},
        },
    )


def measurements(items: dict[str, str]) -> None:
    with st.container(border=True, key="measurements"):
        for column, (label, value) in zip(st.columns(len(items)), items.items()):
            column.metric(label, value)


def table(frame: pd.DataFrame, columns: list[str] | None = None) -> None:
    display = frame[columns].copy() if columns else frame.copy()
    if "method" in display:
        display["method"] = display.method.replace(charts.METHODS)
    display = display.rename(columns=LABELS)
    formats = {
        col: st.column_config.NumberColumn(
            col,
            format="%.4f"
            if "F1" in col or col in ("Recall", "Precision")
            else "%.3f"
            if "(s)" in col
            else "%.2f",
        )
        for col in display.select_dtypes(include="float")
    }
    st.dataframe(
        display, hide_index=True, width="stretch", column_config=formats, row_height=34
    )


def runner_id(person):
    return str(person).zfill(3) if str(person).isdecimal() else str(person)


def trial_label(trial: pd.Series | None) -> str:
    if trial is None:
        return "Fukuchi v5"
    return f"Fukuchi v5   /   Runner {runner_id(trial.participant)}   /   {trial.trial}   ·   {trial.speed:g} m/s   ·   {trial.split.title()} set"


def sidebar(trials: pd.DataFrame) -> tuple[str, pd.Series | None]:
    with st.sidebar:
        st.html("""<div class="brand">
        <span>running<span class="four">4</span>ever</span></div>""")
        page = st.radio(
            "Section",
            list(PAGES),
            key="navigation",
            width="stretch",
            label_visibility="collapsed",
            format_func=lambda p: f":material/{PAGES[p]}: {p}",
        )
        selected = None
        if not trials.empty:
            st.html('<div class="picker-label">Trial context</div>')
            people = sorted(trials.participant.unique(), key=lambda p: runner_id(p))
            splits = trials.groupby("participant").split.first()
            test = trials.loc[trials.split == "test", "participant"]
            if st.session_state.get("participant") not in people:
                st.session_state.participant = test.iloc[0] if len(test) else people[0]
            runner = st.selectbox(
                "Participant",
                people,
                key="participant",
                format_func=lambda x: f"Runner {runner_id(x)} · {splits[x].title()}",
            )
            runs = (
                trials.loc[trials.participant == runner]
                .sort_values("speed")
                .set_index("trial", drop=False)
            )
            if st.session_state.get("trial") not in runs.index:
                same = runs[runs.speed == st.session_state.get("_speed")]
                st.session_state.trial = same.index[0] if len(same) else runs.index[0]
            unique_speed = runs.speed.is_unique
            selected_id = st.selectbox(
                "Trial speed" if unique_speed else "Trial",
                runs.index,
                key="trial",
                format_func=lambda k: (
                    f"{runs.at[k, 'speed']:g} m/s" if unique_speed else str(k)
                ),
            )
            selected = runs.loc[selected_id]
            st.session_state["_speed"] = selected.speed
            if st.session_state.get("gait_focus", {}).get("trial") != selected_id:
                st.session_state.pop("gait_focus", None)
        st.html(
            '<div class="source-note"><strong>Fukuchi v5</strong>Motion capture + force<br>RGB accuracy untested</div>'
        )
    return page, selected


def study_summary(study: Study, trials: pd.DataFrame):
    st.subheader("Study sample", anchor=False)
    groups = trials.groupby("split").participant.nunique()
    st.markdown(
        f"**{trials.participant.nunique()} runners** across **{len(trials)} trials**"
    )
    for group in ("train", "validation", "test"):
        count = int(groups.get(group, 0))
        label = "Training" if group == "train" else group.title()
        st.progress(count / trials.participant.nunique(), text=f"{label} · {count}")
    run = study.run
    if "marker_hz" in run and "force_hz" in run:
        st.caption(f"Markers {run['marker_hz']:g} Hz · Force {run['force_hz']:g} Hz")
    st.markdown(
        "[Fukuchi et al. · v5](https://doi.org/10.6084/m9.figshare.4543435.v5) · CC BY 4.0"
    )
    st.caption("This treadmill dataset has no paired RGB video.")


def trial_metrics(trial):
    def fmt(value, spec, suffix):
        return f"{value:{spec}} {suffix}" if pd.notna(value) else "—"

    measurements(
        {
            "Mean contact time": fmt(trial.mean_gct_ms, ".1f", "ms"),
            "Cadence": fmt(trial.cadence, ".1f", "steps/min"),
            "Peak force": fmt(trial.peak_n, ",.0f", "N"),
            "Complete steps": f"{int(trial.contacts):,}",
        }
    )


def overview(study: Study, trials: pd.DataFrame, trial: pd.Series | None) -> None:
    header("Overview", trial_label(trial), "")
    if trial is None:
        st.info(EMPTY_TRIAL)
        return
    trial_metrics(trial)
    inspector.render(study, trial)
    overview_tables(study, trials)


def overview_tables(study, trials):
    performance = study.table("summary")
    data, source = st.columns([2.35, 1], gap="medium")
    with data, st.container(border=True):
        st.subheader("Held-out performance", anchor=False)
        if performance.empty:
            st.info("No held-out summary is available.")
        else:
            table(
                performance,
                [
                    "method",
                    "matched",
                    "missed",
                    "false",
                    "f1",
                    "strike_mae_ms",
                    "toe_off_mae_ms",
                    "gct_mae_ms",
                ],
            )
            st.caption(
                "Timing MAEs use paired events only. Event F1 includes missed and extra detections."
            )
        excluded = study.table("exclusions")
        if not excluded.empty:
            with st.expander(f"Excluded trials ({len(excluded)})"):
                table(excluded.rename(columns={"trial": "Trial", "reason": "Reason"}))
    with source, st.container(border=True):
        study_summary(study, trials)


def trial_explorer(study, trials, trial):
    header("Trial explorer", trial_label(trial), "")
    if trial is None:
        st.info(EMPTY_TRIAL)
        return

    # Navigation through saved IDs only. Trial changes reset incompatible focus.
    def choose():
        chosen = trials.loc[trials.trial == st.session_state.jump_trial].iloc[0]
        st.session_state.participant = chosen.participant
        st.session_state.trial = chosen.trial

    with st.container(border=True):
        st.subheader("Browse recordings", anchor=False)
        st.session_state.jump_trial = trial.trial
        st.selectbox(
            "Find a recording",
            list(trials.trial),
            format_func=lambda k: (
                f"{k} · {trials.loc[trials.trial == k, 'speed'].iloc[0]:g} m/s"
            ),
            key="jump_trial",
            on_change=choose,
        )
        with st.expander("Trial index and signal quality"):
            table(
                trials.rename(
                    columns={
                        "trial": "Recording",
                        "split": "Partition",
                        "contacts": "Steps",
                        "mean_gct_ms": "Contact (ms)",
                        "cadence": "Cadence (steps/min)",
                        "peak_n": "Peak (N)",
                        "asymmetry_pct": "Asymmetry (%)",
                        "sync_r": "Clock check r",
                        "baseline_n": "Baseline (N)",
                        "threshold_n": "Threshold (N)",
                        "duration_s": "Duration (s)",
                        "interpolated_landmark_frames": "Repaired points",
                        "clock_format": "Clock",
                    }
                )
            )
    inspector.render(study, trial)


def force_page(study: Study, trial: pd.Series | None) -> None:
    header(
        "Force plate analysis",
        trial_label(trial),
        "The treadmill measures the combined vertical load from both feet. "
        "The dashed line marks the force threshold.",
    )
    if trial is None:
        st.info(EMPTY_TRIAL)
        return
    force, steps = inspector.read_trace(study, trial)
    if len(force) < 2:
        st.info(EMPTY_TRACE)
        return
    full, step, raw = st.columns([1, 2, 1], vertical_alignment="bottom")
    show_all = full.toggle("Entire trial", value=steps.empty, disabled=steps.empty)
    show_raw = raw.toggle("Raw signal", value=True)
    focus = None
    current = inspector.accepted_selection(
        st.session_state.get("gait_focus"), trial.trial, steps, force
    )
    if not steps.empty:
        if len(steps) > 1:
            chosen = step.select_slider(
                "Contact number",
                range(1, len(steps) + 1),
                value=current["row"] + 1 if current else 1,
                disabled=show_all,
                key="step_" + trial.trial,
            )
        else:
            chosen = 1
            step.caption("One complete step")
        if not show_all:
            focus = steps.iloc[chosen - 1]
            if not current or current["row"] != chosen - 1:
                st.session_state.gait_focus = {
                    "trial": trial.trial,
                    "row": chosen - 1,
                    "strike": float(focus.strike),
                    "toe_off": float(focus.toe_off),
                    "start": float(max(force.time.min(), focus.strike - 0.27)),
                    "end": float(min(force.time.max(), focus.toe_off + 0.27)),
                }
    plot(
        charts.force_trace(force, steps, trial.threshold_n, raw=show_raw, focus=focus),
        "force_trace",
    )
    st.caption(
        f"Threshold {trial.threshold_n:g} N · Circles mark foot strike. Diamonds mark toe-off."
    )
    if focus is not None:
        measurements(
            {
                "Foot strike": f"{focus.strike:.3f} s",
                "Toe-off": f"{focus.toe_off:.3f} s",
                "Contact": f"{focus.gct_ms:.1f} ms",
                "Peak force": f"{focus.peak_n:,.0f} N",
                "Impulse": f"{focus.impulse_ns:.1f} N·s",
            }
        )
    if steps.empty:
        if not trial.get("contacts", 0):
            st.info("No complete contacts are available for this trial.")
        return
    with st.expander("All complete steps"):
        st.caption(
            "Times are in seconds unless marked ms. Side is inferred from marker trajectories."
        )
        if pd.notna(trial.get("asymmetry_pct")):
            st.caption(
                f"Contact asymmetry · {trial.asymmetry_pct:+.1f}% "
                "(left minus right, divided by the mean of both sides)."
            )
        table(
            steps.rename(
                columns={
                    "strike": "Strike (s)",
                    "toe_off": "Toe-off (s)",
                    "side": "Side",
                    "gct_ms": "Contact (ms)",
                    "flight_ms": "Flight (ms)",
                    "step_ms": "Step (ms)",
                    "stride_ms": "Stride (ms)",
                    "peak_n": "Peak (N)",
                    "impulse_ns": "Impulse (N·s)",
                }
            )
        )


def video_demo(study: Study) -> None:
    st.subheader("Independent RGB demonstration", anchor=False)
    folder = study.root / "outputs/vision"
    video, metadata = folder / "annotated.webm", folder / "quality.json"
    if not video.is_file():
        st.info(
            "No local annotated video is available. The treadmill dataset contains markers and force only."
        )
        return
    st.caption(
        "Separate recording with no paired force data. Candidate contacts are unvalidated estimates."
    )
    info = read_json(metadata, optional=True)
    left, right = st.columns([1.6, 1], gap="large")
    if video.stat().st_size:
        with left.container(key="rgbDemo" if info.get("demo") else "rgbUser"):
            st.video(str(video), format="video/webm")
    else:
        left.warning("The video is empty. Check the local recording.")
    if info.get("demo"):
        left.caption(
            "running4ever overlay · Adapted from [Arellano et al. (2015), S1 video](https://doi.org/10.1371/journal.pone.0115637.s003), "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped, trimmed, annotated and muted."
        )
    for field, title in (
        ("analyzed_frames", "Frames analyzed"),
        ("position_contacts", "Position candidates"),
        ("rules_contacts", "Rule-based candidates"),
    ):
        if field in info:
            right.metric(title, info[field])
    if info.get("review_pitch_frames"):
        right.caption(
            f"**{info['review_pitch_frames']} frames need review.** "
            "The projected toe appeared behind the heel."
        )
    leg_length = info.get("settings", {}).get("assumed_leg_m")
    if leg_length and info.get("scale_source") == "assumed projected leg length":
        right.caption(f"Scale assumes a projected leg length of {leg_length:.2f} m.")


def movement_page(study: Study, trial: pd.Series | None) -> None:
    header(
        "Movement analysis",
        trial_label(trial),
        "Inspect vertical motion and knee angle on a shared time axis.",
    )
    if trial is None:
        st.info(EMPTY_TRIAL)
    elif (movement := study.signal(trial.trial, "movement")).empty:
        st.info(EMPTY_TRACE)
    else:
        side = st.radio("Leg", ["Left", "Right"], horizontal=True)
        st.caption(
            "Heights are relative to each marker's fifth percentile. "
            "The internal knee angle approaches 180° in extension. Drag to zoom all panels."
        )
        plot(charts.movement_trace(movement, side[0], movement.time.min()), "movement")
    video_demo(study)


def comparison_page(study: Study, trial: pd.Series | None) -> None:
    header(
        "Algorithm comparison",
        "Held-out runners  /  All speeds",
        "One-to-one matches use strike timing. "
        "Timing errors use matched pairs only. Positive errors indicate later or longer estimates.",
    )
    summary, events = study.table("summary"), study.table("events")
    if summary.empty:
        st.info("No held-out evaluation has been saved.")
    else:
        table(
            summary,
            [
                "method",
                "matched",
                "missed",
                "false",
                "f1",
                "strike_mae_ms",
                "toe_off_mae_ms",
                "gct_mae_ms",
                "gct_rmse_ms",
            ],
        )
        with st.expander("Detection rates and cadence"):
            table(summary, ["method", "precision", "recall", "f1", "cadence_mae"])
            tolerance = study.run.get("config", {}).get("match", {}).get("tolerance")
            if tolerance is not None:
                st.caption(
                    f"Chronological matching allows an absolute strike error up to {1000 * tolerance:g} ms."
                )
    if not events.empty:
        key = st.radio(
            "Timing error",
            ["gct_error_ms", "strike_error_ms", "toe_off_error_ms"],
            format_func=LABELS.get,
            horizontal=True,
        )
        matched = events[events.status == "matched"]
        if not matched.empty:
            plot(charts.errors(matched, key), "timing_errors")
        else:
            st.info("No contacts matched. Timing errors are undefined.")
    st.divider()
    eyebrow(trial_label(trial))
    st.subheader("Contact states", anchor=False)
    if trial is None:
        st.info(EMPTY_TRIAL)
        return
    movement = study.signal(trial.trial, "movement")
    if not movement.empty:
        plot(charts.contacts(movement, charts.scored_start(movement)), "contact_states")
        st.caption(
            "Raised segments indicate contact with either foot. Double-click to see all steps."
        )
    else:
        st.info(EMPTY_TRACE)
    if trial.split != "test":
        st.info(
            "Only test trials have an event matching table. Select a held-out runner to see the comparisons."
        )
    elif events.empty:
        st.info("No test event matches are available.")
    else:
        rows = events.loc[events.trial == trial.trial]
        if st.checkbox("Show only missed and false detections"):
            rows = rows.loc[rows.status != "matched"]
        if rows.empty:
            st.info("No events meet this selection.")
        else:
            table(
                rows,
                [
                    "method",
                    "status",
                    "ref_strike",
                    "pred_strike",
                    "strike_error_ms",
                    "ref_toe_off",
                    "pred_toe_off",
                    "toe_off_error_ms",
                    "gct_error_ms",
                ],
            )


def network_page(study: Study, trial: pd.Series | None) -> None:
    header(
        "Neural network",
        "NumPy  /  Binary classification",
        "The network estimates the probability of ground contact from both legs' movement. "
        "Force determines the training labels and stays out of the input features.",
    )
    run = study.run
    if not (study.root / "models/contact.npz").is_file():
        st.info(
            "Local model weights are missing. This page shows previously saved predictions only."
        )
    if layers := run.get("architecture"):
        sizes = [
            f"{layers[0]} inputs",
            *(f"{n} ReLU" for n in layers[1:-1]),
            f"{layers[-1]} sigmoid",
        ]
        with st.container(border=True):
            eyebrow("Dense layers")
            st.subheader("   →   ".join(sizes), anchor=False)
    else:
        st.info("No saved network architecture is available.")
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("Learning curves", anchor=False)
        history = study.table("history")
        if history.empty:
            st.info("Training history is unavailable.")
        else:
            plot(charts.learning(history, run.get("best_epoch")), "training_loss")
            if run.get("best_epoch") is not None:
                st.caption(f"Best validation epoch · {run['best_epoch']}")
    with right:
        st.subheader("Test frames", anchor=False)
        results = study.table("summary")
        if results.empty or "network" not in results.method.values:
            st.info("No held-out network predictions are available.")
        else:
            score = results.set_index("method").loc["network"]
            st.caption("Rows show reference states. Columns show estimates.")
            counts = pd.DataFrame(
                [[score.tn, score.fp], [score.fn, score.tp]],
                columns=["Flight", "Contact"],
                index=["Flight", "Contact"],
            )
            st.dataframe(counts, width="stretch")
            if "frame_f1" in score:
                st.metric("Frame F1", f"{score.frame_f1:.3f}")
    events = study.table("events")
    if not events.empty:
        network = events.loc[events.method == "network"]
        missed = network.loc[network.status == "missed", "trial"].value_counts()
        if not missed.empty:
            st.markdown(
                f"**Where did the network miss contacts?** {missed.index[0]} accounts for "
                f"**{missed.iloc[0]} of {missed.sum()}** missed test contacts. "
                "A high frame F1 can coexist with merged steps."
            )
            pairs = network[network.status == "matched"]
            if not pairs.empty:
                largest_error(study, pairs)
    st.divider()
    eyebrow(trial_label(trial))
    st.subheader("Contact probability", anchor=False)
    if trial is None:
        st.info(EMPTY_TRIAL)
    elif (
        movement := study.signal(trial.trial, "movement")
    ).empty or "probability" not in movement:
        st.info("No probability trace is available for this trial.")
    else:
        plot(
            charts.contacts(movement, charts.scored_start(movement), probability=True),
            "contact_probability",
        )


def experiments_page(study: Study) -> None:
    header(
        "Research experiments",
        "Held-out runners  /  Robustness",
        "Compare timing errors alongside missed and false detections. "
        "Each participant belongs to a single study split.",
    )
    views = {
        "Sampling frequency": ("sampling", "rate_hz", "Sampling frequency (Hz)"),
        "Feature ablation": ("ablation", "condition", "Feature set"),
        "Participants": ("participants", "participant", "Runner"),
        "Running speed": ("speeds", "speed", "Speed (m/s)"),
        "Sensitivity": ("sensitivity", "condition", "Condition"),
    }
    a, b = st.columns(2)
    name = a.selectbox("Experiment", views.keys())
    metric = b.selectbox("Metric", charts.SCORES.keys(), format_func=charts.SCORES.get)
    source, group, xlabel = views[name]
    if source in ("participants", "speeds"):
        rows = study.table(source)
    else:
        rows = study.table("experiments")
        if not rows.empty:
            rows = rows.loc[rows.experiment == source]
    if rows.empty:
        st.info(f"No results are available for {name.lower()}.")
        return
    if source == "sampling":
        st.caption(
            "One-frame networks were refitted at each marker rate. "
            "This tests temporal sampling of motion capture. It cannot establish camera accuracy."
        )
    elif source == "speeds":
        st.caption(
            "Each speed includes the held-out runners. The original protocol increased speed in a fixed order."
        )
    elif source == "ablation":
        rows = rows[rows.method == "network"]
        st.caption("Inspect how the network changes when feature groups are excluded.")
    elif source == "sensitivity":
        baseline = study.table("summary")
        if not baseline.empty:
            rows = pd.concat(
                [rows, baseline.assign(condition="Original")], ignore_index=True
            )
        st.caption(
            "Noise and gaps change the trajectories. Force thresholds and filtering change the reference events."
        )
    if rows[metric].notna().any():
        plot(charts.comparison(rows, group, metric, xlabel), "experiment")
    else:
        st.info("This metric is undefined for the selected experiment.")
    columns = list(
        dict.fromkeys(
            [
                group,
                "method",
                metric,
                "matched",
                "missed",
                "false",
                "f1",
                "strike_mae_ms",
                "toe_off_mae_ms",
                "gct_mae_ms",
                "cadence_mae",
            ]
        )
    )
    table(
        rows.sort_values(group).rename(columns={group: xlabel}), [xlabel, *columns[1:]]
    )


def largest_error(study: Study, rows: pd.DataFrame) -> None:
    """Expose a matched failure, including the surrounding steps for context."""
    event = rows.loc[rows.gct_error_ms.abs().idxmax()]
    with st.expander(
        f"Largest contact error · {event.gct_error_ms:+.1f} ms · {event.trial}"
    ):
        st.markdown(
            f"At **{event.ref_strike:.3f} s**, the force reference gives **{event.ref_gct_ms:.1f} ms** "
            f"and the {charts.METHODS[event.method].lower()} estimate gives **{event.pred_gct_ms:.1f} ms**. "
            f"The strike error was {event.strike_error_ms:+.1f} ms and the toe-off error was "
            f"{event.toe_off_error_ms:+.1f} ms."
        )
        movement = study.signal(event.trial, "movement")
        if movement.empty:
            st.info(EMPTY_TRACE)
            return
        fig = charts.contacts(movement, max(0, event.ref_strike - 0.6))
        fig.add_vrect(
            x0=event.ref_strike,
            x1=event.ref_toe_off,
            fillcolor=charts.GRAY,
            opacity=0.15,
            line_width=0,
            layer="below",
        )
        plot(fig, "largest_contact_error")
        st.caption(
            "Shading marks the paired force contact. Raised segments indicate support."
        )


def validation_page(study: Study) -> None:
    header(
        "Statistical validation",
        "Held-out runners  /  Ground contact time",
        "Agreement depends on the size and direction of paired errors. "
        "A high correlation alone can hide systematic bias.",
    )
    method = st.radio(
        "Method",
        list(charts.METHODS),
        index=list(charts.METHODS).index(st.session_state.get("method", "network")),
        horizontal=True,
        format_func=charts.METHODS.get,
    )
    st.session_state.method = method
    events = study.table("events")
    if not events.empty:
        events = events.loc[events.method == method]
    if events.empty:
        st.info("No test events are available for this method.")
    else:
        rows = events[events.status == "matched"].dropna(
            subset=["ref_gct_ms", "pred_gct_ms"]
        )
        st.caption(
            f"{len(rows):,} paired contacts · {(events.status == 'missed').sum():,} missed · "
            f"{(events.status == 'false').sum():,} false · {events.participant.nunique()} runners"
        )
        if len(rows) < 2:
            st.info(
                "At least two complete matches are needed to describe the spread of differences."
            )
        else:
            largest_error(study, rows)
            left, right = st.columns(2, gap="medium")
            with left, st.container(border=True):
                st.subheader("Bland–Altman", anchor=False)
                plot(charts.agreement(rows, bland_altman=True), "bland_altman")
                st.caption(
                    "Solid line shows mean bias. Dashed lines are bias ± 1.96 sample SD. "
                    "These pooled step limits are descriptive."
                )
            with right, st.container(border=True):
                st.subheader("Estimated and measured duration", anchor=False)
                plot(charts.agreement(rows, bland_altman=False), "agreement")
                st.caption(
                    "Points on the diagonal have equal contact duration. "
                    "Hover to identify a trial."
                )
            with st.expander("Residual distribution by participant"):
                plot(charts.residuals(rows), "residuals")
    st.subheader("Participant bootstrap intervals", anchor=False)
    intervals = study.table("intervals")
    if intervals.empty or method not in intervals.method.values:
        st.info("No confidence intervals are available for this method.")
    else:
        run = study.run
        if "confidence" in run and "bootstrap_replicates" in run:
            st.caption(
                f"{run['confidence']:.0%} confidence intervals from {run['bootstrap_replicates']:,} "
                "resamples. Each runner contributes equal weight to the mean."
            )
        selected = intervals.loc[
            intervals.method == method, ["metric", "estimate", "low", "high"]
        ].copy()
        selected["metric"] = selected.metric.replace(LABELS)
        table(
            selected.rename(
                columns={
                    "metric": "Metric",
                    "estimate": "Mean",
                    "low": "Lower",
                    "high": "Upper",
                }
            )
        )


def export_page(study: Study, trial: pd.Series | None) -> None:
    header(
        "Export",
        "Local files  /  Saved results",
        "Download the study tables, figures and research report. "
        "To save a custom zoom, use the camera icon in an interactive chart.",
    )
    for kind, files in study.downloads(
        trial.trial if trial is not None else None
    ).items():
        with st.container(border=True):
            if not files:
                st.info(
                    f"{kind} are unavailable. Generate the corresponding study outputs first."
                )
                continue
            a, b = st.columns([2, 1], gap="large", vertical_alignment="bottom")
            file = a.selectbox(kind, files, format_func=lambda p: p.name)
            name = f"{trial.trial}_{file.name}" if kind == "Trial data" else file.name
            b.download_button(
                f"Download {file.suffix[1:].upper()}",
                data=file.read_bytes(),
                file_name=name,
                key=kind,
                on_click="ignore",
                mime=mimetypes.guess_type(name)[0] or "application/octet-stream",
                width="stretch",
            )
            if file.suffix == ".png":
                st.image(str(file), width="stretch")
            elif file.suffix == ".csv":
                with st.expander("Preview first five rows"):
                    st.dataframe(
                        read_csv(file).head(5), hide_index=True, width="stretch"
                    )


def documentation(study):
    header("Documentation", "Workspace   /   Resources", "")
    sources = {
        "Research methods": "docs/METHODS.md",
        "Dataset and units": "docs/DATA.md",
        "Video guide": "docs/VISION.md",
        "Presentation": "docs/PRESENTATION.md",
        "Literature": "docs/LITERATURE.md",
        "Study guide": "LEARNING_GUIDE.md",
    }
    docs = {k: study.root / v for k, v in sources.items() if (study.root / v).is_file()}
    if not docs:
        st.info("No local documentation was found. Restore the project docs folder.")
        return
    selected = st.selectbox("Document", list(docs))
    doc = docs[selected].read_text(encoding="utf-8")
    st.download_button(
        "Download Markdown", data=doc, file_name=docs[selected].name, on_click="ignore"
    )
    with st.container(border=True):
        # Relative filesystem links aren't accessible through the local web server.
        import re

        text = re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]+\)", r"\1", doc)
        text = re.sub(r"^# ", "## ", text, flags=re.MULTILINE)
        st.markdown(text)


def main() -> None:
    st.set_page_config(
        page_title="running4ever · Gait analysis",
        layout="wide",
        initial_sidebar_state=232,
    )
    if "dark" not in st.session_state:
        st.session_state.dark = st.query_params.get("theme") == "dark"
    charts.set_theme(st.session_state.dark)
    for path in ("tokens.css", "style.css"):
        st.html(Path(__file__).with_name(path))
    theme = "dark" if st.session_state.dark else "light"
    st.html(f'<span class="r4-mode" data-mode="{theme}" hidden></span>')
    try:
        study = Study.load(ROOT)
        trials = study.table("trials")
    except StudyDataError as error:
        st.title("Study unavailable")
        st.error(str(error))
        st.info("Verify the study index and configuration files, then retry.")
        st.button("Retry")
        return
    section, trial = sidebar(trials)
    st.session_state["_index"] = trials
    st.session_state["_record"] = trial
    try:
        if section == "Overview":
            overview(study, trials, trial)
        elif section == "Trial Explorer":
            trial_explorer(study, trials, trial)
        elif section == "Force Plate Analysis":
            force_page(study, trial)
        elif section == "Movement Analysis":
            movement_page(study, trial)
        elif section == "Algorithm Comparison":
            comparison_page(study, trial)
        elif section == "Neural Network":
            network_page(study, trial)
        elif section == "Research Experiments":
            experiments_page(study)
        elif section == "Statistical Validation":
            validation_page(study)
        elif section == "Export":
            export_page(study, trial)
        elif section == "Documentation":
            documentation(study)
    except (StudyDataError, OSError) as error:
        st.error(f"Unable to open the saved data. {error}")
        st.info(
            "Check the named file or choose another trial. No substitute measurements are shown."
        )
        st.button("Retry")


if __name__ == "__main__":
    main()
