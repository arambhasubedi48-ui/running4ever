"""Interactive plots for running4ever. Display ranges never trim saved samples."""

from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.evaluation.metrics import errors as paired_errors

INK = "#20252E"
TEAL = "#08766D"
AMBER = "#955705"
BLUE = "#2457D6"
GRAY = "#606773"
GRID = "#E9ECF0"
VIOLET = "#7955A1"
FONT = 'Inter, "Segoe UI", system-ui, sans-serif'
METHODS = {"position": "Position", "rules": "Rules", "network": "Network"}
COLORS = {"position": VIOLET, "rules": TEAL, "network": BLUE, "reference": INK}
SYMBOLS = {"position": "diamond", "rules": "square", "network": "circle"}
DASHES = {"position": "dot", "rules": "dash", "network": "solid"}
SCORES = {
    "gct_mae_ms": "Contact MAE (ms)",
    "gct_rmse_ms": "Contact RMSE (ms)",
    "strike_mae_ms": "Strike MAE (ms)",
    "toe_off_mae_ms": "Toe-off MAE (ms)",
    "f1": "Event F1",
    "cadence_mae": "Cadence MAE (steps/min)",
}


@dataclass(frozen=True)
class _Palette:
    surface: str = "#FFFFFF"
    ink: str = INK
    muted: str = GRAY
    grid: str = GRID
    border: str = "#C9D0DA"
    rule: str = "#818A98"
    blue: str = BLUE
    teal: str = TEAL
    violet: str = VIOLET
    amber: str = AMBER

    def method(self, key: str) -> str:
        return {
            "reference": self.ink,
            "network": self.blue,
            "position": self.violet,
            "rules": self.teal,
        }[key]


_LIGHT = _Palette()
_DARK = _Palette(
    surface="#16181B",
    ink="#ECEEF1",
    muted="#B2B9C4",
    grid="#2B2F35",
    border="#4A515A",
    rule="#939DAB",
    blue="#80A4FF",
    teal="#62CCBE",
    violet="#C0A3EC",
    amber="#E6AD51",
)
_theme = ContextVar("chart_theme", default=_LIGHT)


def set_theme(dark: bool) -> None:
    """Select the palette for the current Streamlit render context."""
    _theme.set(_DARK if dark else _LIGHT)


def _tint(color: str, alpha: float) -> str:
    r, g, b = bytes.fromhex(color[1:])
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int = 335) -> go.Figure:
    """Apply shared typography, grid, cursor, legend and export colors."""
    p = _theme.get()
    fig.update_layout(
        template="none",
        height=height,
        autosize=True,
        font={"color": p.ink, "size": 12, "family": FONT},
        margin={"t": 28, "r": 16, "l": 6, "b": 6},
        legend={
            "orientation": "h",
            "xref": "container",
            "x": 0.01,
            # Leave the hover toolbar its own row even on narrow panels.
            "yref": "container",
            "y": 1 - 23 / height,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": p.surface,
            "traceorder": "normal",
            "font": {"size": 12, "color": p.ink},
        },
        hoverlabel={
            "font": {"family": FONT, "size": 13, "color": p.ink},
            "bgcolor": p.surface,
            "bordercolor": p.border,
            "align": "left",
            "namelength": -1,
        },
        modebar={
            "bgcolor": p.surface,
            "color": p.muted,
            "activecolor": p.blue,
            "remove": ["sendChartToCloud"],
        },
        plot_bgcolor=p.surface,
        paper_bgcolor=p.surface,
        dragmode="zoom",
        spikedistance=-1,
    )
    axis = {
        "gridcolor": p.grid,
        "gridwidth": 1,
        "zeroline": False,
        "automargin": True,
        "title_font": {"size": 12, "color": p.muted},
        "title_standoff": 8,
        "tickfont": {"size": 12, "color": p.muted},
        "ticklabelstandoff": 4,
        "separatethousands": True,
        "spikecolor": p.rule,
        "spikethickness": 1,
        "spikemode": "across",
        "spikedash": "dot",
        "spikesnap": "hovered data",
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if fig.layout.hovermode == "x unified":
        fig.update_yaxes(showspikes=False)
    return fig


def line(
    x, y, name: str, color: str, width: float = 2, *, value: str = "%{y:.3f}"
) -> go.Scatter:
    return go.Scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        line={"width": width, "color": color, "simplify": False},
        connectgaps=False,
        hovertemplate=f"{name}  <b>{value}</b><extra></extra>",
    )


def _time_axis(fig: go.Figure, start: float, end: float) -> None:
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        title="Time (s)",
        range=[start, end],
        showspikes=True,
        unifiedhovertitle_text="Time  %{x:.3f} s",
    )


def highlight(
    fig: go.Figure,
    strike: float | None,
    toe_off: float | None,
    start: float | None = None,
    end: float | None = None,
) -> go.Figure:
    """Share a selected contact and optional viewport across time plots."""
    if start is not None and end is not None and start < end:
        fig.update_xaxes(range=[start, end])
    if strike is not None and toe_off is not None and strike < toe_off:
        blue = _theme.get().blue
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=strike,
            x1=toe_off,
            y0=0,
            y1=1,
            fillcolor=_tint(blue, 0.09),
            line={"color": _tint(blue, 0.48), "width": 1},
            layer="below",
        )
    return fig


def force_trace(
    force: pd.DataFrame,
    steps: pd.DataFrame,
    threshold: float,
    *,
    raw: bool = False,
    focus: pd.Series | None = None,
    preview: bool = False,
) -> go.Figure:
    p = _theme.get()
    fig = go.Figure()
    force_value = "%{x:.4f} s<br>%{y:,.1f} N"
    if raw:
        fig.add_trace(
            line(force.time, force.raw_n, "Raw", p.rule, 1.3, value=force_value)
        )
    fig.add_trace(
        line(force.time, force.force_n, "Vertical force", p.ink, value=force_value)
    )
    fig.update_traces(
        fill="tozeroy",
        fillcolor=_tint(p.ink, 0.055),
        selector={"name": "Vertical force"},
    )
    if np.isfinite(threshold):
        fig.add_hline(
            y=threshold,
            line={"color": p.muted, "width": 1.2, "dash": "dash"},
            layer="below",
            name=f"Threshold · {threshold:g} N",
            showlegend=True,
        )
    for key, label, color, symbol in (
        ("strike", "Foot strike", p.blue, "circle"),
        ("toe_off", "Toe-off", p.amber, "diamond"),
    ):
        if key in steps:
            t = steps[key]
            fig.add_scatter(
                x=t,
                y=np.interp(t, force.time, force.force_n),
                mode="markers",
                name=label,
                marker={
                    "color": color,
                    "size": np.where(t == focus[key], 12, 8)
                    if focus is not None
                    else 8,
                    "symbol": symbol,
                    "line_width": 1.2,
                    "line_color": p.surface,
                },
                hovertemplate=f"{label}  <b>{force_value}</b><extra></extra>",
            )
    if focus is not None:
        highlight(
            fig,
            focus.strike,
            focus.toe_off,
            max(force.time.min(), focus.strike - 0.27),
            min(force.time.max(), focus.toe_off + 0.27),
        )
    elif preview:
        fig.update_xaxes(
            range=[force.time.min(), min(force.time.max(), force.time.min() + 2)]
        )
    # Markers are interpolated at the saved event times, between force samples.
    # Closest-point hover keeps their exact timestamps separate from signal times.
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Time (s)", showspikes=True)
    fig.update_yaxes(title="Vertical force (N)", showspikes=True)
    return style(fig, 305 if preview else 390)


def movement_trace(movement: pd.DataFrame, side: str, start: float) -> go.Figure:
    p = _theme.get()
    # Plotly synchronizes hover across panels only when they share the same x
    # axis ID. Matching four independent time axes would link only their zoom.
    fig = go.Figure()
    fig.update_layout(
        grid={"subplots": [["xy"], ["xy2"], ["xy3"], ["xy4"]], "ygap": 0.15},
        hoversubplots="axis",
        xaxis={"anchor": "y4"},
        yaxis={"title": "Height (m)"},
        yaxis2={"title": "Angle (°)"},
        yaxis3={"title": "Velocity (m/s)"},
        yaxis4={"title": "Accel. (m/s²)"},
    )
    signals = [
        ("heel_height", "Heel", "%{y:.3f} m", p.teal, "y"),
        ("toe_height", "Forefoot", "%{y:.3f} m", p.violet, "y"),
        ("knee_angle", "Knee", "%{y:.1f}°", p.ink, "y2"),
        ("ankle_vy", "Ankle", "%{y:.2f} m/s", p.teal, "y3"),
        ("foot_ay", "Foot", "%{y:.1f} m/s²", p.blue, "y4"),
    ]
    for key, name, value, color, axis in signals:
        trace = line(
            movement.time, movement[f"{side}_{key}"], name, color, 1.8, value=value
        )
        trace.update(xaxis="x", yaxis=axis)
        if key == "toe_height":
            trace.line.dash = "dash"
        fig.add_trace(trace)
    _time_axis(fig, start, min(start + 3, movement.time.max()))
    fig.update_yaxes(nticks=4)
    return style(fig, 570)


def _states(series: pd.Series) -> pd.Series:
    return series.map({0: "Flight", 1: "Contact"}).fillna("Unavailable")


def contacts(
    movement: pd.DataFrame, start: float, probability: bool = False
) -> go.Figure:
    p = _theme.get()
    fig = go.Figure()
    if probability:
        fig.add_trace(
            line(
                movement.time,
                movement.probability,
                "Contact probability",
                p.blue,
                value="%{y:.4f}",
            )
        )
        reference = line(
            movement.time,
            movement.reference,
            "Force reference",
            p.ink,
            1.5,
            value="%{text}",
        )
        reference.update(
            line_shape="hv", line_dash="dash", text=_states(movement.reference)
        )
        fig.add_trace(reference)
        fig.update_yaxes(title="Probability", range=[-0.05, 1.05])
    else:
        labels = {"reference": "Force", **METHODS}
        for i, (key, label) in enumerate(labels.items()):
            trace = line(
                movement.time,
                movement[key] * 0.63 - i,
                label,
                p.method(key),
                value="%{text}",
            )
            trace.update(
                line_shape="hv",
                customdata=movement[key],
                text=_states(movement[key]),
            )
            fig.add_trace(trace)
        fig.update_yaxes(
            tickvals=0.3 - np.arange(len(labels)),
            ticktext=list(labels.values()),
            showgrid=False,
        )
        fig.update_layout(showlegend=False)
    _time_axis(fig, start, min(start + 2, movement.time.max()))
    return style(fig, 275)


def scored_start(movement: pd.DataFrame) -> float:
    """Start at the evaluation window, leaving boundary frames available on zoom out."""
    if "scored" in movement and movement.scored.any():
        return movement.loc[movement.scored.astype(bool), "time"].min()
    return movement.time.min()


def learning(history: pd.DataFrame, best_epoch: int | None) -> go.Figure:
    p = _theme.get()
    fig = go.Figure()
    for key, name, color, symbol, dash in [
        ("loss", "Training", p.blue, "circle", "solid"),
        ("val_loss", "Validation", p.ink, "diamond", "dash"),
    ]:
        trace = line(history.epoch, history[key], name, color, value="%{y:.5f}")
        trace.update(
            mode="lines+markers",
            line_dash=dash,
            marker={
                "color": color,
                "symbol": symbol,
                "size": 7,
                "line": {"color": p.surface, "width": 1},
            },
        )
        fig.add_trace(trace)
    if best_epoch is not None:
        fig.add_vline(
            x=best_epoch,
            layer="below",
            line={"color": p.amber, "width": 1.4, "dash": "dot"},
            annotation_text=f"Best · {best_epoch}",
            annotation_position="top left"
            if best_epoch >= history.epoch.max()
            else "top right",
            annotation_font_color=p.amber,
            annotation_bgcolor=p.surface,
        )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        title="Epoch",
        tickmode="linear",
        dtick=max(1, len(history) // 10),
        showgrid=False,
        showspikes=True,
        unifiedhovertitle_text="Epoch %{x:d}",
    )
    fig.update_yaxes(title="Loss")
    return style(fig, 295)


def _box(name: str, color: str, symbol: str = "circle", **values) -> go.Box:
    """Retain Plotly's quartile and whisker readouts alongside individual outliers."""
    return go.Box(
        **values,
        name=name,
        line={"color": color, "width": 1.6},
        fillcolor=_tint(color, 0.15),
        marker={"color": color, "size": 5, "opacity": 0.65, "symbol": symbol},
        boxpoints="outliers",
        hoveron="boxes+points",
    )


def errors(events: pd.DataFrame, key: str) -> go.Figure:
    p = _theme.get()
    fig = go.Figure()
    for method, name in METHODS.items():
        selected = events.loc[events.method == method, key].dropna()
        if len(selected):
            fig.add_trace(_box(name, p.method(method), SYMBOLS[method], x=selected))
    fig.add_vline(
        x=0, line={"color": p.muted, "width": 1.3, "dash": "dot"}, layer="below"
    )
    fig.update_xaxes(title="Estimate − reference (ms)", hoverformat=".2f")
    fig.update_yaxes(showgrid=False)
    fig.update_layout(showlegend=False)
    return style(fig, 270)


def _method_color(rows: pd.DataFrame) -> str:
    p = _theme.get()
    if (
        "method" in rows
        and rows.method.nunique() == 1
        and rows.method.iloc[0] in METHODS
    ):
        return p.method(rows.method.iloc[0])
    return p.ink


def residuals(rows: pd.DataFrame) -> go.Figure:
    """Show paired contact-time errors grouped by participant."""
    p = _theme.get()
    fig = go.Figure()
    color = _method_color(rows)
    for person, group in rows.groupby("participant"):
        fig.add_trace(_box(str(person).zfill(3), color, y=group.gct_error_ms))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="Estimate − reference (ms)", hoverformat=".2f")
    fig.update_xaxes(title="Runner", type="category", showgrid=False)
    fig.add_hline(y=0, line_dash="dot", line_color=p.muted, layer="below")
    return style(fig)


def comparison(table: pd.DataFrame, group: str, metric: str, label: str) -> go.Figure:
    p = _theme.get()
    fig = go.Figure()
    score, _, units = SCORES[metric].partition(" (")
    value = "%{y:.4f}" if metric == "f1" else "%{y:.2f} " + units.rstrip(")")
    for method, name in METHODS.items():
        rows = table.loc[table.method == method].sort_values(group)
        if rows.empty:
            continue
        color = p.method(method)
        hover = f"{name}  <b>{value}</b><extra></extra>"
        if group == "rate_hz":
            fig.add_scatter(
                x=rows[group],
                y=rows[metric],
                name=name,
                mode="lines+markers",
                marker={"size": 8, "color": color, "symbol": SYMBOLS[method]},
                line={"color": color, "dash": DASHES[method], "width": 2},
                hovertemplate=hover,
            )
        else:
            fig.add_bar(
                x=rows[group].astype(str),
                y=rows[metric],
                marker_color=color,
                marker_pattern_shape={"position": "/", "rules": ".", "network": ""}[
                    method
                ],
                marker_pattern_fillmode="overlay",
                marker_pattern_bgcolor=color,
                marker_pattern_fgcolor=p.surface,
                marker_pattern_fgopacity=0.55,
                marker_pattern_solidity=0.12,
                marker_line_width=0.8,
                marker_line_color=color,
                name=name,
                hovertemplate=hover,
            )
    fig.update_layout(
        hovermode="x unified", barmode="group", bargap=0.28, bargroupgap=0.10
    )
    fig.update_xaxes(
        title=label,
        type="category" if group != "rate_hz" else "linear",
        tickvals=sorted(table[group].unique()) if group == "rate_hz" else None,
        showgrid=False,
        showspikes=group == "rate_hz",
        unifiedhovertitle_text=f"{score} · %{{x}}"
        + {"rate_hz": " Hz", "speed": " m/s"}.get(group, ""),
    )
    fig.update_yaxes(title=SCORES[metric], rangemode="tozero")
    return style(fig)


def agreement(pairs: pd.DataFrame, *, bland_altman: bool) -> go.Figure:
    """Show pooled step differences descriptively. Inference uses the study intervals."""
    p = _theme.get()
    ref, pred = pairs.ref_gct_ms, pairs.pred_gct_ms
    x, y = ((ref + pred) / 2, pred - ref) if bland_altman else (ref, pred)
    x_name, y_name = (
        ("Pair mean", "Difference") if bland_altman else ("Reference", "Estimate")
    )
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            showlegend=False,
            customdata=pairs.trial,
            marker={"size": 5, "color": _method_color(pairs), "opacity": 0.48},
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                f"{x_name}  %{{x:.2f}} ms<br>"
                f"{y_name}  %{{y:.2f}} ms<extra></extra>"
            ),
        )
    )
    if bland_altman:
        summary = paired_errors(ref, pred)
        for key, name in (
            ("loa_low", "Lower"),
            ("bias", "Bias"),
            ("loa_high", "Upper"),
        ):
            level = summary[key]
            color = p.ink if key == "bias" else p.amber
            fig.add_hline(
                y=level,
                line_color=color,
                line_width=1.4,
                line_dash="solid" if key == "bias" else "dash",
                annotation_text=f"{name} {level:+.1f}",
                annotation_position="top right",
                annotation_font_color=color,
                annotation_bgcolor=p.surface,
            )
        fig.update_xaxes(title="Pair mean (ms)")
        fig.update_yaxes(title="Estimate − reference (ms)")
    else:
        bounds = [min(ref.min(), pred.min()), max(ref.max(), pred.max())]
        fig.add_scatter(
            x=bounds,
            y=bounds,
            mode="lines",
            line={"color": p.ink, "dash": "dot", "width": 1.5},
            hoverinfo="skip",
            showlegend=False,
        )
        fig.update_xaxes(title="Reference (ms)")
        fig.update_yaxes(title="Estimate (ms)")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(showspikes=True)
    fig.update_yaxes(showspikes=True)
    return style(fig, 320)
