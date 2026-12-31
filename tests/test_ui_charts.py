"""Presentation regressions for the running4ever interactive plots."""

from contextvars import Context

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from dashboard import charts
from src.evaluation.metrics import errors as paired_errors


def test_theme_stays_in_render_context():
    dark = Context()
    light = Context()
    dark.run(charts.set_theme, True)
    light.run(charts.set_theme, False)
    first = dark.run(charts.style, go.Figure())
    second = light.run(charts.style, go.Figure())
    assert first.layout.plot_bgcolor == "#16181B"
    assert second.layout.plot_bgcolor == "#FFFFFF"
    assert first.layout.xaxis.gridcolor != second.layout.xaxis.gridcolor
    assert first.layout.font.color != second.layout.font.color
    assert "sendChartToCloud" in first.layout.modebar.remove
    assert dark.run(charts.style, go.Figure()).layout == first.layout


def test_force_preserves_every_sample_and_event():
    time = np.arange(9001) / 300
    force = pd.DataFrame({"time": time, "raw_n": time * 4, "force_n": time * 3})
    force.loc[4567, "force_n"] = 1234.56
    steps = pd.DataFrame({"strike": [0.1213, 0.444], "toe_off": [0.351, 0.693]})
    fig = charts.force_trace(force, steps, 21.0, raw=True, focus=steps.iloc[1])
    for trace, key in zip(fig.data, ("raw_n", "force_n")):
        np.testing.assert_array_equal(trace.x, time)
        np.testing.assert_array_equal(trace.y, force[key])
    strike, toe_off = fig.data[2:]
    assert strike.marker.symbol != toe_off.marker.symbol
    for trace, key in ((strike, "strike"), (toe_off, "toe_off")):
        np.testing.assert_array_equal(trace.x, steps[key])
        np.testing.assert_array_equal(
            trace.y, np.interp(steps[key], time, force.force_n)
        )
    threshold, interval = fig.layout.shapes
    assert threshold.y0 == threshold.y1 == 21.0
    assert (interval.x0, interval.x1) == (0.444, 0.693)
    preview = charts.force_trace(force, pd.DataFrame(), np.nan, preview=True)
    assert len(preview.data) == 1 and not preview.layout.shapes
    assert preview.layout.xaxis.range == (0, 2)
    np.testing.assert_array_equal(preview.data[0].y, force.force_n)


def test_movement_time_cursor_and_highlight_span_all_panels():
    cols = ["heel_height", "toe_height", "knee_angle", "ankle_vy", "foot_ay"]
    data = pd.DataFrame({"time": [0, 0.01, 0.02, 0.03]})
    for i, name in enumerate(cols):
        data[f"R_{name}"] = data.time * (i + 1)
    fig = charts.movement_trace(data, "R", 0)
    assert fig.layout.hoversubplots == "axis"
    assert len({trace.xaxis for trace in fig.data}) == 1
    assert len({trace.yaxis for trace in fig.data}) == 4
    for trace, name in zip(fig.data, cols, strict=True):
        np.testing.assert_array_equal(trace.x, data.time)
        np.testing.assert_array_equal(trace.y, data[f"R_{name}"])
    assert charts.highlight(fig, 0.005, 0.02, 0.003, 0.029) is fig
    assert fig.layout.xaxis.range == (0.003, 0.029)
    interval = fig.layout.shapes[0]
    assert interval.yref == "paper"
    assert (interval.x0, interval.x1) == (0.005, 0.02)


def test_contact_lanes_keep_binary_data_and_network_probability_separate():
    data = pd.DataFrame(
        {
            "time": [0, 0.01, 0.02],
            "reference": [0, 1, 0],
            "network": [0, 1, 1],
            "position": [1, 1, 0],
            "rules": [0, 0, 1],
            "probability": [0.001234, 0.876543, 0.999998],
        }
    )
    fig = charts.contacts(data, 0)
    for i, key in enumerate(("reference", *charts.METHODS)):
        trace = fig.data[i]
        np.testing.assert_array_equal(trace.customdata, data[key])
        np.testing.assert_array_equal(trace.y, data[key] * 0.63 - i)
        assert trace.line.color == charts.COLORS[key]
        assert trace.line.shape == "hv"
        assert set(trace.text) == {"Contact", "Flight"}
    charts.highlight(fig, None, None, 0.01, 0.02)
    assert not fig.layout.shapes
    assert fig.layout.xaxis.range == (0.01, 0.02)
    probability = charts.contacts(data, 0, probability=True)
    np.testing.assert_array_equal(probability.data[0].y, data.probability)
    np.testing.assert_array_equal(probability.data[1].y, data.reference)


def test_learning_marks_saved_epoch_and_retains_losses():
    history = pd.DataFrame(
        {"epoch": [1, 2, 3], "loss": [0.45, 0.3, 0.23], "val_loss": [0.4, 0.33, 0.35]}
    )
    fig = charts.learning(history, 2)
    assert fig.layout.shapes[0].x0 == 2
    for trace, column in zip(fig.data, ["loss", "val_loss"], strict=True):
        np.testing.assert_array_equal(trace.x, history.epoch)
        np.testing.assert_array_equal(trace.y, history[column])
    assert not charts.learning(history, None).layout.shapes


@pytest.mark.parametrize("field", ["rate_hz", "condition"])
def test_experiment_order_retains_missing_values_and_zero(field):
    data = pd.DataFrame(
        {
            "method": ["network", "network", "network", "rules"],
            "rate_hz": [120, 60, 30, 60],
            "condition": ["c", "b", "a", "b"],
            "gct_mae_ms": [np.nan, 0.0, 13.111111, 11.1],
        }
    )
    fig = charts.comparison(data, field, "gct_mae_ms", "Experiment")
    network = next(trace for trace in fig.data if trace.name == "Network")
    np.testing.assert_array_equal(network.y, [13.111111, 0.0, np.nan])
    np.testing.assert_array_equal(network.x, sorted(data[field].unique()))
    assert network.marker.color == charts.COLORS["network"]


def test_agreement_and_boxplots_retain_pooled_measurements():
    data = pd.DataFrame(
        {
            "trial": ["A", "A", "B"],
            "participant": [1, 1, 2],
            "method": ["rules"] * 3,
            "ref_gct_ms": [223.123, 230.123, 204.512],
            "pred_gct_ms": [230.553, 230.123, 198.45],
        }
    )
    ref, pred = data.ref_gct_ms, data.pred_gct_ms
    data["gct_error_ms"] = pred - ref
    summary = paired_errors(ref, pred)
    bland = charts.agreement(data, bland_altman=True)
    np.testing.assert_array_equal(bland.data[0].x, (ref + pred) / 2)
    np.testing.assert_array_equal(bland.data[0].y, pred - ref)
    assert [s.y0 for s in bland.layout.shapes] == [
        summary[k] for k in ("loa_low", "bias", "loa_high")
    ]
    paired = charts.agreement(data, bland_altman=False)
    np.testing.assert_array_equal(paired.data[0].x, ref)
    np.testing.assert_array_equal(paired.data[0].y, pred)
    np.testing.assert_array_equal(paired.data[1].x, paired.data[1].y)
    errors = charts.errors(data, "gct_error_ms")
    np.testing.assert_array_equal(errors.data[0].x, pred - ref)
    grouped = charts.residuals(data)
    np.testing.assert_array_equal(
        np.concatenate([t.y for t in grouped.data]), pred - ref
    )
