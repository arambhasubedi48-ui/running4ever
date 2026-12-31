"""Synthetic timing and kinetics fixtures with known mathematical answers."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src.biomechanics.force import (
    asymmetry,
    detect_contacts,
    process_force,
    state_at,
    step_metrics,
)


def test_subsample_and_hysteresis():
    t = np.arange(6) * 0.05
    force = [0, 40, 19, 18, 50, 0]
    assert_allclose(detect_contacts(t, force, off=10), [[0.025, 0.24]])
    assert_allclose(
        detect_contacts(t, force, min_contact=0.01, min_flight=0.0),
        [[0.025, 0.05 + 0.05 * 20 / 21], [0.15 + 0.05 * 2 / 32, 0.23]],
    )


def test_noise_flight_and_incomplete_edges():
    t = np.arange(1000) / 1000
    f = np.zeros_like(t)
    f[:100] = 500
    f[150:171] = 200
    f[300:500] = 600
    f[401:410] = 0
    f[700:] = 300
    f += np.random.default_rng(2).normal(0, 1, len(f))
    pairs = detect_contacts(t, f, min_flight=0.02)
    assert_allclose(pairs, [[0.299, 0.500]], atol=0.001)
    assert state_at([0, 0.1, 0.2, 0.3], [[0, 0.2], [0.1, 0.3]]).tolist() == [1, 1, 1, 0]
    assert detect_contacts(t, np.ones_like(t) * 100).shape == (0, 2)
    with pytest.raises(ValueError):
        detect_contacts(t, f, on=10, off=20)


def test_filter_baseline_body_weight():
    t = np.arange(900) / 300
    raw = np.where((t % 0.35) < 0.2, 1000, 0) + 8.0
    raw[200] = np.nan
    y, bw, b = process_force(t, raw, 50, cutoff_hz=30)
    assert b == 8
    assert_allclose(bw, y / (50 * 9.80665))
    assert np.isfinite(y).all()
    with pytest.raises(ValueError):
        process_force(t, raw + 120, 50, cutoff_hz=30)


def test_impulse_step_stride_and_asymmetry():
    t = np.arange(201) * 0.01
    x = np.ones_like(t) * 500
    start = np.arange(6) * 0.3
    pairs = np.column_stack([start, start + np.tile([0.2, 0.18], 3)])
    points = {}
    for s, sign in (("L", -1), ("R", 1)):
        foot = np.column_stack([t, sign * 0.2 * np.cos((t - 0.1) * np.pi / 0.3)])
        points[s] = {"heel": foot, "toe": foot}
    result = step_metrics(t, x, pairs, t, points)
    assert result.side.tolist() == list("LRLRLR")
    assert_allclose(result.impulse_ns, [100, 90] * 3)
    assert_allclose(result.step_ms.iloc[:-1], 300)
    assert_allclose(result.stride_ms.iloc[2:], 600)
    assert_allclose(result.flight_ms.iloc[:-1], [100, 120, 100, 120, 100])
    assert_allclose(asymmetry(result), 200 * 20 / 380)
    result.loc[1, "side"] = "?"
    assert np.isnan(asymmetry(result))
