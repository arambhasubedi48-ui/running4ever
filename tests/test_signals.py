"""Controlled numerical tests. These are not running measurements."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.ndimage import uniform_filter1d

from src.data.fukuchi import clocks, identify, project_cluster
from src.preprocessing.signals import (
    differentiate,
    fill_gaps,
    moving_average,
    outliers,
    rolling_stats,
)
from src.synchronization.timebase import align, check_synchrony, resample, validate_time


def test_moving_and_rolling():
    x = np.random.default_rng(5).normal(size=120)
    mean, sd = rolling_stats(x, 7)
    blocks = np.lib.stride_tricks.sliding_window_view(x, 7)
    assert_allclose(mean, blocks.mean(axis=1), atol=1e-14)
    assert_allclose(sd, blocks.std(axis=1))
    assert_allclose(
        moving_average(x, 7), uniform_filter1d(x, 7, mode="nearest"), atol=1e-14
    )
    assert outliers([1, 1, 1, 1, 7]).tolist() == [False] * 4 + [True]
    with pytest.raises(ValueError):
        moving_average(x, 2)


def test_derivative_against_numpy_nonuniform():
    t = np.array([0, 0.15, 0.2, 0.35, 0.42, 0.53])
    assert_allclose(differentiate(t, t * t), 2 * t, atol=1e-14)
    x = np.cos(3 * t)
    assert_allclose(differentiate(t, x), np.gradient(x, t, edge_order=2))


def test_gaps_and_clock_alignment():
    assert_allclose(fill_gaps([0, 1, 2], [1, np.nan, 3], 1), [1, 2, 3])
    for values in ([1, np.nan, np.nan, 4], [np.nan, 1, 2, 3]):
        with pytest.raises(ValueError):
            fill_gaps(np.arange(4), values, 1)
    assert_allclose(
        align([0, 1, 4], [0, 2, 8], [0, 1, 1.5, 2, 3, 5, 6], offset_s=1, max_gap_s=1.1),
        [np.nan, 0, 1, 2, np.nan, 8, np.nan],
        equal_nan=True,
    )
    assert validate_time([0, 0.01, 0.04], 100).tolist() == [0, 2]
    for times in ([0, 0], [0, 0.015], [1, 0], [0, np.nan]):
        with pytest.raises(ValueError):
            validate_time(times, 100)


@pytest.mark.parametrize("rate", [15, 30, 60, 120])
def test_antialiasing(rate):
    t = np.arange(1500) / 150
    new, y = resample(
        t, np.sin(2 * np.pi * 3 * t) + np.sin(2 * np.pi * 70 * t), 150, rate
    )
    assert len(new) == 10 * rate
    assert_allclose(y[rate:-rate], np.sin(2 * np.pi * 3 * new)[rate:-rate], atol=0.01)


def test_quality_check_never_optimizes_offset():
    t = np.arange(1500) / 150
    y = 0.04 * np.sin(2 * np.pi * 2 * t)
    force = 60 * (9.80665 - y * (4 * np.pi) ** 2)
    assert check_synchrony(t, y, t, force, 60, offset_s=0) > 0.99
    assert check_synchrony(t, y, t, force, 60, offset_s=0.25) < -0.99


def test_format_detection_and_clock_encodings(tmp_path):
    p = tmp_path / "unknown.txt"
    p.write_text("Time\tx\ty")
    with pytest.raises(ValueError):
        identify(p)
    index = np.arange(1, 901)
    for values, fmt in [
        (np.arange(450) / 150, "rounded"),
        (np.linspace(0, 3, 450), "inclusive"),
    ]:
        t, tf, label = clocks(values.round(3), index, 0.01)
        assert_allclose(t + 0.01, tf[::2])
        assert label == fmt
    with pytest.raises(ValueError):
        clocks(t, index[1:], 0.0)
    with pytest.raises(ValueError):
        clocks(t, index + 1, 0.0)


def test_rigid_projection_missing_one_marker():
    a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    target = np.array([[1, 1, 2]])
    b = np.stack([a @ rotation + 4, a @ rotation + 4])
    b[1, 3] = np.nan
    estimates = project_cluster(a, b, target)
    assert_allclose(estimates, np.stack([target @ rotation + 4] * 2))
