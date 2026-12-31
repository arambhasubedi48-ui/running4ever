"""Analytic and synthetic examples only. No estimates of research accuracy."""

import numpy as np
import pandas as pd
import pytest

from src.biomechanics.movement import (
    features,
    joint_angle,
    position,
    rules,
    smooth_points,
)


def trajectories(t):
    # A rigid vertical leg translated on a known parabola.
    ankle = np.column_stack((2 * t, 0.12 + t**2))
    return {
        "hip": ankle + [0, 1],
        "knee": ankle + [0, 0.5],
        "ankle": ankle,
        "heel": ankle + [-0.1, -0.1],
        "toe": ankle + [0.2, -0.1],
    }


def test_joint_geometry():
    np.testing.assert_allclose(
        joint_angle([[2, 0], [1, 0]], [[0, 0], [0, 0]], [[0, 1], [-2, 0]]),
        [90, 180],
    )
    with pytest.raises(ValueError, match="zero-length"):
        joint_angle([1, 0], [1, 0], [2, 0])


def test_derivatives_and_heights():
    t = np.linspace(0, 1, 101)
    frame = features(t, trajectories(t), cutoff_hz=None)
    assert frame.shape == (101, 18)
    np.testing.assert_allclose(frame.foot_vx, 2)
    np.testing.assert_allclose(frame.ankle_vy, 2 * t, atol=1e-10)
    np.testing.assert_allclose(frame.foot_ay, 2)
    np.testing.assert_allclose(frame.foot_x_norm, 0.05)
    np.testing.assert_allclose(frame.knee_angle, 180)
    np.testing.assert_allclose(np.percentile(frame.toe_height, 5), 0, atol=1e-10)


def test_angle_wrap_does_not_create_false_angular_velocity():
    t = np.linspace(0, 1, 101)
    points = trajectories(t)
    rotation = np.deg2rad(170 + 20 * t)
    points["toe"] = points["heel"] + 0.25 * np.column_stack(
        (np.cos(rotation), np.sin(rotation))
    )
    frame = features(t, points, cutoff_hz=None)
    np.testing.assert_allclose(frame.foot_omega, 20)


def test_short_gaps_noise_reduction_and_rejection():
    t = np.arange(200) / 100
    points = trajectories(t)
    x = points["toe"][:, 0]
    x += 0.01 * (-1.0) ** np.arange(len(t))
    points["ankle"][50:53] = np.nan
    clean = smooth_points(t, points)
    assert np.isnan(points["ankle"][51, 0])  # Raw input is preserved.
    assert np.isfinite(clean["ankle"]).all()
    assert np.std(clean["toe"][10:-10, 0] - 2 * t[10:-10]) < 0.001
    points["ankle"][50:61] = np.nan
    with pytest.raises(ValueError, match="gap"):
        features(t, points)
    points["ankle"][0] = np.nan
    with pytest.raises(ValueError, match="boundary"):
        features(t, points)
    with pytest.raises(ValueError, match="increasing"):
        features(t[::-1], points)


@pytest.mark.parametrize("fs", [15, 30, 60, 120, 250])
def test_complete_stances_under_resampling(fs):
    t = np.arange(3 * fs) / fs
    points = trajectories(t)
    height = 0.13 * np.maximum(0, np.sin(2 * np.pi * t / 0.6))
    for point in points.values():
        point[:, 1] += height - t**2
    frame = features(t, points)
    for method in (position, rules):
        pairs = method(t, frame)
        assert pairs.shape == (4, 2)
        np.testing.assert_allclose(pairs[:, 0], [0.3, 0.9, 1.5, 2.1], atol=0.06)
        np.testing.assert_allclose(pairs[:, 1], [0.6, 1.2, 1.8, 2.4], atol=0.06)


def test_censored_short_and_refractory_contacts():
    t = np.arange(200) / 100
    height = np.full_like(t, 0.08)
    for start, end in [(0, 15), (40, 42), (55, 80), (83, 100), (160, 200)]:
        height[start:end] = 0.0
    frame = pd.DataFrame({"heel_height": height, "toe_height": height + 0.02})
    np.testing.assert_allclose(position(t, frame), [[0.5475, 0.7925]])
    assert position(t, frame, max_contact=0.21).shape == (0, 2)
    with pytest.raises(ValueError, match="positive"):
        position(t, frame, threshold=0)
