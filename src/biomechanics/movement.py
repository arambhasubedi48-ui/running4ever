"""Offline, single-leg sagittal kinematics and two force-independent detectors."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, sosfiltfilt

LANDMARKS = ("hip", "knee", "ankle", "heel", "toe")


def _times(t: np.ndarray, n: int) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    if t.shape != (n,) or n < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Need at least three finite, increasing times, one per frame")
    return t


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Internal angle ABC in degrees, for arrays with coordinate axis last."""
    u, v = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    lu, lv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    if np.any((lu <= 1e-8) | (lv <= 1e-8)) or not np.isfinite(lu + lv).all():
        raise ValueError("Joint angle undefined for missing or zero-length segments")
    cosine = np.sum(u * v, axis=-1) / (lu * lv)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def smooth_points(
    t: np.ndarray,
    points: Mapping[str, np.ndarray],
    *,
    cutoff_hz: float | None = 12.0,
    max_gap_s: float = 0.10,
) -> dict[str, np.ndarray]:
    """Repair short interior gaps, filter on a uniform grid, restore sample times."""
    t = _times(t, len(t))
    dt = np.median(np.diff(t))
    if (
        not np.isfinite(max_gap_s)
        or max_gap_s < 0
        or np.max(np.diff(t)) > dt + max_gap_s + 1e-9
    ):
        raise ValueError("Invalid gap setting or long gap in timestamps")
    if missing := set(LANDMARKS) - points.keys():
        raise ValueError(f"Missing landmarks: {sorted(missing)}")
    count = 1 + round((t[-1] - t[0]) / dt)
    if count > 2 * len(t):
        raise ValueError("Sampling is too irregular for trajectory filtering")
    grid = np.linspace(t[0], t[-1], count)
    if cutoff_hz is not None:
        if not np.isfinite(cutoff_hz) or cutoff_hz <= 0:
            raise ValueError("cutoff_hz must be positive or None")
        fs = (len(grid) - 1) / (grid[-1] - grid[0])
        sos = butter(3, min(cutoff_hz, 0.40 * fs), fs=fs, output="sos")
    result = {}
    for name in LANDMARKS:
        xy = np.asarray(points[name], dtype=float)
        if xy.shape != (len(t), 2):
            raise ValueError(f"{name} must have shape (n_frames, 2)")
        valid = np.isfinite(xy).all(axis=1)
        if not (valid[0] and valid[-1]) or valid.mean() < 0.8:
            raise ValueError(f"{name} missing at a boundary or in over 20% of frames")
        if np.max(np.diff(t[valid])) > dt + max_gap_s + 1e-9:
            raise ValueError(f"Long gap in {name}")
        target = grid if cutoff_hz is not None else t
        filled = np.column_stack(
            [np.interp(target, t[valid], col[valid]) for col in xy.T]
        )
        if cutoff_hz is not None:
            filtered = sosfiltfilt(sos, filled, axis=0, padlen=min(12, len(grid) - 1))
            filled = np.column_stack([np.interp(t, grid, col) for col in filtered.T])
        result[name] = filled
    return result


def features(
    t: np.ndarray,
    points: Mapping[str, np.ndarray],
    *,
    cutoff_hz: float | None = 12.0,
    max_gap_s: float = 0.10,
) -> pd.DataFrame:
    """One row per time (seconds). Input positions in metres, +x forward, +y up."""
    t = _times(t, len(t))
    clean = smooth_points(t, points, cutoff_hz=cutoff_hz, max_gap_s=max_gap_s)
    hip, knee, ankle, heel, toe = (clean[name] for name in LANDMARKS)
    foot = (heel + toe) / 2
    leg_length = np.median(
        np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - ankle, axis=1)
    )
    if np.any(np.linalg.norm(toe - heel, axis=1) <= 1e-8):
        raise ValueError("Foot direction undefined for coincident heel and toe")
    knee_angle = joint_angle(hip, knee, ankle)
    dx, dy = (toe - heel).T
    foot_angle = np.rad2deg(np.unwrap(np.arctan2(dy, dx)))

    def velocity(x: np.ndarray) -> np.ndarray:
        return np.gradient(x, t, axis=0, edge_order=2)

    def height(x: np.ndarray) -> np.ndarray:
        return x[:, 1] - np.percentile(x[:, 1], 5)

    heel_h, toe_h = height(heel), height(toe)
    foot_x, foot_y = foot[:, 0] - hip[:, 0], (heel_h + toe_h) / 2
    ankle_v, foot_v = velocity(ankle), velocity(foot)
    foot_a = velocity(foot_v)
    result = pd.DataFrame(
        {
            "heel_height": heel_h,
            "toe_height": toe_h,
            "ankle_height": height(ankle),
            "foot_x": foot_x,
            "foot_y": foot_y,
            "ankle_vx": ankle_v[:, 0],
            "ankle_vy": ankle_v[:, 1],
            "foot_vx": foot_v[:, 0],
            "foot_vy": foot_v[:, 1],
            "foot_ax": foot_a[:, 0],
            "foot_ay": foot_a[:, 1],
            "knee_angle": knee_angle,
            "foot_angle": foot_angle,
            "knee_omega": velocity(knee_angle),
            "foot_omega": velocity(foot_angle),
            "foot_height_norm": foot_y / leg_length,
            "foot_x_norm": foot_x / leg_length,
            "foot_vy_norm": foot_v[:, 1] / leg_length,
        }
    )
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite kinematics")
    return result


def _contacts(
    t: np.ndarray,
    score: np.ndarray,
    release: float,
    min_contact: float,
    min_flight: float,
    max_contact: float,
) -> np.ndarray:
    """Enter above zero, exit below release. Keep only observed complete contacts."""
    t = _times(t, len(score))
    if not np.isfinite(score).all():
        raise ValueError("Missing movement evidence")
    if not (0 < min_contact <= max_contact and min_flight >= 0):
        raise ValueError("Invalid contact or flight durations")
    in_contact = score[0] >= 0
    start = None  # A recording can begin mid-stance.
    last_off = -np.inf
    pairs = []
    rises = (score[:-1] < 0) & (score[1:] >= 0)
    falls = (score[:-1] >= release) & (score[1:] < release)
    for i in np.flatnonzero(rises | falls):
        if in_contact != bool(falls[i]):
            continue
        level = release if in_contact else 0.0
        fraction = (level - score[i]) / (score[i + 1] - score[i])
        crossing = t[i] + fraction * (t[i + 1] - t[i])
        if not in_contact:
            if crossing - last_off >= min_flight:
                start, in_contact = crossing, True
        else:
            if start is None:
                last_off = crossing
            elif crossing - start >= min_contact:
                if crossing - start <= max_contact:
                    pairs.append((start, crossing))
                last_off = crossing
            in_contact = False
    return np.asarray(pairs, dtype=float).reshape(-1, 2)


def position(
    t: np.ndarray,
    frame: pd.DataFrame,
    *,
    threshold: float = 0.020,
    min_contact: float = 0.08,
    min_flight: float = 0.18,
    max_contact: float = 0.50,
) -> np.ndarray:
    """A. Either endpoint of the foot falls within a fixed clearance (metres)."""
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Expected a positive clearance in metres")
    low = np.minimum(frame["heel_height"], frame["toe_height"]).to_numpy()
    return _contacts(t, threshold - low, 0.0, min_contact, min_flight, max_contact)


def rules(
    t: np.ndarray,
    frame: pd.DataFrame,
    *,
    sensitivity: float = 1.0,
    min_contact: float = 0.08,
    min_flight: float = 0.18,
    max_contact: float = 0.50,
) -> np.ndarray:
    """B. A low foot, braking, knee extension and nearby minima favor support."""
    t = _times(t, len(frame))
    if not np.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("Expected a positive sensitivity multiplier")
    low = np.minimum(frame["heel_height"], frame["toe_height"]).to_numpy()
    vertical = frame["ankle_vy"].to_numpy()
    acceleration = frame["foot_ay"].to_numpy()
    pitch = frame["foot_angle"].to_numpy()
    knee = frame["knee_angle"].to_numpy()
    # Robust trial scales with floors for low-excursion and near-static footage.
    clearance = sensitivity * np.clip(0.08 * np.percentile(low, 90), 0.012, 0.030)
    speed = max(np.percentile(np.abs(vertical), 90), 0.5)
    accel = max(np.percentile(np.abs(acceleration), 90), 5.0)
    radius = max(1, round(0.04 / np.median(np.diff(t))))
    local_min = minimum_filter1d(low, size=2 * radius + 1, mode="nearest")
    near_min = np.clip(1 - (low - local_min) / clearance, 0, 1)
    braking = np.clip(acceleration / accel, 0, 1)
    extension = np.clip((knee - np.median(knee)) / 30, -1, 1)
    steep = np.clip(np.abs(pitch) / 45, 0, 1)
    # A weighted heuristic, not a probability. Fast ascent around push-off
    # should overcome the lag introduced by the toe remaining near the belt.
    moving = np.clip((np.abs(vertical) + np.maximum(vertical, 0)) / speed, 0, 2)
    score = (
        1
        - low / clearance
        - 0.75 * moving
        - 0.3 * steep
        + 0.15 * braking
        + 0.15 * near_min
        + 0.1 * extension
    )
    return _contacts(t, score, -0.15, min_contact, min_flight, max_contact)
