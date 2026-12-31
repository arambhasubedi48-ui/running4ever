"""Convert confidence-screened image coordinates to sagittal-plane estimates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.biomechanics.movement import (
    LANDMARKS,
    features,
    position,
    rules,
    smooth_points,
)
from src.vision.capture import Recording


@dataclass(frozen=True)
class Settings:
    side: str
    direction: str
    confidence: float = 0.5
    floor: list[float] | None = None
    pixels_per_m: float | None = None
    assumed_leg_m: float = 0.90
    min_segment_s: float = 1.2
    max_gap_s: float = 0.1
    cutoff_hz: float = 8.0
    threshold: float = 0.020
    sensitivity: float = 1.0

    def __post_init__(self):
        if not {self.side, self.direction} <= {"left", "right"}:
            raise ValueError(
                "Supply the anatomical leg and running direction (left or right)"
            )
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        for value in (
            self.assumed_leg_m,
            self.min_segment_s,
            self.cutoff_hz,
            self.threshold,
            self.sensitivity,
            self.pixels_per_m,
        ):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(
                    "Scale, durations, cutoff and thresholds must be positive"
                )
        if not np.isfinite(self.max_gap_s) or self.max_gap_s < 0:
            raise ValueError("Gap limit must be nonnegative")


def landmark_ids(side: str) -> range:
    """MediaPipe's anatomical leg indices, ordered as LANDMARKS."""
    return range(23 if side == "left" else 24, 33, 2)


def calibrate(pixels: np.ndarray, settings: Settings) -> tuple[np.ndarray, dict]:
    """Rotate into the belt frame, invert image y, scale and optionally flip x."""
    if not np.isfinite(pixels).all(axis=(1, 2)).any():
        raise ValueError("No complete pose above the confidence cutoff")
    line = settings.floor
    if line is None:
        floor_y = np.nanpercentile(np.maximum(pixels[:, 3, 1], pixels[:, 4, 1]), 95)
        line = [0, floor_y, 1, floor_y]
    a, b = np.asarray(line, float).reshape(2, 2)
    if not np.isfinite(line).all() or b[0] <= a[0]:
        raise ValueError("Mark two finite floor points from left to right")
    ex = (b - a) / np.linalg.norm(b - a)
    ey = np.array([ex[1], -ex[0]])
    thigh = np.linalg.norm(pixels[:, 0] - pixels[:, 1], axis=1)
    shin = np.linalg.norm(pixels[:, 1] - pixels[:, 2], axis=1)
    median_leg = np.nanmedian(thigh + shin)
    if median_leg <= 0:
        raise ValueError("Cannot calibrate with zero projected leg length")
    scale = settings.pixels_per_m or median_leg / settings.assumed_leg_m
    if settings.direction == "left":
        ex = -ex
    metres = (pixels - a) @ np.column_stack((ex, ey)) / scale
    return metres, {
        "floor_px": [float(x) for x in line],
        "floor_source": "manual"
        if settings.floor is not None
        else "horizontal foot envelope",
        "pixels_per_m": float(scale),
        "scale_source": "manual"
        if settings.pixels_per_m
        else "assumed projected leg length",
        "median_leg_px": float(median_leg),
    }


def _segments(t: np.ndarray, valid: np.ndarray, settings: Settings):
    """Never bridge a long occlusion or a recording pause, even with valid endpoints."""
    observed = np.flatnonzero(valid)
    dt = np.median(np.diff(t))
    breaks = np.flatnonzero(np.diff(t[observed]) > settings.max_gap_s + dt + 1e-9)
    for group in np.split(observed, breaks + 1):
        if len(group) >= 3:
            yield slice(group[0], group[-1] + 1)


def analyze(
    recording: Recording, settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return raw landmarks, aligned movements, complete contacts and quality information."""
    t = recording.times
    if len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected at least three increasing frame timestamps")
    selected = recording.poses[:, landmark_ids(settings.side)]
    accepted = np.isfinite(selected).all(axis=2) & (
        selected[:, :, 2] >= settings.confidence
    )
    pixels = np.where(accepted[:, :, None], selected[:, :, :2], np.nan)
    valid = accepted.all(axis=1)
    raw = pd.DataFrame(
        {
            "frame": recording.first_frame + np.arange(len(t)),
            "time_s": t,
            "complete": valid,
        }
    )
    for i, name in enumerate(LANDMARKS):
        raw[f"{name}_px"], raw[f"{name}_py"], raw[f"{name}_confidence"] = selected[
            :, i
        ].T
    positions, quality = calibrate(pixels, settings)
    frames, contacts, rejected = [], [], []
    for region in _segments(t, valid, settings):
        times = t[region]
        if times[-1] - times[0] < settings.min_segment_s:
            rejected.append([float(times[0]), float(times[-1]), "too short"])
            continue
        if valid[region].mean() < 0.8:
            rejected.append(
                [float(times[0]), float(times[-1]), "over 20% incomplete poses"]
            )
            continue
        points = {name: positions[region, i] for i, name in enumerate(LANDMARKS)}
        try:
            cleaned = smooth_points(
                times,
                points,
                cutoff_hz=settings.cutoff_hz,
                max_gap_s=settings.max_gap_s,
            )
            frame = features(
                times, cleaned, cutoff_hz=None, max_gap_s=settings.max_gap_s
            )
        except ValueError as exc:
            rejected.append([float(times[0]), float(times[-1]), str(exc)])
            continue
        for name, xy in cleaned.items():
            frame[f"{name}_x_m"], frame[f"{name}_y_m"] = xy.T
        segment = len(frames) + 1
        frame["segment"] = segment
        for method, pairs in (
            ("position", position(times, frame, threshold=settings.threshold)),
            ("rules", rules(times, frame, sensitivity=settings.sensitivity)),
        ):
            state = np.zeros(len(times), dtype=int)
            for strike, off in pairs:
                state[(times >= strike) & (times < off)] = 1
                contacts.append((segment, method, strike, off, off - strike))
            frame[method + "_contact"] = state
        frame.index = raw.index[region]
        frames.append(frame)
    if not frames:
        raise ValueError(
            f"No reliable segments. Check occlusions, side or crop. {rejected[:3]}"
        )
    motion = raw[["frame", "time_s", "complete"]].join(pd.concat(frames))
    # A projected toe behind the heel can occur in swing. Flag these frames
    # for visual inspection since occlusions and swapped identities can mimic it.
    motion["review_pitch"] = (motion.toe_x_m < motion.heel_x_m) & motion.segment.notna()
    events = pd.DataFrame(
        contacts, columns=["segment", "method", "strike_s", "toe_off_s", "gct_s"]
    )
    quality.update(
        {
            "frames": len(t),
            "complete_frames": int(valid.sum()),
            "analyzed_frames": int(motion.segment.count()),
            "interpolated_frames": int((~valid & motion.segment.notna()).sum()),
            "review_pitch_frames": int(motion.review_pitch.sum()),
            "segments": len(frames),
            "rejected_segments": rejected,
            "start_s": float(t[0]),
            "end_s": float(t[-1]),
            "clock": recording.clock,
            "substituted_timestamps": recording.fallback_frames,
            "max_interval_s": float(np.diff(t).max()),
            "median_fps": float(1 / np.median(np.diff(t))),
            "position_contacts": int((events.method == "position").sum()),
            "rules_contacts": int((events.method == "rules").sum()),
        }
    )
    return raw, motion, events, quality
