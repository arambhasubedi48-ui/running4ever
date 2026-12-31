"""Vertical force preprocessing, contact detection and descriptive kinetics."""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from src.preprocessing.signals import fill_gaps
from src.synchronization.timebase import validate_time


def process_force(t, raw, mass: float, *, cutoff_hz: float):
    """Calibrate a positive-up running trace in N. Requires genuine flight samples."""
    fs = 1 / np.median(np.diff(t))
    if mass <= 0 or validate_time(t, fs).any():
        raise ValueError("Check sample spacing or body mass")
    y = fill_gaps(t, raw, 2)
    # Low-load mode around the lower decile excludes stance and negative spikes.
    center = np.percentile(y, 10)
    baseline = float(np.median(y[np.abs(y - center) <= 15]))
    if not np.isfinite(baseline) or abs(baseline) > 60:
        raise ValueError("Insufficient unloaded samples or implausible baseline")
    smooth = sosfiltfilt(butter(4, cutoff_hz, fs=fs, output="sos"), y - baseline)
    return smooth, smooth / (mass * 9.80665), baseline


def detect_contacts(t, force, *, on=20.0, off=20.0, min_contact=0.08, min_flight=0.025):
    """Threshold FSM with delayed release during short unloading and edge censoring."""
    t, x = np.asarray(t, float), np.asarray(force, float)
    if (
        t.ndim != 1
        or t.shape != x.shape
        or len(t) < 2
        or not np.isfinite(t + x).all()
        or (np.diff(t) <= 0).any()
        or on < off
        or min_contact <= 0
        or min_flight < 0
    ):
        raise ValueError("Check thresholds, durations and increasing paired samples")
    contact = x[0] >= on
    start = None
    intervals = []
    rises = (x[:-1] < on) & (x[1:] >= on)
    falls = (x[:-1] >= off) & (x[1:] < off)
    for i in np.flatnonzero(rises | falls):
        if contact != bool(falls[i]):
            continue
        threshold = off if contact else on
        cross = t[i] + (threshold - x[i]) / (x[i + 1] - x[i]) * (t[i + 1] - t[i])
        if contact:
            intervals.append((start, cross))
        elif intervals and cross - intervals[-1][1] < min_flight:
            start = intervals.pop()[0]
        else:
            start = cross
        contact = not contact
    # A still-active interval at EOF has no observed toe-off.
    return np.array(
        [(a, b) for a, b in intervals if a is not None and b - a >= min_contact],
        dtype=float,
    ).reshape(-1, 2)


def state_at(t, pairs):
    """Contact indicator under the half-open interval convention, including overlaps."""
    p = np.asarray(pairs).reshape(-1, 2)
    starts = np.searchsorted(np.sort(p[:, 0]), t, side="right")
    ends = np.searchsorted(np.sort(p[:, 1]), t, side="right")
    return (starts > ends).astype(int)


def step_metrics(t, force, pairs, marker_t, points):
    """Use mid-stance foot elevation only for descriptive side estimates."""
    rows = []
    last_side = {}
    for i, (strike, off) in enumerate(pairs):
        interior = (t > strike) & (t < off)
        times = np.r_[strike, t[interior], off]
        values = np.interp(times, t, force)
        heights = [
            np.interp(
                (strike + off) / 2,
                marker_t,
                (points[s]["heel"][:, 1] + points[s]["toe"][:, 1]) / 2,
            )
            for s in "LR"
        ]
        side = "LR"[np.argmin(heights)] if abs(heights[0] - heights[1]) > 0.04 else "?"
        stride = strike - last_side.get(side, np.nan)
        if side != "?":
            last_side[side] = strike
        step = pairs[i + 1, 0] - strike if i + 1 < len(pairs) else np.nan
        flight = pairs[i + 1, 0] - off if i + 1 < len(pairs) else np.nan
        rows.append(
            {
                "strike": strike,
                "toe_off": off,
                "gct_ms": 1000 * (off - strike),
                "flight_ms": 1000 * flight,
                "step_ms": 1000 * step,
                "stride_ms": 1000 * stride,
                "peak_n": max(values),
                "impulse_ns": np.trapezoid(values, times),
                "side": side,
            }
        )
    return pd.DataFrame(rows)


def asymmetry(steps):
    """Signed L minus R GCT normalized by their mean, only for alternating steps."""
    if (
        len(steps) < 6
        or "?" in steps.side.values
        or steps.side.eq(steps.side.shift()).any()
    ):
        return np.nan
    means = steps.groupby("side").gct_ms.mean()
    return 200 * (means.L - means.R) / (means.L + means.R)
