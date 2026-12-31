"""Clock checks, explicit externally supplied offsets and polyphase resampling."""

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.preprocessing.signals import differentiate


def validate_time(t, hz: float, tolerance: float = 1e-5) -> np.ndarray:
    """Return missing sample counts per interval. Reject jitter above tolerance."""
    t = np.asarray(t, float)
    if hz <= 0 or t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError("Invalid timestamps or rate")
    dt = np.diff(t)
    intervals = np.rint(dt * hz).astype(int)
    if (intervals < 1).any() or (np.abs(dt - intervals / hz) > tolerance).any():
        raise ValueError("Duplicate, reversed or off-grid timestamps")
    return intervals - 1


def align(t, x, target, *, offset_s: float, max_gap_s: float) -> np.ndarray:
    """Map t + offset into target clock. No extrapolation across unmatched tails."""
    clock = np.asarray(t, float) + offset_s
    y = np.asarray(x, float)
    target = np.asarray(target, float)
    if (
        clock.shape != y.shape
        or len(clock) < 2
        or not np.isfinite(clock + y).all()
        or (np.diff(clock) <= 0).any()
        or not np.isfinite(target).all()
        or (np.diff(target) <= 0).any()
    ):
        raise ValueError("Check clocks and input values")
    idx = np.clip(np.searchsorted(clock, target), 1, len(clock) - 1)
    result = np.interp(target, clock, y, left=np.nan, right=np.nan)
    across = (target > clock[idx - 1]) & (target < clock[idx])
    result[across & ((clock[idx] - clock[idx - 1]) > max_gap_s)] = np.nan
    return result


def resample(t, x, source_hz: int, target_hz: int):
    """Anti-alias using a symmetric FIR polyphase filter. Preserve the time origin."""
    if (
        validate_time(t, source_hz).any()
        or len(x) != len(t)
        or target_hz <= 0
        or not np.isfinite(x).all()
    ):
        raise ValueError("Resample finite, regularly spaced observations only")
    ratio = Fraction(target_hz, source_hz)
    y = resample_poly(x, ratio.numerator, ratio.denominator, axis=0, padtype="line")
    ts = t[0] + np.arange(len(y)) / target_hz
    keep = ts <= t[-1] + 1e-10
    return ts[keep], y[keep]


def check_synchrony(t, pelvis_y, tf, force, mass: float, *, offset_s: float) -> float:
    """Zero-shift correlation of 6 Hz pelvis acceleration and force/mass minus g.

    This surrogate dynamic check never searches for a better lag or uses events.
    """
    hz = 1 / np.median(np.diff(t))
    filt = butter(3, 6.0, fs=hz, output="sos")
    vertical = sosfiltfilt(filt, pelvis_y)
    acc = differentiate(t, differentiate(t, vertical))
    measured = align(tf, force / mass - 9.80665, t, offset_s=offset_s, max_gap_s=0.01)
    ok = np.isfinite(measured) & (t > t[0] + 0.25) & (t < t[-1] - 0.25)
    if ok.sum() < hz or not np.std(acc[ok]) or not np.std(measured[ok]):
        raise ValueError("Insufficient dynamic overlap to check synchronization")
    return float(np.corrcoef(acc[ok], sosfiltfilt(filt, measured[ok]))[0, 1])
