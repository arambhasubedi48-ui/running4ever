"""Small reference implementations for evenly and unevenly sampled signals."""

import numpy as np


def rolling_stats(x, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Trailing population mean and SD over full windows, O(n) prefix sums."""
    x = np.asarray(x, float)
    if x.ndim != 1 or not 1 <= width <= len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid rolling window or signal")

    def mean(values):
        sums = np.r_[0.0, values.cumsum()]
        return (sums[width:] - sums[:-width]) / width

    centered = x - x[0]
    mu = mean(centered)
    return mu + x[0], np.sqrt(np.maximum(0.0, mean(centered**2) - mu**2))


def moving_average(x, width: int) -> np.ndarray:
    """Centered odd window with edge replication."""
    if width < 1 or width % 2 == 0 or width > len(x):
        raise ValueError("Choose an odd width within the signal")
    return rolling_stats(np.pad(x, width // 2, mode="edge"), width)[0]


def outliers(x, scale: float = 6.0) -> np.ndarray:
    """Median absolute deviation flag. Do not delete physiological peaks by default."""
    x = np.asarray(x, float)
    delta = np.abs(x - np.median(x))
    return delta > scale * 1.4826 * np.median(delta)


def differentiate(t, x) -> np.ndarray:
    """Three-point central derivative with uneven spacing and one-sided ends."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    dt = np.diff(t)
    if (
        t.shape != x.shape
        or t.ndim != 1
        or len(t) < 3
        or np.any(dt <= 0)
        or not np.isfinite(t + x).all()
    ):
        raise ValueError("Expected finite paired samples on an increasing clock")
    slopes = np.diff(x) / dt
    mid = (dt[1:] * slopes[:-1] + dt[:-1] * slopes[1:]) / (dt[1:] + dt[:-1])
    return np.r_[2 * slopes[0] - mid[0], mid, 2 * slopes[-1] - mid[-1]]


def fill_gaps(t, values, max_missing: int) -> np.ndarray:
    """Linear interpolation restricted to short interior runs of nonfinite values."""
    t = np.asarray(t, float)
    x = np.asarray(values, float).copy()
    if (
        t.ndim != 1
        or t.shape != x.shape
        or not len(t)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected paired samples on an increasing clock")
    good = np.isfinite(x)
    if (
        not good[0]
        or not good[-1]
        or np.any(np.diff(np.flatnonzero(good)) > max_missing + 1)
    ):
        raise ValueError("Missing boundary or prolonged signal gap")
    x[~good] = np.interp(t[~good], t[good], x[good])
    return x
