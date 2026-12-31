"""Chronological one-to-one event alignment and a greedy comparator."""

import numpy as np


def _events(times) -> np.ndarray:
    a = np.asarray(times, float)
    if a.ndim != 1 or not np.isfinite(a).all() or np.any(np.diff(a) < 0):
        raise ValueError("Events must be finite and chronological")
    return a


def match_events(reference, predicted, *, tolerance=0.1, miss_cost=1.0, false_cost=1.0):
    """Align times in seconds, returning index pairs with None for unmatched events."""
    r, p = _events(reference), _events(predicted)
    if min(tolerance, miss_cost, false_cost) <= 0:
        raise ValueError("Costs and tolerance must be positive")
    n, m = len(r), len(p)
    cost = np.zeros((n + 1, m + 1))
    cost[:, 0] = np.arange(n + 1) * miss_cost
    cost[0, :] = np.arange(m + 1) * false_cost
    parent = np.zeros_like(cost, dtype=np.int8)
    parent[1:, 0] = 1
    parent[0, 1:] = 2
    distances = abs(r[:, None] - p) / tolerance
    distances[distances > 1 + 1e-12] = np.inf
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = (
                cost[i - 1, j - 1] + distances[i - 1, j - 1],
                cost[i - 1, j] + miss_cost,
                cost[i, j - 1] + false_cost,
            )
            best = min(options)
            cost[i, j] = best
            parent[i, j] = options.index(best)
    pairs = []
    i, j = n, m
    while i or j:
        move = parent[i, j]
        pairs.append((i - 1 if move != 2 else None, j - 1 if move != 1 else None))
        i -= int(move != 2)
        j -= int(move != 1)
    return pairs[::-1]


def nearest_neighbor(reference, predicted, *, tolerance=0.1):
    """Greedy nearest unused candidate. Can sacrifice later or chronological matches."""
    r, p = _events(reference), _events(predicted)
    if tolerance <= 0:
        raise ValueError("Expected positive tolerance")
    used = np.zeros(len(p), bool)
    pairs = []
    for i, x in enumerate(r):
        distances = np.where(used, np.inf, abs(p - x))
        if len(p) and distances.min() <= tolerance + 1e-12:
            j = int(distances.argmin())
            used[j] = True
            pairs.append((i, j))
        else:
            pairs.append((i, None))
    return pairs + [(None, int(j)) for j in np.flatnonzero(~used)]
