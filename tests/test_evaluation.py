import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

from src.evaluation.matching import match_events, nearest_neighbor
from src.evaluation.metrics import (
    aggregate,
    bootstrap,
    classification,
    errors,
    event_records,
)


def test_global_alignment_can_save_a_match():
    r, p = [0.1, 0.19], [0.02, 0.11]
    assert match_events(r, p) == [(0, 0), (1, 1)]
    assert nearest_neighbor(r, p) == [(0, 1), (1, None), (None, 0)]
    assert match_events([1], [1.08], miss_cost=0.2, false_cost=0.2) == [
        (None, 0),
        (0, None),
    ]
    assert match_events([], [1, 2]) == [(None, 0), (None, 1)]
    assert match_events([1], []) == [(0, None)]
    assert match_events([], []) == []
    assert match_events([1], [1.1]) == [(0, 0)]
    with pytest.raises(ValueError):
        match_events([1, 0.1], [0])


def test_duplicates_cannot_be_matched_twice():
    pairs = match_events([1, 2], [0.99, 1.01, 2.005])
    assert len(pairs) == 3 and [j for i, j in pairs] == [0, 1, 2]
    assert sum(i is None for i, j in pairs) == 1


def test_metrics_against_independent_functions():
    r = np.array([1, 2, 3, 4])
    p = np.array([1, 4, 7, 3])
    stats = errors(r, p)
    assert_allclose(stats["r"], pearsonr(r, p).statistic)
    assert_allclose(stats["mae"], cdist([r], [p], "cityblock")[0, 0] / 4)
    assert_allclose(stats["rmse"], cdist([r], [p], "euclidean")[0, 0] / 2)
    assert_allclose(stats["mse"], 21 / 4)
    assert_allclose(stats["bias"], 1.25)
    assert_allclose(stats["loa_high"], 1.25 + 1.96 * np.std(p - r, ddof=1))
    assert np.isnan(errors([1, 1], [2, 2])["r"])
    assert np.isnan(errors([], [])["mae"])
    scores = classification([0, 0, 0, 1, 1], [0, 1, 1, 0, 1])
    assert [scores[k] for k in ("tn", "fp", "fn", "tp")] == [1, 2, 1, 1]
    assert_allclose(scores["f1"], 0.4)
    assert np.isnan(classification([0], [0])["recall"])


def test_unmatched_detections_retained():
    pairs = np.array([[1, 1.2], [2, 2.3]])
    pred = np.array([[1.01, 1.19], [3, 3.2]])
    align = match_events(pairs[:, 0], pred[:, 0])
    rows = event_records(pairs, pred, align, {"method": "demo"})
    scores = pd.DataFrame(
        [{"method": "demo", "tn": 1, "fp": 1, "fn": 2, "tp": 2, "cadence_error": 0}]
    )
    s = aggregate(pd.DataFrame(rows), scores).iloc[0]
    assert s.matched == s.missed == s.false == 1
    assert_allclose([s.gct_mae_ms, s.gct_bias_ms, s.f1], [20, -20, 0.5])


def test_bootstrap_reproducible():
    assert bootstrap([1, 2, 3]) == bootstrap([1, 2, 3])
    assert bootstrap([2, 2]) == {"low": 2, "estimate": 2, "high": 2}
    with pytest.raises(ValueError):
        bootstrap([1])
