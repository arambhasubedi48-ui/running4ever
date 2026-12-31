import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.run import score
from experiments.study import (
    Sequence,
    design,
    force_reference,
    make_features,
    predict,
    split_participants,
    train,
)
from src.data.fukuchi import load_trial
from src.models.network import MLP

CONFIG = json.loads(Path("configs/study.json").read_text())
DATA = Path(CONFIG["paths"]["raw"])


def test_split_stable_disjoint_balanced():
    ids = list(range(1, 40)) * 3
    first = split_participants(ids, 2718, 7, 8)
    assert first == split_participants(ids[::-1], 2718, 7, 8)
    groups = {
        k: {i for i, v in first.items() if v == k}
        for k in ("train", "validation", "test")
    }
    assert list(map(len, groups.values())) == [24, 7, 8]
    assert set.union(*groups.values()) == set(ids)
    assert max(groups["test"]) <= 28
    assert not groups["train"] & groups["test"]
    with pytest.raises(ValueError):
        split_participants([1, 2, 3], 1, 2, 2)


def test_training_only_uses_movement_and_training_scaler():
    from types import SimpleNamespace

    t = np.arange(300) / 150
    sequences = []
    for j, split in enumerate(("train", "validation", "test")):
        trial = SimpleNamespace(t=t, tf=t)
        sequences.append(
            Sequence(
                trial,
                split,
                None,
                None,
                0.0,
                np.array([[0.6, 1.1]]),
                t,
                pd.DataFrame({"L_heel_height": np.full(len(t), float(100 * j))}),
            )
        )
    with pytest.raises(ValueError):
        design(sequences[0], ["force_n"], 1)
    cfg = {**CONFIG, "network": dict(CONFIG["network"], epochs=2)}
    m = train(sequences, cfg, ["L_heel_height"], 1, 2)
    assert np.all(m.mean == 0)
    sequences[-1].reference[:] = np.nan
    sequences[-1].motion.iloc[:] = np.nan
    other = train(sequences, cfg, ["L_heel_height"], 1, 2)
    for k, v in m.params.items():
        np.testing.assert_array_equal(v, other.params[k])


@pytest.mark.skipif(
    not (DATA / "RBDS001runT25markers.txt").exists(), reason="Run sample acquisition"
)
def test_real_sample_and_estimation():
    a = load_trial(DATA, "RBDS001runT25")
    assert a.sync_r > 0.9 and len(a.t) == 4500 and len(a.tf) == 9000
    f, bw, base, ref = force_reference(a, CONFIG["force"])
    assert abs(bw.mean() - 1) < 0.1 and 60 < len(ref) < 110
    motion = make_features(a.t, a.points, CONFIG["movement"])
    seq = Sequence(a, "test", f, bw, base, ref, a.t, motion)
    assert motion.shape == (4500, 36)
    assert all(c.startswith(("L_", "R_")) for c in motion)
    p = Path(CONFIG["paths"]["models"]) / "contact.npz"
    model = MLP.load(p) if p.exists() else MLP(108)
    proba, contacts = predict(seq, CONFIG, model, list(motion), 1)
    assert proba.shape == a.t.shape and np.isfinite(proba).all()
    assert all(len(contacts[k]) > 50 for k in ("position", "rules"))
    records, stats = score(seq, contacts, CONFIG)
    assert len(stats) == 3 and {r["method"] for r in records} == {
        "position",
        "rules",
        "network",
    }


@pytest.mark.skipif(
    not Path("reports/results/summary.csv").exists(), reason="Run study"
)
def test_heldout_tables_reconcile():
    root = Path("reports/results")
    trials = pd.read_csv(root / "trials.csv")
    events = pd.read_csv(root / "events.csv")
    summary = pd.read_csv(root / "summary.csv")
    assert trials.groupby("participant").split.nunique().max() == 1
    assert set(events.trial) == set(trials[trials.split == "test"].trial)
    assert (summary.matched + summary.missed).nunique() == 1
    for row in summary.itertuples():
        part = events[events.method == row.method]
        assert row.matched + row.false + row.missed == len(part)
        np.testing.assert_allclose(part.gct_error_ms.abs().mean(), row.gct_mae_ms)
        np.testing.assert_allclose(
            2 * row.matched / (2 * row.matched + row.missed + row.false), row.f1
        )
