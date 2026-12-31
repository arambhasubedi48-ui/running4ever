"""Fukuchi C3D audit against independent published text representations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.recover import recover


def test_recovery_only_for_audited_trials(tmp_path):
    with pytest.raises(ValueError, match="audited"):
        recover(tmp_path, "RBDS001runT25")


@pytest.mark.parametrize("subject", ["029", "030", "032"])
def test_c3d_force_sign_scale_markers_and_clocks(subject):
    raw = Path("data/raw")
    name = f"RBDS{subject}runT25"
    if not (raw / f"{name}.c3d").exists():
        pytest.skip("Run scripts/acquire.py and scripts/check_c3d.py")
    markers, force = recover(raw, name)
    text = pd.read_table(raw / f"{name}markers.txt")
    columns = text.columns.drop("Time")
    assert len(markers) == 4500 and len(force) == 9000
    np.testing.assert_allclose(markers[columns], text[columns], atol=0.000501, rtol=0)
    expected = pd.read_table(raw / f"{name}forces.txt")
    np.testing.assert_allclose(force.Fy, expected.Fy, atol=0.005001, rtol=0)
    np.testing.assert_allclose(markers.Time, (force.Time.to_numpy()[::2] - 1) / 300)
