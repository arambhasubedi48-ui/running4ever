"""Verify the C3D originals for the three runners with duplicated text files."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.acquire import DEST, ROOT, download
from src.data.recover import recover


def audit(name: str) -> None:
    markers, forces = recover(DEST, name)
    # A low forefoot is carried backwards by the treadmill. This provides a
    # speed plausibility check independent of the force signal and file hash.
    labels = [f"{side}.MT{index}" for side in "LR" for index in (1, 5)]
    x = markers[[label + "X" for label in labels]].to_numpy()
    y = markers[[label + "Y" for label in labels]].to_numpy()
    vx = np.gradient(x, axis=0) * 150 / 1000
    speed = -np.nanmedian(vx[y <= np.nanpercentile(y, 10, axis=0)])
    print(
        f"{name}  backward forefoot speed {speed:.3f} m/s  peak Fy {forces.Fy.max():.2f} N"
    )
    if not np.isfinite(speed) or abs(speed - int(name[-2:]) / 10) >= 0.5:
        raise ValueError("Forefoot speed is inconsistent with this trial label")

    # Only the 2.5 m/s series is correctly represented by the duplicated text.
    if name.endswith("25"):
        text = pd.read_table(DEST / (name + "markers.txt"))
        fy = pd.read_table(DEST / (name + "forces.txt"))
        columns = text.columns.drop("Time")
        np.testing.assert_allclose(
            text[columns], markers[columns], atol=0.000501, rtol=0
        )
        np.testing.assert_allclose(fy.Fy, forces.Fy, atol=0.005001, rtol=0)
        np.testing.assert_array_equal(fy.Time, forces.Time)
        np.testing.assert_allclose(
            text.Time, np.linspace(0, 30, len(text)), atol=0.000501, rtol=0
        )
        print(
            f"  Verified {text[columns].count().sum()} finite coordinates and {len(fy)} force samples"
        )


def main():
    items = json.loads((ROOT / "configs/c3d_files.json").read_text(encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, items))
    print(len(items), "verified C3D files")
    for item in items:
        audit(Path(item["name"]).stem)


if __name__ == "__main__":
    main()
