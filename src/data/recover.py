"""Recover speed-specific Fukuchi v5 data for runners with duplicated text exports."""

import re
from pathlib import Path

import c3d
import numpy as np
import pandas as pd


def recover(directory: Path, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a verified 30 s C3D as XYZ in mm and an upward-positive Fy in N."""
    if not re.fullmatch(r"RBDS(029|030|032)runT(25|35|45)", name):
        raise ValueError("C3D recovery is specific to the nine audited Fukuchi trials")
    with (directory / f"{name}.c3d").open("rb") as stream:
        reader = c3d.Reader(stream)
        if (
            reader.point_rate,
            reader.analog_rate,
            reader.first_frame,
            reader.last_frame,
        ) != (150, 300, 1, 4500) or reader.get(
            "POINT:UNITS"
        ).string_value.strip() != "mm":
            raise ValueError("Unexpected sampling, frame count or coordinate units")

        # Platform 2 is type 4. The C3D reader applies analog scaling. Its result
        # still needs CAL_MATRIX before the local z load can be expressed in N.
        channel = reader.get("FORCE_PLATFORM:CHANNEL").int16_array[1, 2] - 1
        calibration = reader.get("FORCE_PLATFORM:CAL_MATRIX").float_array[1]
        corners = reader.get("FORCE_PLATFORM:CORNERS").float_array[1]
        if (
            reader.get("FORCE_PLATFORM:TYPE").int16_array[1] != 4
            or reader.analog_labels[channel].strip() != "F2Z"
            or not np.allclose(corners[:, 1], 0.0)
            or not np.array_equal(calibration[2], [0, 0, 1000, 0, 0, 0])
            or not np.array_equal(calibration, calibration.T)
        ):
            raise ValueError("Unexpected platform orientation or calibration")

        labels = [str(label).strip() for label in reader.point_labels]
        xyz = np.empty((4500, len(labels), 3), dtype=float)
        fy = np.empty((4500, 2), dtype=float)
        count = 0
        for index, points, analog in reader.read_frames():
            if index != count + 1 or analog.shape[1] != 2:
                raise ValueError("Missing C3D frame or analog sample")
            xyz[count] = points[:, :3]
            xyz[count, points[:, 3] < 0] = np.nan  # invalid residual
            fy[count] = -calibration[2, 2] * analog[channel]
            count += 1
        if count != len(xyz) or not np.isfinite(fy).all():
            raise ValueError("Incomplete C3D record")
    names = [label + axis for label in labels for axis in "XYZ"]
    markers = pd.DataFrame(xyz.reshape(len(xyz), -1), columns=names)
    markers.insert(0, "Time", np.arange(len(xyz)) / 150)
    force = pd.DataFrame({"Time": np.arange(1, fy.size + 1), "Fy": fy.ravel()})
    return markers, force
