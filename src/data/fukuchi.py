"""Read checked v5 exports. Frame rates and axes are part of this format."""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.signals import fill_gaps
from src.synchronization.timebase import check_synchrony, validate_time

MARKER_HZ = 150
FORCE_HZ = 300
PELVIS = [s + "." + m for s in "LR" for m in ("ASIS", "PSIS", "Iliac.Crest")]
SHANK = [
    f"Shank.{level}.{part}"
    for level in ("Top", "Bottom")
    for part in ("Lateral", "Medial")
]


@dataclass
class Trial:
    name: str
    participant: int
    speed: float
    mass: float
    t: np.ndarray
    tf: np.ndarray
    raw_n: np.ndarray
    points: dict
    sync_r: float
    clock_format: str
    gaps: int


def identify(path: Path) -> str:
    with path.open(encoding="utf-8-sig") as stream:
        fields = set(stream.readline().strip().split("\t"))
    if {"Time", "Fx", "Fy", "Fz", "COPz"} <= fields:
        return "force"
    if {"Time", "R.Heel.BottomX", "L.MT5Y", "L.PSISZ"} <= fields:
        return "static" if "R.GTRX" in fields and "R.ASYX" not in fields else "markers"
    raise ValueError(f"Unrecognized Fukuchi header in {path.name}")


def clocks(times, counts, offset_s):
    """Recognize the two published text encodings before restoring acquisition clocks."""
    n = len(times)
    if len(counts) != n * 2 or not np.array_equal(counts, np.arange(1, 2 * n + 1)):
        raise ValueError("Force sample count gap or unequal acquisition durations")
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Non-monotonic marker timestamps")
    t = np.arange(n) / MARKER_HZ
    if np.max(np.abs(t - times)) <= 0.000501:
        encoding = "rounded"
    elif np.max(np.abs(np.linspace(0, n / MARKER_HZ, n) - times)) <= 0.000501:
        encoding = "inclusive"
    else:
        raise ValueError("Unrecognized marker clock or missing frame")
    tf = (np.asarray(counts) - 1) / FORCE_HZ + offset_s
    validate_time(tf, FORCE_HZ)
    return t, tf, encoding


def xyz(frame: pd.DataFrame, labels: list[str]) -> np.ndarray:
    columns = [label + axis for label in labels for axis in "XYZ"]
    if missing := set(columns).difference(frame.columns):
        raise ValueError(f"Missing markers {missing}")
    data = (
        frame[columns].to_numpy(dtype=float).reshape(len(frame), len(labels), 3) / 1000
    )
    data[(data == 0).all(axis=2)] = np.nan
    return data


def project_cluster(static, dynamic, targets):
    """Fit proper rigid rotations (Kabsch), allowing a changing set of visible markers."""
    output = np.full((len(dynamic), len(targets), 3), np.nan)
    visible = np.isfinite(dynamic).all(axis=2)
    for mask in np.unique(visible, axis=0):
        if mask.sum() < 3:
            continue
        rows = (visible == mask).all(axis=1)
        a, b = static[mask], dynamic[rows][:, mask]
        center = a.mean(axis=0)
        target_center = b.mean(axis=1, keepdims=True)
        if np.linalg.matrix_rank(a - center) < 2:
            continue
        u, _, vh = np.linalg.svd((a - center).T @ (b - target_center))
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
        rotated = (targets - center) @ (u @ vh)
        output[rows] = rotated + target_center
    return output


@lru_cache(maxsize=40)
def calibration(path: Path):
    if identify(path) != "static":
        raise ValueError("Missing anatomical calibration")
    static = pd.read_table(path)
    labels = PELVIS + [
        s + "." + m
        for s in "LR"
        for m in SHANK + ["Knee", "Knee.Medial", "Ankle", "Ankle.Medial", "GTR"]
    ]
    centers = np.nanmedian(xyz(static, labels), axis=0)
    if not np.isfinite(centers).all():
        raise ValueError("Invalid static calibration")
    return dict(zip(labels, centers))


def landmarks(t, frame, static, max_gap_s):
    """Transfer trochanters and joint midpoints from each runner's standing trial."""

    def fit(names, targets):
        return project_cluster(
            np.stack([static[k] for k in names]), xyz(frame, names), np.stack(targets)
        )

    hips = fit(PELVIS, [static[s + ".GTR"] for s in "LR"])
    points = {}
    gaps = 0
    for j, side in enumerate("LR"):
        prefix = side + "."
        targets = [
            (static[prefix + k] + static[prefix + k + ".Medial"]) / 2
            for k in ("Knee", "Ankle")
        ]
        shank = fit([prefix + k for k in SHANK], targets)
        foot = xyz(frame, [prefix + m for m in ("Heel.Bottom", "MT1", "MT5")])
        # Prefer both metatarsals. Use the remaining marker throughout if one is absent.
        usable = np.isfinite(foot[:, 1:]).all(axis=2).mean(axis=0) >= 0.8
        if not usable.any():
            raise ValueError("No reliable forefoot landmark")
        toe = foot[:, 1:][:, usable].mean(axis=1)
        channels = {
            "hip": hips[:, j],
            "knee": shank[:, 0],
            "ankle": shank[:, 1],
            "heel": foot[:, 0],
            "toe": toe,
        }
        for name, values in channels.items():
            valid = np.isfinite(values).all(axis=1)
            gaps += int((~valid).sum())
            if valid.mean() < 0.8:
                raise ValueError(f"Unreliable {side} {name}")
            if not valid.all():
                channels[name] = np.column_stack(
                    [
                        fill_gaps(t, col, round(max_gap_s * MARKER_HZ))
                        for col in values.T
                    ]
                )
        points[side] = {k: v[:, :2] for k, v in channels.items()}
        if (
            np.median(channels["toe"][:, 0] - channels["heel"][:, 0]) < 0.04
            or not 0.5 < np.median(channels["hip"][:, 1]) < 1.5
        ):
            raise ValueError("Unexpected coordinate scale or orientation")
    return points, gaps


@lru_cache(maxsize=4)
def masses(directory):
    frame = pd.read_table(
        directory / "RBDSinfo.txt", encoding="latin1", usecols=["Subject", "Mass"]
    )
    if (frame.groupby("Subject").Mass.nunique() != 1).any():
        raise ValueError("Ambiguous body mass")
    return frame.groupby("Subject").Mass.first().to_dict()


def load_trial(directory: Path, name: str, *, offset_s=0.0, max_gap_s=0.1) -> Trial:
    code = re.fullmatch(r"RBDS(\d{3})runT(25|35|45)", name)
    if not code:
        raise ValueError("Expected a v5 running trial ID")
    participant = int(code[1])
    mass = masses(directory)[participant]
    marker_file = directory / (name + "markers.txt")
    force_file = directory / (name + "forces.txt")
    if identify(marker_file) != "markers" or identify(force_file) != "force":
        raise ValueError("Check the input pair")
    columns = PELVIS + [
        s + "." + m for s in "LR" for m in SHANK + ["Heel.Bottom", "MT1", "MT5"]
    ]
    if participant in (29, 30, 32):
        from src.data.recover import recover

        frame, force = recover(directory, name)
    else:
        frame = pd.read_table(
            marker_file, usecols=["Time"] + [k + a for k in columns for a in "XYZ"]
        )
        force = pd.read_table(force_file, usecols=["Time", "Fy"])
    t, tf, clock = clocks(frame.Time.to_numpy(), force.Time.to_numpy(), offset_s)
    if participant in (29, 30, 32):
        clock = "c3d"
    y = fill_gaps(tf, force.Fy, 2)
    if not 0.6 < y.mean() / (mass * 9.80665) < 1.4:
        raise ValueError("Check force sign, units or mass")
    points, gaps = landmarks(
        t, frame, calibration(directory / f"RBDS{participant:03}static.txt"), max_gap_s
    )
    pelvis = (points["L"]["hip"][:, 1] + points["R"]["hip"][:, 1]) / 2
    r = check_synchrony(t, pelvis, tf, y, mass, offset_s=0.0)
    return Trial(
        name, participant, int(code[2]) / 10, mass, t, tf, y, points, r, clock, gaps
    )
