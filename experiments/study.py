"""Preparation and fitting. No test labels participate in training or selection."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.biomechanics.force import detect_contacts, process_force, state_at
from src.biomechanics.movement import features, position, rules
from src.data.fukuchi import MARKER_HZ, Trial, load_trial
from src.models.network import MLP, windows
from src.synchronization.timebase import resample


def split_participants(ids, seed, validation_count, test_count):
    """Use the original three-speed cohort for balanced holdouts. Extension trains only."""
    people = set(map(int, ids))
    eligible = sorted(people.intersection(range(1, 29)))
    if (
        min(test_count, validation_count) < 1
        or len(eligible) <= test_count + validation_count
    ):
        raise ValueError("Insufficient participants for disjoint partitions")
    order = np.random.default_rng(seed).permutation(eligible)
    split = dict.fromkeys(sorted(people), "train")
    for i, p in enumerate(order[: test_count + validation_count]):
        split[int(p)] = "test" if i < test_count else "validation"
    return split


@dataclass
class Sequence:
    trial: Trial
    split: str
    force: np.ndarray
    bw: np.ndarray
    baseline: float
    reference: np.ndarray
    t: np.ndarray
    motion: pd.DataFrame

    def bounds(self, config):
        guard = config["guard_s"]
        return max(self.trial.t[0], self.trial.tf[0]) + guard, min(
            self.trial.t[-1], self.trial.tf[-1]
        ) - guard

    def mask(self, config):
        a, b = self.bounds(config)
        return (self.t >= a) & (self.t < b)


def force_reference(trial, options):
    options = options.copy()
    force, bw, baseline = process_force(
        trial.tf, trial.raw_n, trial.mass, cutoff_hz=options.pop("cutoff_hz")
    )
    pairs = detect_contacts(trial.tf, force, **options)
    if len(pairs) < 3:
        raise ValueError("Insufficient force events")
    return force, bw, baseline, pairs


def make_features(t, points, settings):
    return pd.concat(
        [features(t, points[side], **settings).add_prefix(side + "_") for side in "LR"],
        axis=1,
    )


def prepare(config, results):
    raw = Path(config["paths"]["raw"])
    items = json.loads(Path("configs/files.json").read_text())
    trials = [f for f in items if f["name"].endswith("markers.txt")]
    splits = split_participants(
        [int(f["name"][4:7]) for f in trials],
        config["seed"],
        config["validation_count"],
        config["test_count"],
    )
    pd.DataFrame(splits.items(), columns=["participant", "split"]).to_csv(
        results / "splits.csv", index=False
    )
    duplicates = {
        f["name"]
        for f in trials
        if sum(x["computed_md5"] == f["computed_md5"] for x in trials) > 1
    }
    c3ds = json.loads(Path("configs/c3d_files.json").read_text())
    recovered = {f["name"].replace(".c3d", "markers.txt") for f in c3ds}
    if not all((raw / f["name"]).exists() for f in items + c3ds):
        raise FileNotFoundError(
            "Acquire the complete dataset with python scripts/acquire.py"
        )
    sequences, excluded = [], []
    for file in trials:
        name = file["name"].removesuffix("markers.txt")
        try:
            if file["name"] in duplicates - recovered:
                raise ValueError(
                    "Identical marker exports under different speed labels"
                )
            trial = load_trial(
                raw,
                name,
                offset_s=config["force_offset_s"],
                max_gap_s=config["movement"]["max_gap_s"],
            )
            if not np.isfinite(trial.sync_r) or trial.sync_r < config["sync_check_min"]:
                raise ValueError("Poor pelvis-force agreement at the stated offset")
            force, bw, base, ref = force_reference(trial, config["force"])
            motion = make_features(trial.t, trial.points, config["movement"])
            sequences.append(
                Sequence(
                    trial,
                    splits[trial.participant],
                    force,
                    bw,
                    base,
                    ref,
                    trial.t,
                    motion,
                )
            )
        except ValueError as exc:
            excluded.append({"trial": name, "reason": str(exc)})
            print("Excluded", name, exc, flush=True)
    pd.DataFrame(excluded, columns=["trial", "reason"]).to_csv(
        results / "exclusions.csv", index=False
    )
    if not sequences or {s.split for s in sequences} != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("No analyzable data for at least one split")
    return sequences


def change_rate(seq, rate, config):
    from dataclasses import replace

    landmarks = [(s, k) for s in "LR" for k in seq.trial.points[s]]
    x = np.stack([seq.trial.points[s][k] for s, k in landmarks], axis=1)
    t, filtered = resample(seq.trial.t, x, MARKER_HZ, rate)
    points = {"L": {}, "R": {}}
    for j, (s, k) in enumerate(landmarks):
        points[s][k] = filtered[:, j]
    return replace(seq, t=t, motion=make_features(t, points, config["movement"]))


def design(seq, columns, radius):
    if not set(columns) <= set(seq.motion.columns):
        raise ValueError("Only movement features allowed")
    return windows(seq.motion[columns].to_numpy(), radius)


def train(sequences, config, columns, radius, stride):
    options = config["network"]

    def arrays(group):
        xx, yy = [], []
        for seq in sequences:
            if seq.split != group:
                continue
            idx = np.flatnonzero(seq.mask(config))[::stride]
            xx.append(design(seq, columns, radius)[idx])
            yy.append(state_at(seq.t[idx], seq.reference))
        return np.concatenate(xx), np.concatenate(yy)

    x, y = arrays("train")
    xv, yv = arrays("validation")
    model = MLP(x.shape[1], hidden=tuple(options["hidden"]), seed=config["seed"])
    model.fit(
        x,
        y,
        xv,
        yv,
        **{
            k: options[k]
            for k in ("epochs", "patience", "learning_rate", "batch_size", "l2")
        },
    )
    return model


def predict(seq, config, model, columns, radius, *, baselines=True):
    t = seq.t
    prob = model.predict_proba(design(seq, columns, radius))
    level = config["network"]["threshold"]
    pairs = {
        "network": detect_contacts(
            t,
            prob,
            on=level,
            off=level,
            min_contact=config["force"]["min_contact"],
            min_flight=config["force"]["min_flight"],
        )
    }
    if baselines:
        for name, detector in (("position", position), ("rules", rules)):
            legs = []
            for side in "LR":
                frame = seq.motion.filter(regex=f"^{side}_").rename(
                    columns=lambda k: k[2:]
                )
                legs.append(detector(t, frame, **config[name]))
            both = np.concatenate(legs)
            pairs[name] = both[np.argsort(both[:, 0])]
    return prob, pairs
