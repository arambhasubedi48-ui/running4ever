"""Read-only held-out comparison using the original study functions and saved weights.

Run from the project root. The only writes are local QA evidence in --output.
Use --baseline to verify a prior run without replacing that evidence.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path.cwd()))

from experiments.run import intervals, score
from experiments.study import Sequence, force_reference, make_features, predict
from src.biomechanics.force import step_metrics
from src.data.fukuchi import load_trial
from src.evaluation.metrics import aggregate
from src.models.network import MLP


def protected_files():
    paths = [
        Path("scripts/acquire.py"),
        Path("scripts/check_c3d.py"),
        Path("scripts/replicate.py"),
    ]
    for directory in (
        "src",
        "experiments",
        "configs",
        "models",
        "data",
        "reports/results",
        "reports/figures",
        "outputs/vision",
        "tests",
    ):
        paths.extend(
            path
            for path in Path(directory).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".log"
        )
    hashes = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            hashes[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def analyze():
    config = json.loads(Path("configs/study.json").read_text(encoding="utf-8"))
    paths = config["paths"]
    results = Path(paths["results"])
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    if run["config"] != config:
        raise ValueError("Study configuration differs from the saved run.")
    trials = pd.read_csv(results / "trials.csv")
    test = trials.loc[trials.split == "test"]
    if (
        test.participant.nunique() != config["test_count"]
        or test.trial.duplicated().any()
    ):
        raise ValueError("Invalid held-out trial manifest.")
    model = MLP.load(Path(paths["models"]) / "contact.npz")
    arrays, events, scores, nearest = {}, [], [], []
    for item in test.itertuples(index=False):
        trial = load_trial(
            Path(paths["raw"]),
            item.trial,
            offset_s=config["force_offset_s"],
            max_gap_s=config["movement"]["max_gap_s"],
        )
        if (trial.participant, trial.speed) != (item.participant, item.speed):
            raise ValueError(f"Trial metadata mismatch for {item.trial}")
        if not np.isfinite(trial.sync_r) or trial.sync_r < config["sync_check_min"]:
            raise ValueError(f"Synchronization check failed for {item.trial}")
        force, bw, baseline, pairs = force_reference(trial, config["force"])
        motion = make_features(trial.t, trial.points, config["movement"])
        seq = Sequence(trial, item.split, force, bw, baseline, pairs, trial.t, motion)
        steps = step_metrics(trial.tf, force, pairs, trial.t, trial.points)
        probability, predictions = predict(
            seq, config, model, run["features"], config["network"]["radius"]
        )
        rows, stats = score(seq, predictions, config)
        events.extend(rows)
        scores.extend(stats)
        nearest.extend(score(seq, predictions, config, greedy=True)[0])
        signals = {
            "force_time": trial.tf,
            "force_n": force,
            "bw": bw,
            "baseline_n": baseline,
            "sync_r": trial.sync_r,
            "marker_time": trial.t,
            "probability": probability,
            **predictions,
            **{key: steps[key].to_numpy() for key in steps if key != "side"},
            "side": steps.side.to_numpy(dtype=str),
        }
        for key, values in signals.items():
            arrays[f"{item.trial}.{key}"] = np.asarray(values)
        # Verify complete contact records against independent saved CSVs.
        path = Path(paths["processed"]) / item.trial / "steps.csv"
        if steps.to_csv(index=False, lineterminator="\n") != path.read_text(
            encoding="utf-8"
        ):
            raise ValueError(f"Step results differ from {path}")

    events, scores = pd.DataFrame(events), pd.DataFrame(scores)
    participants = aggregate(events, scores, ["participant"])
    tables = {
        "events": events,
        "trial_scores": scores,
        "summary": aggregate(events, scores),
        "participants": participants,
        "speeds": aggregate(events, scores, ["speed"]),
        "intervals": intervals(participants, config),
        "nearest": aggregate(pd.DataFrame(nearest), scores),
    }
    for name, table in tables.items():
        path = results / f"{name}.csv"
        if table.to_csv(index=False, lineterminator="\n") != path.read_text(
            encoding="utf-8"
        ):
            raise ValueError(f"Computed results differ from {path}")
        for key in table:
            values = table[key].to_numpy()
            if values.dtype.kind == "O":
                values = values.astype(str)
            arrays[f"{name}.{key}"] = values
    stats = {
        "trials": test.trial.tolist(),
        "participants": int(test.participant.nunique()),
        "frame_predictions": sum(
            v.size for k, v in arrays.items() if k.endswith(".probability")
        ),
        "complete_contacts": sum(
            v.size for k, v in arrays.items() if k.endswith(".gct_ms")
        ),
        "table_rows": {k: len(v) for k, v in tables.items()},
        "summary": tables["summary"].to_dict(orient="records"),
    }
    return arrays, stats


def compare(baseline, arrays, stats, hashes):
    """Require the same array names, shapes, dtypes and bytes, including NaNs."""
    previous = json.loads((baseline / "sha256.json").read_text(encoding="utf-8"))
    original = json.loads((baseline / "summary.json").read_text(encoding="utf-8"))
    changed = [name for name in previous if hashes.get(name) != previous[name]]
    additions = sorted(hashes.keys() - previous.keys())
    differences = []
    with np.load(baseline / "science.npz", allow_pickle=False) as saved:
        differences.extend(sorted(arrays.keys() ^ set(saved.files)))
        for name in sorted(arrays.keys() & set(saved.files)):
            before, after = saved[name], arrays[name]
            if (
                before.shape != after.shape
                or before.dtype != after.dtype
                or before.tobytes() != after.tobytes()
            ):
                differences.append(name)
    return {
        "passed": not (
            differences
            or changed
            or stats != original
            or any(not name.startswith("tests/") for name in additions)
        ),
        "arrays_compared": len(arrays),
        "different_arrays": differences,
        "summary_identical": stats == original,
        "baseline_files": len(previous),
        "modified_or_missing": changed,
        "new_files": additions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "Choose a new output directory to avoid overwriting prior evidence."
        )
    with threadpool_limits(limits=1):
        arrays, stats = analyze()
    hashes = protected_files()
    print(
        f"Verified {len(stats['trials'])} held-out trials against the original study tables."
    )
    print(f"Checked {len(hashes)} protected files and {len(arrays)} arrays.")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "science.npz", **arrays)
    for name, content in (("summary", stats), ("sha256", hashes)):
        (args.output / f"{name}.json").write_text(
            json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    if args.baseline:
        result = compare(args.baseline, arrays, stats, hashes)
        report = json.dumps(result, indent=2)
        (args.output / "comparison.json").write_text(report + "\n", encoding="utf-8")
        print(report)
        if not result["passed"]:
            raise SystemExit("Scientific regression detected. See comparison.json.")


if __name__ == "__main__":
    main()
