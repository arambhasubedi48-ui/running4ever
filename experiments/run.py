"""Run the locked participant comparison, secondary experiments and CSV exports."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.study import (
    change_rate,
    force_reference,
    make_features,
    predict,
    prepare,
    train,
)
from src.biomechanics.force import asymmetry, state_at, step_metrics
from src.data.fukuchi import FORCE_HZ, MARKER_HZ
from src.evaluation.matching import match_events, nearest_neighbor
from src.evaluation.metrics import aggregate, bootstrap, classification, event_records


def score(seq, predictions, config, greedy=False):
    """Compare estimated contacts within a common strike observation window."""
    rows, scores = [], []
    a, b = seq.bounds(config)
    mask = seq.mask(config)

    def interior(events):
        return events[(events[:, 0] >= a) & (events[:, 0] < b)]

    reference = interior(seq.reference)
    trial = seq.trial
    y = state_at(seq.t[mask], seq.reference)
    for method, all_pairs in predictions.items():
        pairs = interior(all_pairs)
        meta = {
            "trial": trial.name,
            "participant": trial.participant,
            "speed": trial.speed,
            "method": method,
        }
        if greedy:
            alignment = nearest_neighbor(
                reference[:, 0], pairs[:, 0], tolerance=config["match"]["tolerance"]
            )
        else:
            alignment = match_events(reference[:, 0], pairs[:, 0], **config["match"])
        rows.extend(event_records(reference, pairs, alignment, meta))
        confusion = classification(y, state_at(seq.t[mask], all_pairs))
        scores.append(
            dict(
                **meta,
                cadence_error=60 * (len(pairs) - len(reference)) / (b - a),
                **{k: confusion[k] for k in ["tn", "fp", "fn", "tp"]},
            )
        )
    return rows, scores


def export_trial(seq, prob, predictions, config):
    trial = seq.trial
    directory = Path(config["paths"]["processed"]) / trial.name
    directory.mkdir(exist_ok=True, parents=True)
    steps = step_metrics(trial.tf, seq.force, seq.reference, trial.t, trial.points)
    steps.to_csv(directory / "steps.csv", index=False)
    pd.DataFrame(
        {"time": trial.tf, "raw_n": trial.raw_n, "force_n": seq.force, "bw": seq.bw}
    ).to_csv(directory / "force.csv", index=False, float_format="%.8g")
    series = seq.motion.copy()
    series.insert(0, "time", seq.t)
    series["reference"] = state_at(seq.t, seq.reference)
    for method, pairs in predictions.items():
        series[method] = state_at(seq.t, pairs)
    series["probability"] = prob
    series["scored"] = seq.mask(config)
    series.to_csv(directory / "movement.csv", index=False, float_format="%.8g")
    return {
        "trial": trial.name,
        "participant": trial.participant,
        "speed": trial.speed,
        "split": seq.split,
        "contacts": len(steps),
        "cadence": 60000 / steps.step_ms.mean(),
        "mean_gct_ms": steps.gct_ms.mean(),
        "peak_n": steps.peak_n.max(),
        "asymmetry_pct": asymmetry(steps),
        "threshold_n": config["force"]["on"],
        "baseline_n": seq.baseline,
        "sync_r": trial.sync_r,
        "clock_format": trial.clock_format,
        "interpolated_landmark_frames": trial.gaps,
        "duration_s": len(trial.t) / MARKER_HZ,
    }


def intervals(participants, config):
    rows = []
    keys = [
        "f1",
        "strike_mae_ms",
        "toe_off_mae_ms",
        "gct_mae_ms",
        "gct_bias_ms",
        "cadence_mae",
    ]
    for method, data in participants.groupby("method"):
        for key in keys:
            ci = bootstrap(
                data[key], n=config["bootstrap_replicates"], seed=config["seed"]
            )
            rows.append(dict(method=method, metric=key, **ci))
    return pd.DataFrame(rows)


def main_comparison(sequences, config, results, model, columns, radius):
    rows, scores, trials = [], [], []
    greedy_rows = []
    for seq in sequences:
        prob, predictions = predict(seq, config, model, columns, radius)
        trials.append(export_trial(seq, prob, predictions, config))
        if seq.split == "test":
            events, stats = score(seq, predictions, config)
            rows.extend(events)
            scores.extend(stats)
            greedy_rows.extend(score(seq, predictions, config, greedy=True)[0])
    events, scores = pd.DataFrame(rows), pd.DataFrame(scores)
    participant = aggregate(events, scores, ["participant"])
    summary = aggregate(events, scores)
    tables = {
        "trials": pd.DataFrame(trials),
        "events": events,
        "trial_scores": scores,
        "summary": summary,
        "participants": participant,
        "speeds": aggregate(events, scores, ["speed"]),
        "intervals": intervals(participant, config),
        "nearest": aggregate(pd.DataFrame(greedy_rows), scores),
    }
    for name, df in tables.items():
        df.to_csv(results / (name + ".csv"), index=False)
    print(
        summary[["method", "matched", "missed", "false", "gct_mae_ms"]].to_string(
            index=False
        ),
        flush=True,
    )
    return summary


def perturb(seq, config, kind, rng):
    points = {
        s: {k: x.copy() for k, x in leg.items()} for s, leg in seq.trial.points.items()
    }
    for leg in points.values():
        for x in leg.values():
            if kind == "noise":
                x += rng.normal(0, config["noise_sd_m"], size=x.shape)
            else:
                for start in range(75, len(x) - config["gap_frames"] - 1, MARKER_HZ):
                    x[start : start + config["gap_frames"]] = np.nan
    return replace(seq, motion=make_features(seq.t, points, config["movement"]))


def secondary(sequences, config, results, model, columns, radius, summary):
    opts = config["network"]
    tables = [
        summary.assign(
            experiment="ablation", condition="full window", rate_hz=MARKER_HZ
        )
    ]
    test = [s for s in sequences if s.split == "test"]

    def evaluate(data, net, cols, context, exp, label, hz=MARKER_HZ, baselines=True):
        rows, stats = [], []
        for seq in data:
            if seq.split == "test":
                _, pred = predict(seq, config, net, cols, context, baselines=baselines)
                events, counts = score(seq, pred, config)
                rows.extend(events)
                stats.extend(counts)
        table = aggregate(pd.DataFrame(rows), pd.DataFrame(stats))
        tables.append(table.assign(experiment=exp, condition=label, rate_hz=hz))
        print(exp, label, flush=True)

    for label, exclude in {
        "omit vertical positions": ("height", "foot_y"),
        "omit derivatives": ("_vx", "_vy", "_ay", "_ax", "omega"),
        "omit angles": ("angle", "omega"),
    }.items():
        keep = [c for c in columns if not any(word in c for word in exclude)]
        ablated = train(sequences, config, keep, radius, opts["stride"])
        evaluate(test, ablated, keep, radius, "ablation", label, baselines=False)

    # One-frame models at all rates hold context constant. Refit each on training IDs.
    single = train(sequences, config, columns, 0, opts["stride"])
    evaluate(
        test, single, columns, 0, "ablation", "no temporal window", baselines=False
    )
    evaluate(test, single, columns, 0, "sampling", "native", MARKER_HZ)
    for rate in config["target_hz"]:
        data = [change_rate(s, rate, config) for s in sequences]
        net = train(
            data, config, columns, 0, max(1, round(opts["stride"] * rate / MARKER_HZ))
        )
        evaluate(data, net, columns, 0, "sampling", f"{rate} Hz", rate)
    rng = np.random.default_rng(config["seed"])
    for kind in ("noise", "gaps"):
        altered = [perturb(s, config, kind, rng) for s in test]
        evaluate(altered, model, columns, radius, "sensitivity", kind)
    for level in config["alternative_thresholds_n"] + [None]:
        force = config["force"].copy()
        if level is None:
            force.update(cutoff_hz=10)
            label = "10 Hz force filter"
        else:
            force.update(on=level, off=level)
            label = f"{level} N reference"
        changed = [
            replace(s, reference=force_reference(s.trial, force)[-1]) for s in test
        ]
        evaluate(changed, model, columns, radius, "sensitivity", label)
    pd.concat(tables, ignore_index=True).to_csv(
        results / "experiments.csv", index=False
    )


def run(config, *, core_only=False):
    start = time.perf_counter()
    results = Path(config["paths"]["results"])
    results.mkdir(parents=True, exist_ok=True)
    model_dir = Path(config["paths"]["models"])
    model_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        sequences = prepare(config, results)
        columns = list(sequences[0].motion)
        radius = config["network"]["radius"]
        print("Prepared", len(sequences), "trials. Fitting main model.", flush=True)
        model = train(sequences, config, columns, radius, config["network"]["stride"])
        model.save(model_dir / "contact.npz")
        pd.DataFrame(model.history).to_csv(results / "history.csv", index=False)
        info = {
            "architecture": model.widths,
            "seed": config["seed"],
            "best_epoch": model.best_epoch,
            "threshold_n": config["force"]["on"],
            "bootstrap_replicates": config["bootstrap_replicates"],
            "confidence": 0.95,
            "marker_hz": MARKER_HZ,
            "force_hz": FORCE_HZ,
            "features": columns,
            "config": config,
        }
        (results / "run.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        summary = main_comparison(sequences, config, results, model, columns, radius)
        if not core_only:
            secondary(sequences, config, results, model, columns, radius, summary)
    print(f"Finished in {time.perf_counter() - start:.1f} seconds", flush=True)
