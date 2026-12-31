"""Agreement statistics with explicit units and participant-level resampling."""

import numpy as np
import pandas as pd


def errors(reference, estimate):
    """Paired, finite values only. Missing pairs belong in detection counts."""
    r, p = np.asarray(reference, float), np.asarray(estimate, float)
    if r.ndim != 1 or r.shape != p.shape or not np.isfinite(r + p).all():
        raise ValueError("Expected paired finite values")
    if not len(r):
        return dict.fromkeys(
            ["mae", "mse", "rmse", "bias", "r", "loa_low", "loa_high"], np.nan
        )
    e = p - r
    bias, mse = e.mean(), (e**2).mean()
    sd = e.std(ddof=1) if len(e) > 1 else np.nan
    x, y = r - r.mean(), p - p.mean()
    denominator = np.sqrt((x @ x) * (y @ y))
    corr = x @ y / denominator if denominator else np.nan
    return {
        "mae": abs(e).mean(),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "bias": bias,
        "r": corr,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
    }


def detection(tp, fp, fn):
    def ratio(a, b):
        return a / b if b else np.nan

    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "missed_rate": ratio(fn, tp + fn),
        "false_rate": ratio(fp, tp + fp),
    }


def classification(reference, predicted):
    a, b = np.asarray(reference), np.asarray(predicted)
    if a.ndim != 1 or a.shape != b.shape or not np.isin([a, b], [0, 1]).all():
        raise ValueError("Expected paired binary vectors")
    counts = np.bincount(2 * a.astype(int) + b.astype(int), minlength=4)
    tn, fp, fn, tp = counts
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, **detection(tp, fp, fn))


def bootstrap(values, *, n=5000, seed=2718, confidence=0.95):
    """Input is one estimate per participant, giving every runner equal weight."""
    v = np.asarray(values, float)
    if (
        v.ndim != 1
        or len(v) < 2
        or not np.isfinite(v).all()
        or n < 1
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Need at least two finite participant estimates and a valid design"
        )
    rng = np.random.default_rng(seed)
    draws = rng.choice(v, size=(n, len(v))).mean(axis=1)
    q = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [q, 1 - q])
    return {"estimate": v.mean(), "low": lo, "high": hi}


def event_records(reference, predicted, alignment, meta):
    rows = []
    for i, j in alignment:
        a, b = reference[i] if i is not None else (np.nan, np.nan)
        x, y = predicted[j] if j is not None else (np.nan, np.nan)
        status = "false" if i is None else "missed" if j is None else "matched"
        rows.append(
            dict(
                **meta,
                status=status,
                ref_strike=a,
                ref_toe_off=b,
                pred_strike=x,
                pred_toe_off=y,
                ref_gct_ms=1000 * (b - a),
                pred_gct_ms=1000 * (y - x),
                strike_error_ms=1000 * (x - a),
                toe_off_error_ms=1000 * (y - b),
                gct_error_ms=1000 * ((y - x) - (b - a)),
            )
        )
    return rows


def aggregate(events: pd.DataFrame, trials: pd.DataFrame, by=()):
    """Pool counts and matched errors. Cadence MAE averages over trials."""
    rows = []
    keys = ["method", *by]
    for key, scores in trials.groupby(keys):
        subset = events
        labels = dict(zip(keys, key))
        for k, v in labels.items():
            subset = subset.loc[subset[k] == v]
        counts = subset.status.value_counts()
        hits, misses, extra = [
            int(counts.get(k, 0)) for k in ("matched", "missed", "false")
        ]
        record = dict(
            **labels,
            matched=hits,
            missed=misses,
            false=extra,
            **detection(hits, extra, misses),
        )
        valid = subset.loc[subset.status == "matched"]
        for name in ("strike", "toe_off", "gct"):
            column, scale = ("gct_ms", 1) if name == "gct" else (name, 1000)
            stats = errors(
                valid["ref_" + column] * scale, valid["pred_" + column] * scale
            )
            for k, v in stats.items():
                unit = "_ms2" if k == "mse" else "" if k == "r" else "_ms"
                record[f"{name}_{k}{unit}"] = v
        record.update(scores[["tn", "fp", "fn", "tp"]].sum().to_dict())
        record["frame_f1"] = detection(record["tp"], record["fp"], record["fn"])["f1"]
        record["cadence_mae"] = scores.cadence_error.abs().mean()
        record["cadence_bias"] = scores.cadence_error.mean()
        rows.append(record)
    return pd.DataFrame(rows)
