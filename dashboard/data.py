"""Read published study outputs without loading raw data or retraining models."""

import csv
import io
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


class StudyDataError(ValueError):
    """A saved file cannot be read safely. Keep the source path for diagnostics."""

    def __init__(self, path: Path, message: str):
        self.path = path
        label = path.name
        if _TRIAL.fullmatch(path.parent.name):
            label = f"{path.parent.name} / {label}"
        super().__init__(f"{label} — {message}")


_TRIAL = re.compile(r"RBDS([0-9]{3})runT([0-9]{2})")
_ERRORS = "strike_error_ms toe_off_error_ms gct_error_ms"
_REFERENCE = "ref_strike ref_toe_off ref_gct_ms"
_PREDICTION = "pred_strike pred_toe_off pred_gct_ms"
_SCORES = (
    "method matched missed false f1 strike_mae_ms toe_off_mae_ms "
    "gct_mae_ms gct_rmse_ms cadence_mae"
)
_MOVEMENT = " ".join(
    f"{side}_{key}"
    for side in "LR"
    for key in ("heel_height", "toe_height", "knee_angle", "ankle_vy", "foot_ay")
)
# Validate the fields the dashboard consumes, allowing additional study columns.
_FIELDS = {
    "trials": "trial participant speed split contacts cadence mean_gct_ms peak_n threshold_n",
    "steps": "strike toe_off gct_ms flight_ms step_ms stride_ms peak_n impulse_ns side",
    "force": "time raw_n force_n bw",
    "movement": f"time reference network position rules {_MOVEMENT}",
    "events": f"trial participant speed method status {_REFERENCE} {_PREDICTION} {_ERRORS}",
    "trial_scores": "trial participant speed method cadence_error tn fp fn tp",
    "summary": f"{_SCORES} precision recall tn fp fn tp",
    "nearest": _SCORES,
    "participants": f"participant {_SCORES}",
    "speeds": f"speed {_SCORES}",
    "experiments": f"experiment condition rate_hz {_SCORES}",
    "history": "epoch loss val_loss",
    "intervals": "method metric estimate low high",
    "exclusions": "trial reason",
    "splits": "participant split",
}
_TEXT = {
    "trial",
    "participant",
    "split",
    "side",
    "method",
    "status",
    "experiment",
    "condition",
    "metric",
    "reason",
}
_OPTIONAL_NUMBERS = {
    "trials": "asymmetry_pct sync_r baseline_n duration_s interpolated_landmark_frames",
    "movement": "probability",
    "summary": "frame_f1 gct_bias_ms",
    "history": "learning_rate",
}
_NULLABLE = {
    "steps": "flight_ms step_ms stride_ms",
    "events": f"{_REFERENCE} {_PREDICTION} {_ERRORS}",
    "trials": "asymmetry_pct cadence mean_gct_ms peak_n",
}
_MATCHED_METRICS = {"strike_mae_ms", "toe_off_mae_ms", "gct_mae_ms", "gct_rmse_ms"}
_LABELS = {
    "split": {"train", "validation", "test"},
    "method": {"position", "rules", "network"},
    "side": {"L", "R", "?"},
}


def _check_events(frame: pd.DataFrame, path: Path) -> None:
    if not frame.status.isin(["matched", "missed", "false"]).all():
        raise StudyDataError(path, "Unknown event matching status.")
    for fields, present in (
        (_REFERENCE, frame.status != "false"),
        (_PREDICTION, frame.status != "missed"),
        (_ERRORS, frame.status == "matched"),
    ):
        if frame[fields.split()].notna().ne(present, axis="index").any().any():
            raise StudyDataError(
                path, "Contact measurements disagree with the match status."
            )
    for prefix in ("ref", "pred"):
        if (frame[f"{prefix}_strike"] >= frame[f"{prefix}_toe_off"]).any():
            raise StudyDataError(path, "Toe-off must follow the corresponding strike.")
        strike = f"{prefix}_strike"
        if (
            frame.loc[frame[strike].notna()]
            .duplicated(["trial", "method", strike])
            .any()
        ):
            raise StudyDataError(
                path, "Duplicate event assignment for the same method."
            )


def _check_trials(frame: pd.DataFrame, path: Path) -> None:
    if not frame.trial.astype(str).str.fullmatch(_TRIAL).all():
        raise StudyDataError(path, "Invalid trial identifier.")
    if path.stem != "exclusions":
        # A displayed alias can be text. Numeric Fukuchi IDs must agree with the filename.
        ids = frame.trial.astype(str).str.extract(_TRIAL)
        numeric = pd.to_numeric(frame.participant, errors="coerce")
        if (numeric.notna() & numeric.ne(ids[0].astype(int))).any() or (
            frame.speed != ids[1].astype(int) / 10
        ).any():
            raise StudyDataError(
                path, "Participant or speed does not match the trial identifier."
            )
    if path.stem == "trials":
        if (
            frame.trial.duplicated().any()
            or frame.groupby("participant").split.nunique().gt(1).any()
        ):
            raise StudyDataError(
                path, "Duplicate trials or inconsistent participant splits."
            )
        if frame.contacts.lt(0).any() or frame.contacts.mod(1).ne(0).any():
            raise StudyDataError(path, "Invalid contact count.")
        if frame.loc[frame.contacts > 0, ["mean_gct_ms", "peak_n"]].isna().any().any():
            raise StudyDataError(path, "Missing contact measurements.")


def _check_scores(frame: pd.DataFrame, path: Path) -> None:
    # Some rates and paired errors are undefined when a method has no detections.
    if frame.loc[frame.matched > 0, sorted(_MATCHED_METRICS)].isna().any().any():
        raise StudyDataError(path, "Missing timing errors for matched contacts.")
    for field, counts in (
        ("precision", ["matched", "false"]),
        ("recall", ["matched", "missed"]),
        ("f1", ["matched", "missed", "false"]),
    ):
        if (
            field in frame
            and frame.loc[frame[counts].gt(0).any(axis=1), field].isna().any()
        ):
            raise StudyDataError(path, f"Missing values in {field}.")
    if path.stem == "summary" and frame.method.duplicated().any():
        raise StudyDataError(path, "Expected one summary per method.")


def _validate(frame: pd.DataFrame, path: Path) -> None:
    name = path.stem
    if name not in _FIELDS:
        return
    required = set(_FIELDS[name].split())
    if missing := sorted(required.difference(frame)):
        raise StudyDataError(path, f"Missing columns {', '.join(missing)}.")
    if frame.empty:
        return
    numbers = required - _TEXT
    numbers.update(set(_OPTIONAL_NUMBERS.get(name, "").split()).intersection(frame))
    nullable = set(_NULLABLE.get(name, "").split())
    if "matched" in required:
        nullable.update(_MATCHED_METRICS, {"precision", "recall", "f1"})
    for key in sorted(numbers):
        values = frame[key]
        if values.dtype.kind not in "fiu" or np.isinf(values).any():
            raise StudyDataError(path, f"Invalid numeric value in {key}.")
    for key in sorted(required - nullable):
        if frame[key].isna().any():
            raise StudyDataError(path, f"Missing values in {key}.")
        if key in _LABELS and not frame[key].isin(_LABELS[key]).all():
            raise StudyDataError(path, f"Unrecognized {key} label.")
    if "trial" in required:
        _check_trials(frame, path)
    if "matched" in required:
        _check_scores(frame, path)
    if name in ("movement", "force", "steps"):
        clock = frame.strike if name == "steps" else frame.time
        if not clock.is_monotonic_increasing or not clock.is_unique:
            raise StudyDataError(path, "Timestamps must increase without duplicates.")
    if name == "steps" and (frame.strike >= frame.toe_off).any():
        raise StudyDataError(path, "Toe-off must follow the corresponding strike.")
    if name == "events":
        _check_events(frame, path)
    if name == "movement":
        for key in {"reference", "network", "position", "rules", "scored"}.intersection(
            frame
        ):
            if not frame[key].isin([0, 1]).all():
                raise StudyDataError(path, f"Invalid state in {key}.")
        if "probability" in frame and not frame.probability.between(0, 1).all():
            raise StudyDataError(
                path, "Contact probabilities must be between zero and one."
            )


def _check_numbers(path: Path, metadata: dict, *keys: str) -> None:
    for key in keys:
        if key in metadata and (
            type(metadata[key]) not in (int, float) or not math.isfinite(metadata[key])
        ):
            raise StudyDataError(path, f"Invalid numeric value in {key}.")


def read_json(path: Path, *, optional: bool = False) -> dict:
    """Keep missing optional metadata distinct from unreadable or malformed files."""
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        if optional:
            return {}
        raise StudyDataError(path, "File is missing.") from exc
    except (OSError, ValueError) as exc:
        raise StudyDataError(path, "Unable to read JSON metadata.") from exc
    if not isinstance(value, dict):
        raise StudyDataError(path, "Expected a JSON object.")
    if path.name == "quality.json":
        settings = value.get("settings", {})
        if not isinstance(settings, dict):
            raise StudyDataError(path, "Invalid video settings.")
        if settings.get("assumed_leg_m") is not None:
            _check_numbers(path, settings, "assumed_leg_m")
        _check_numbers(
            path,
            value,
            "analyzed_frames",
            "position_contacts",
            "rules_contacts",
            "review_pitch_frames",
        )
    return value


@lru_cache(maxsize=16)
def _cached_csv(path: Path, content: bytes) -> pd.DataFrame:
    # Read and parse the same bytes. Restored timestamps cannot resurrect stale trials.
    if b"\x00" in content:
        raise StudyDataError(path, "Unexpected null byte in CSV.")
    try:
        rows = csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True)
        header = next(rows, [])
        if (
            not header
            or not all(k.strip() for k in header)
            or len(set(header)) != len(header)
        ):
            raise StudyDataError(path, "Empty or duplicate column names in CSV header.")
        for row in rows:
            if len(row) != len(header):
                raise StudyDataError(
                    path, f"Incorrect column count on line {rows.line_num}."
                )
        # A trial with only false detections otherwise becomes a Boolean column.
        frame = pd.read_csv(io.BytesIO(content), dtype={"status": "str"})
    except (
        csv.Error,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise StudyDataError(
            path, "Malformed CSV. Check encoding and quoted fields."
        ) from exc
    _validate(frame, path)
    return frame


def read_csv(path: Path) -> pd.DataFrame:
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return pd.DataFrame()
    except OSError as exc:
        raise StudyDataError(path, "Unable to read CSV. Check file access.") from exc
    return _cached_csv(path, content).copy()


@dataclass(frozen=True)
class Study:
    root: Path
    results: Path
    processed: Path

    @classmethod
    def load(cls, root: Path) -> "Study":
        path = root / "configs/study.json"
        paths = read_json(path).get("paths")
        if not isinstance(paths, dict) or not all(
            isinstance(paths.get(key), str) and paths[key].strip()
            for key in ("results", "processed")
        ):
            raise StudyDataError(path, "Missing results or processed data path.")
        return cls(root, root / paths["results"], root / paths["processed"])

    @property
    def run(self) -> dict:
        path = self.results / "run.json"
        run = read_json(path, optional=True)
        widths = run.get("architecture", [])
        if not isinstance(widths, list) or any(
            type(x) is not int or x < 1 for x in widths
        ):
            raise StudyDataError(path, "Invalid network architecture.")
        _check_numbers(
            path,
            run,
            "marker_hz",
            "force_hz",
            "best_epoch",
            "confidence",
            "bootstrap_replicates",
        )
        config = run.get("config", {})
        if not isinstance(config, dict) or not isinstance(
            config.get("match", {}), dict
        ):
            raise StudyDataError(path, "Invalid saved experiment configuration.")
        _check_numbers(path, config.get("match", {}), "tolerance")
        return run

    def table(self, name: str) -> pd.DataFrame:
        return read_csv(self.results / f"{name}.csv")

    def trial_dir(self, trial: str) -> Path:
        if not isinstance(trial, str) or not _TRIAL.fullmatch(trial):
            raise StudyDataError(
                self.results / "trials.csv",
                "Invalid trial identifier in the study manifest.",
            )
        return self.processed / trial

    def signal(self, trial: str, name: str) -> pd.DataFrame:
        return read_csv(self.trial_dir(trial) / f"{name}.csv")

    def downloads(self, trial: str | None) -> dict[str, list[Path]]:
        reports = self.root / "reports"
        # Prefer the branded copies. A later local study may have a newer manuscript.
        manuscripts = []
        for suffix in ("pdf", "md"):
            copies = [
                reports / f"{name}.{suffix}" for name in ("running4ever", "REPORT")
            ]
            available = [path for path in copies if path.is_file()]
            if available:
                manuscripts.append(
                    max(available, key=lambda path: path.stat().st_mtime_ns)
                )
        outputs = {
            "Study tables": sorted(self.results.glob("*.csv")),
            "Figures": [
                path
                for suffix in ("*.png", "*.pdf")
                for path in sorted((reports / "figures").glob(suffix))
            ],
            "Reports": manuscripts,
        }
        if trial:
            outputs["Trial data"] = sorted(self.trial_dir(trial).glob("*.csv"))
        return outputs
