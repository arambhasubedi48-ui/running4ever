"""Render the original frames with confidence-screened landmarks and estimates."""

import json
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from src.vision.analysis import Settings, analyze, landmark_ids
from src.vision.capture import Recording, track, writer
from src.vision.download import ASSETS, VIDEO

LINKS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (27, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
    (28, 32),
)
ATTRIBUTION = (
    "Arellano et al. (2015), S1 Video, https://doi.org/10.1371/journal.pone.0115637.s003, "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. "
    "Changes include pose overlays, silent transcoding and optional trimming."
)


def _draw(
    frame: np.ndarray, pose: np.ndarray, row, settings: Settings, quality: dict
) -> None:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = quality["floor_px"]
    slope = (y1 - y0) / (x1 - x0)
    line = [(x, round(y0 + slope * (x - x0))) for x in (0, w - 1)]
    cv2.line(frame, *line, (155, 240, 255), 1, cv2.LINE_AA)
    selected = landmark_ids(settings.side)
    visible = pose[:, 2] >= settings.confidence
    for i, j in LINKS:
        if visible[i] and visible[j]:
            a, b = np.rint(pose[[i, j], :2]).astype(int)
            near = i in selected and j in selected
            cv2.line(
                frame,
                a,
                b,
                (90, 235, 255) if near else (240, 205, 95),
                3 if near else 1,
                cv2.LINE_AA,
            )
    for i in selected:
        if visible[i]:
            xy = np.rint(pose[i, :2]).astype(int)
            cv2.circle(frame, xy, 5, (30, 45, 50), -1, cv2.LINE_AA)
            cv2.circle(frame, xy, 3, (90, 235, 255), -1, cv2.LINE_AA)
    label = f"{row.time_s:.2f}s   {settings.side.upper()}"
    if pd.isna(row.segment):
        label += "   No estimate"
    else:
        label += f"   Knee {row.knee_angle:.0f} deg"
        if not row.complete:
            label += "   Gap filled"
        elif row.rules_contact:
            label += "   Est. contact"
        if row.review_pitch:
            label += "   Check foot"
    scale = np.clip(w / 1500, 0.32, 0.85)
    cv2.rectangle(frame, (0, h - 30), (w, h), (30, 35, 40), -1)
    cv2.putText(
        frame,
        label,
        (8, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if quality["demo"]:
        cv2.rectangle(frame, (0, 0), (w, 21), (30, 35, 40), -1)
        cv2.putText(
            frame,
            "Arellano et al. 2015  |  S1 Video  |  CC BY 4.0  |  StrideLab overlay",
            (8, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 0.8,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )


def annotate(
    video: Path,
    path: Path,
    recording: Recording,
    motion: pd.DataFrame,
    settings: Settings,
    quality: dict,
) -> None:
    """Second pass keeps memory independent of the number of full-resolution images."""
    cap = cv2.VideoCapture(str(video))
    fps = (len(recording.times) - 1) / (recording.times[-1] - recording.times[0])
    out = writer(path, fps, recording.size, "VP80")
    try:
        for _ in range(recording.first_frame):
            if not cap.grab():
                raise OSError("Frame missing before selected analysis window")
        for pose, row in zip(recording.poses, motion.itertuples(), strict=True):
            ok, frame = cap.read()
            if not ok:
                raise OSError("Video ended early during annotation")
            _draw(frame, pose, row, settings, quality)
            out.write(frame)
    finally:
        out.release()
        cap.release()
    check = cv2.VideoCapture(str(path))
    try:
        if sum(1 for _ in iter(check.grab, False)) != len(recording.times):
            raise OSError(
                "Annotated video frame count does not match the source window"
            )
    finally:
        check.release()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def process_video(
    video: Path,
    model: Path,
    output: Path,
    settings: Settings,
    *,
    crop: list[int] | None = None,
    start: float = 0,
    webcam_times: np.ndarray | None = None,
) -> dict:
    """Write a complete set of results after analysis and video verification succeed."""
    import mediapipe as mp

    if video.resolve() == (output / "annotated.webm").resolve():
        raise ValueError("Choose an output directory separate from the annotated input")
    recording = track(video, model, crop=crop, start=start, webcam_times=webcam_times)
    raw, motion, events, quality = analyze(recording, settings)
    video_hash = _digest(video)
    quality.update(
        {
            "settings": asdict(settings),
            "crop_px": crop,
            "requested_start_s": start,
            "input_sha256": video_hash,
            "model_sha256": _digest(model),
            "mediapipe_version": mp.__version__,
            "opencv_version": cv2.__version__,
            "demo": video_hash == ASSETS[VIDEO][1],
            "limitation": "RGB demonstration only. No force reference or validated accuracy.",
        }
    )
    if quality["demo"]:
        quality["attribution"] = ATTRIBUTION
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        raw.to_csv(stage / "landmarks.csv", index=False)
        motion.to_csv(stage / "movement.csv", index=False)
        events.to_csv(stage / "events.csv", index=False)
        annotate(video, stage / "annotated.webm", recording, motion, settings, quality)
        (stage / "quality.json").write_text(
            json.dumps(quality, indent=2), encoding="utf-8"
        )
        for path in stage.iterdir():
            path.replace(output / path.name)
    return quality
