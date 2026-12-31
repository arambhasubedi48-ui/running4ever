"""OpenCV decoding, monotonic timing, and CPU MediaPipe tracking."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


@dataclass
class Recording:
    times: np.ndarray
    poses: np.ndarray  # (frame, landmark, [x_px, y_px, confidence])
    size: tuple[int, int]
    first_frame: int
    fallback_frames: int
    clock: str


def timestamp(pos_ms: float, fps: float, previous: float | None) -> tuple[float, bool]:
    """Prefer decoded times. Flag substitutions when the decoder clock stalls."""
    if (
        np.isfinite(pos_ms)
        and pos_ms >= 0
        and (previous is None or pos_ms / 1000 > previous)
    ):
        return pos_ms / 1000, False
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("No usable frame timestamps or nominal fps")
    return (0 if previous is None else previous + 1 / fps), True


def writer(
    path: Path, fps: float, size: tuple[int, int], codec: str
) -> cv2.VideoWriter:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not out.isOpened():
        raise OSError(f"Could not open {codec} writer for {path}")
    return out


def record_webcam(index: int, path: Path, seconds: float) -> np.ndarray:
    """Spool frames before inference to keep CPU latency out of frame timing."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Webcam duration must be positive")
    cap = cv2.VideoCapture(index)
    out = None
    times = []
    try:
        while not times or times[-1] < seconds:
            ok, frame = cap.read()
            now = perf_counter()
            if not ok:
                raise OSError(f"Camera {index} could not supply a frame")
            if out is None:
                start = now
                out = writer(path, 30.0, frame.shape[1::-1], "MJPG")
            times.append(now - start)
            out.write(frame)
    finally:
        cap.release()
        if out is not None:
            out.release()
    return np.asarray(times)


def _detect(
    detector, mp, frame: np.ndarray, at_ms: int, crop: list[int] | None
) -> np.ndarray:
    height, width = frame.shape[:2]
    x, y, w, h = crop or (0, 0, width, height)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError("Crop must be inside the frame")
    rgb = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, at_ms)
    pose = np.full((33, 3), np.nan)
    if result.pose_landmarks:
        for i, point in enumerate(result.pose_landmarks[0]):
            if 0 <= point.x < 1 and 0 <= point.y < 1:
                score = min(point.visibility or 0, point.presence or 0)
                pose[i] = x + w * point.x, y + h * point.y, score
    return pose


def track(
    video: Path,
    model: Path,
    *,
    crop: list[int] | None = None,
    start: float = 0,
    webcam_times: np.ndarray | None = None,
) -> Recording:
    """Decode once and preserve the original frame numbers for a second overlay pass."""
    import mediapipe as mp

    if not model.is_file():
        raise FileNotFoundError("Pose model missing. Run python -m src.vision.download")
    if not np.isfinite(start) or start < 0:
        raise ValueError("Start time must be finite and nonnegative")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=model.read_bytes(),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    cap = cv2.VideoCapture(str(video))
    times, poses = [], []
    fallback = skipped = 0
    previous = None
    previous_size = None
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {video}")
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if webcam_times is not None:
                    if len(times) + skipped >= len(webcam_times):
                        raise ValueError("Camera recording and timestamp counts differ")
                    at = webcam_times[len(times) + skipped]
                else:
                    at, substituted = timestamp(
                        cap.get(cv2.CAP_PROP_POS_MSEC), fps, previous
                    )
                    fallback += int(substituted)
                    previous = at
                if at < start:
                    skipped += 1
                    continue
                if times and round(at * 1000) <= round(times[-1] * 1000):
                    raise ValueError(
                        "Pose inference requires distinct increasing millisecond times"
                    )
                size = frame.shape[1::-1]
                if times and size != previous_size:
                    raise ValueError("Variable frame sizes are unsupported")
                previous_size = size
                poses.append(_detect(detector, mp, frame, round(at * 1000), crop))
                times.append(at)
    finally:
        cap.release()
    if len(times) < 3:
        raise ValueError("Too few frames decoded after start time")
    if webcam_times is not None and len(times) + skipped != len(webcam_times):
        raise ValueError("Camera recording and timestamp counts differ")
    clock = "host monotonic" if webcam_times is not None else "OpenCV POS_MSEC"
    return Recording(np.asarray(times), np.stack(poses), size, skipped, fallback, clock)
