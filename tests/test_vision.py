"""Controlled geometry, confidence masking, camera timing and public-demo integration."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from src.vision.analysis import Settings, analyze, calibrate, landmark_ids
from src.vision.capture import Recording, record_webcam, timestamp
from src.vision.download import MODEL, VIDEO
from src.vision.export import process_video


def synthetic_recording():
    t = np.arange(120) / 30
    poses = np.full((120, 33, 3), np.nan)
    points = [[110, 40], [110, 90], [110, 140], [100, 150], [125, 150]]
    poses[:, landmark_ids("left"), :2] = points
    poses[:, landmark_ids("left"), 2] = 0.9
    swing = np.maximum(0, 20 * np.sin(2 * np.pi * t / 0.7))
    poses[:, landmark_ids("left"), 1] -= swing[:, None]
    return Recording(t, poses, (200, 180), 5, 0, "test")


def test_belt_projection_and_direction():
    px = np.array([[[13, -4], [10, 0], [7, 4], [0, 0], [4, 3]]])
    settings = Settings("left", "left", floor=[0, 0, 4, 3], pixels_per_m=5)
    result, quality = calibrate(px, settings)
    np.testing.assert_allclose(result[0, 4], [-1, 0], atol=1e-10)
    np.testing.assert_allclose(result[0, 0] - result[0, 1], [0, 1], atol=1e-10)
    assert quality["floor_source"] == "manual"
    with pytest.raises(ValueError, match="left to right"):
        calibrate(px, Settings("left", "left", floor=[20, 0, 10, 0]))


def test_confidence_mask_and_gap_splitting():
    recording = synthetic_recording()
    recording.poses[16, 31, 2] = 0.2
    recording.poses[53:63, 25, 2] = 0.1
    raw, motion, events, quality = analyze(
        recording, Settings("left", "right", assumed_leg_m=1)
    )
    assert quality["segments"] == 2
    assert quality["interpolated_frames"] == 1
    assert quality["analyzed_frames"] == 110
    assert quality["pixels_per_m"] == pytest.approx(100)
    assert quality["floor_px"][1] == pytest.approx(150)
    assert not raw.complete[16] and raw.toe_confidence[16] == 0.2
    assert np.isfinite(motion.toe_height[16])
    assert motion.knee_angle.iloc[53:63].isna().all()
    assert motion.frame.iloc[0] == 5
    assert {"rules", "position"} == set(events.method)
    assert (
        (events.toe_off_s <= recording.times[52])
        | (events.strike_s >= recording.times[63])
    ).all()


def test_reject_missing_leg_and_bad_settings():
    with pytest.raises(ValueError, match="No complete"):
        analyze(synthetic_recording(), Settings("right", "left"))
    with pytest.raises(ValueError, match="between"):
        Settings("left", "right", confidence=1.5)
    with pytest.raises(ValueError, match="reliable"):
        analyze(synthetic_recording(), Settings("left", "right", min_segment_s=6))


def test_source_clock_and_fallback():
    assert timestamp(250, 30, 0.2) == (0.25, False)
    at, fallback = timestamp(250, 30, 0.25)
    assert fallback and at == pytest.approx(0.25 + 1 / 30)
    with pytest.raises(ValueError, match="fps"):
        timestamp(np.nan, np.nan, None)


def test_camera_capture_uses_host_clock(monkeypatch, tmp_path):
    from src.vision import capture

    class Camera:
        released = False

        def read(self):
            return True, np.zeros((64, 96, 3), np.uint8)

        def release(self):
            self.released = True

    camera = Camera()
    times = iter([10.1, 10.14, 10.17, 10.21])
    monkeypatch.setattr(capture, "perf_counter", lambda: next(times))
    monkeypatch.setattr(capture.cv2, "VideoCapture", lambda _: camera)
    path = tmp_path / "webcam.avi"
    clock = record_webcam(0, path, 0.1)
    np.testing.assert_allclose(clock, [0, 0.04, 0.07, 0.11])
    assert camera.released and path.stat().st_size > 0


@pytest.mark.skipif(
    not (VIDEO.exists() and MODEL.exists()),
    reason="Run python -m src.vision.download --demo",
)
def test_real_pose_tracking_and_exports(tmp_path):
    settings = Settings("left", "left", floor=[140, 414, 410, 414])
    quality = process_video(
        VIDEO, MODEL, tmp_path, settings, start=8.0, crop=[0, 0, 530, 480]
    )
    assert quality == json.loads((tmp_path / "quality.json").read_text())
    assert quality["demo"] and quality["analyzed_frames"] > 35
    assert quality["start_s"] >= 8
    cap = cv2.VideoCapture(str(tmp_path / "annotated.webm"))
    try:
        assert cap.read()[0]
    finally:
        cap.release()
    movement = pd.read_csv(tmp_path / "movement.csv")
    assert (
        len(movement)
        == len(pd.read_csv(tmp_path / "landmarks.csv"))
        == quality["frames"]
    )
    assert movement.knee_angle.dropna().between(0, 180).all()
    events = pd.read_csv(tmp_path / "events.csv")
    assert not events.empty
    np.testing.assert_allclose(events.gct_s, events.toe_off_s - events.strike_s)
