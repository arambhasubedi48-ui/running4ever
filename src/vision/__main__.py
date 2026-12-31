"""Estimate single-leg contacts from a stationary side-view RGB video on CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.vision.analysis import Settings
from src.vision.capture import record_webcam
from src.vision.export import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument(
        "--webcam", type=int, help="Camera index to record before inference"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/vision.json"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--side", required=True, choices=["left", "right"], help="Anatomical leg"
    )
    parser.add_argument(
        "--direction",
        required=True,
        choices=["left", "right"],
        help="Runner's forward direction on screen",
    )
    parser.add_argument(
        "--start", type=float, default=0.0, help="First analysis time in seconds"
    )
    parser.add_argument(
        "--seconds", type=float, help="Recording duration for webcam input"
    )
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--floor",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Two floor points from left to right in original pixels",
    )
    parser.add_argument(
        "--pixels-per-m", type=float, help="Measured in the runner's plane"
    )
    parser.add_argument(
        "--confidence", type=float, help="Minimum visibility and presence"
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    model = Path(config.pop("model"))
    output = Path(config.pop("output"))
    seconds = config.pop("webcam_seconds")
    if args.confidence is not None:
        config["confidence"] = args.confidence
    try:
        settings = Settings(
            side=args.side,
            direction=args.direction,
            floor=args.floor,
            pixels_per_m=args.pixels_per_m,
            **config,
        )
        with TemporaryDirectory() as temp:
            video, clock = args.video, None
            if args.webcam is not None:
                video = Path(temp) / "capture.avi"
                duration = seconds if args.seconds is None else args.seconds
                clock = record_webcam(args.webcam, video, duration)
            elif args.seconds is not None:
                parser.error("--seconds applies to --webcam only")
            quality = process_video(
                video,
                args.model or model,
                args.output or output,
                settings,
                start=args.start,
                crop=args.crop,
                webcam_times=clock,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(quality, indent=2))
    print(f"Saved results to {args.output or output}")


if __name__ == "__main__":
    main()
