"""running4ever command-line entry point. Run from the project root."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "report", "sample"])
    parser.add_argument("--config", type=Path, default=Path("configs/study.json"))
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Write just the primary study under outputs/core",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "run":
        from experiments.run import run

        if args.core_only:
            for key in ("results", "processed", "models"):
                config["paths"][key] = f"outputs/core/{key}"
        run(config, core_only=args.core_only)
    elif args.command == "sample":
        from experiments.study import force_reference, make_features
        from src.data.fukuchi import load_trial

        trial = load_trial(
            Path(config["paths"]["raw"]),
            "RBDS001runT25",
            offset_s=config["force_offset_s"],
        )
        motion = make_features(trial.t, trial.points, config["movement"])
        print(
            trial.name,
            len(force_reference(trial, config["force"])[-1]),
            "complete contacts",
            motion.shape,
            "movement matrix",
            round(trial.sync_r, 4),
            "zero-shift correlation",
        )
    else:
        from src.visualization.report import generate

        generate(config)


if __name__ == "__main__":
    main()
