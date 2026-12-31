"""Repeat the entire pipeline in an isolated output tree and compare tables."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/study.json").read_text(encoding="utf-8"))
    reference = root / cfg["paths"]["results"]
    destination = root / "outputs" / "replicate"
    destination.mkdir(exist_ok=True, parents=True)
    cfg["paths"].update(
        {key: str(destination / key) for key in ("processed", "models", "results")}
    )
    config = destination / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-u", "main.py", "run", "--config", str(config)],
        cwd=root,
        check=True,
    )
    files = sorted(reference.glob("*.csv"))
    if not (reference / "experiments.csv").is_file():
        raise ValueError("Run the reference pipeline first")
    for file in files:
        actual = destination / "results" / file.name
        pd.testing.assert_frame_equal(
            pd.read_csv(file), pd.read_csv(actual), atol=1e-9, rtol=1e-9
        )
        print(
            file.name,
            "byte-identical"
            if file.read_bytes() == actual.read_bytes()
            else "numeric agreement",
        )
    print(f"Verified {len(files)} CSV tables.")


if __name__ == "__main__":
    main()
