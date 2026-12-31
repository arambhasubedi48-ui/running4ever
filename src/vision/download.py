"""Fetch and verify the pretrained model and optional CC BY 4.0 test video."""

import argparse
from hashlib import sha256
from pathlib import Path

import requests

MODEL = Path("models/pose_landmarker_full.task")
VIDEO = Path("data/samples/vision/arellano_s1.ogv")
ASSETS = {
    MODEL: (
        (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/1/pose_landmarker_full.task"
        ),
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    ),
    VIDEO: (
        (
            "https://upload.wikimedia.org/wikipedia/commons/9/94/"
            "Effect-of-Running-Speed-and-Leg-Prostheses-on-Mediolateral-Foot-Placement-"
            "and-Its-Variability-pone.0115637.s003.ogv"
        ),
        "373b886e2b401295e67f0e449af60bea39077f67429f403f7c241528097483d5",
    ),
}


def fetch(path: Path) -> None:
    url, digest = ASSETS[path]
    if path.exists():
        content = path.read_bytes()
    else:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        content = response.content
    if sha256(content).hexdigest() != digest:
        raise ValueError(
            f"Checksum mismatch for {path}. Verify the source before retrying."
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print(f"Verified {path} (SHA256 {digest})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="Also fetch the treadmill clip"
    )
    args = parser.parse_args()
    fetch(MODEL)
    if args.demo:
        fetch(VIDEO)
        print(
            "Arellano et al. (2015), S1 Video, CC BY 4.0, doi:10.1371/journal.pone.0115637"
        )


if __name__ == "__main__":
    main()
