"""Fetch paired dynamic text exports, static calibration and metadata in Fukuchi v5."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"
INDEX = "https://api.figshare.com/v2/articles/4543435/versions/5"
PAIR = re.compile(r"RBDS(\d{3})runT(25|35|45)(markers|forces)\.txt")


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            sleep(2**attempt)


def download(item: dict) -> None:
    path = DEST / item["name"]
    expected = item["computed_md5"]

    def valid(data: bytes) -> bool:
        return (
            len(data) == item["size"]
            and md5(data, usedforsecurity=False).hexdigest() == expected
        )

    if path.exists() and valid(path.read_bytes()):
        return
    data = fetch(f"https://ndownloader.figshare.com/files/{item['id']}")
    if not valid(data):
        raise ValueError(f"Figshare checksum or size mismatch for {path.name}")
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    temporary.replace(path)
    print("Verified", path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", action="store_true", help="Check runner 001 at 2.5 m/s only"
    )
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "configs" / "files.json"
    if not manifest.exists():
        raw = json.loads(fetch(INDEX))
        if raw["version"] != 5:
            raise ValueError("Unexpected release")
        items = [
            {k: f[k] for k in ("name", "id", "computed_md5", "size")}
            for f in raw["files"]
            if PAIR.fullmatch(f["name"])
            or re.fullmatch(r"RBDS\d{3}static\.txt", f["name"])
            or f["id"] in (39452932, 39452935, 7825036)
        ]
        manifest.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    items = json.loads(manifest.read_text(encoding="utf-8"))
    if args.sample:
        items = [
            f
            for f in items
            if f["name"].startswith(
                ("RBDS001runT25", "RBDS001static", "RBDSinfo", "RBDSpipeline")
            )
        ]
    else:
        items.extend(
            json.loads((ROOT / "configs/c3d_files.json").read_text(encoding="utf-8"))
        )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, items))
    print(len(items), "files verified")


if __name__ == "__main__":
    main()
