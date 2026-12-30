#!/usr/bin/env python3
"""Download and verify the public data used in the LightFM reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "ml-10m.zip": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
        "sha256": "813c411ccb6122564edfe752e7f80c4dcc5aa25fa94c93622f6877a7ba252862",
    },
    "tag-genome.zip": {
        "url": "https://files.grouplens.org/datasets/tag-genome/tag-genome.zip",
        "sha256": "389e895fcf58144f89cae1f45d6f44430ed2ce6b6db988d0037e6643b23bc786",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "lightfm")
    args = parser.parse_args()
    data = args.root.resolve() / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for filename, source in SOURCES.items():
        archive = data / filename
        if not archive.exists():
            download(source["url"], archive)
        observed = sha256(archive)
        if observed != source["sha256"]:
            raise ValueError(f"Hash mismatch for {filename}: {observed}")
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(data)
        manifest[filename] = {**source, "observed_sha256": observed}
    (args.root.resolve() / "output").mkdir(exist_ok=True)
    (args.root.resolve() / "output" / "p4_data_download.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
