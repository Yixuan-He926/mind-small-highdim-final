#!/usr/bin/env python3
"""Download, extract and cryptographically verify all project data.

Raw data source: Microsoft Recommenders' Hugging Face mirror of MIND-small.
The supplied embedding metadata contains hashes of the original news.tsv files;
these hashes are treated as an identity check, not as optional documentation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

URLS = {
    "train": "https://hf-mirror.com/datasets/Recommenders/MIND/resolve/main/MINDsmall_train.zip",
    "dev": "https://hf-mirror.com/datasets/Recommenders/MIND/resolve/main/MINDsmall_dev.zip",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using existing {destination.name} ({destination.stat().st_size:,} bytes)")
        return
    request = urllib.request.Request(url, headers={"User-Agent": "mind-final-project/1.0"})
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    temporary.replace(destination)
    print(f"Downloaded {destination.name} ({destination.stat().st_size:,} bytes)")


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        root = destination.resolve()
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive member: {member.filename}")
        archive.extractall(destination)


def extract_given(given_zip: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(given_zip) as archive:
        for member in archive.infolist():
            if not member.filename.startswith("data/") or member.is_dir():
                continue
            target = destination / Path(member.filename).name
            if not target.exists() or target.stat().st_size != member.file_size:
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
            print(f"Prepared {target.name} ({target.stat().st_size:,} bytes)")


def verify_given(given_dir: Path) -> dict:
    metadata = json.loads((given_dir / "embedding_metadata.json").read_text(encoding="utf-8"))
    for filename, expected in metadata["sha256"].items():
        actual = sha256_file(given_dir / filename)
        if actual != expected:
            raise ValueError(f"{filename}: SHA-256 mismatch: {actual} != {expected}")
    return metadata


def index_news(given_dir: Path) -> tuple[dict[str, tuple[int, str]], int]:
    index = {}
    with (given_dir / "news_embedding_index.tsv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            news_id = row["news_id"]
            if news_id in index:
                raise ValueError(f"Duplicate embedding index news_id: {news_id}")
            index[news_id] = (int(row["row"]), row["text_sha256"])
    return index, len(index)


def verify_news_text(raw_dir: Path, given_dir: Path, metadata: dict) -> dict:
    index, index_rows = index_news(given_dir)
    seen = set()
    source_hashes = {}
    counts = {}
    for source in ("train", "dev"):
        news_path = raw_dir / source / "news.tsv"
        source_hash = sha256_file(news_path)
        source_hashes[source] = source_hash
        expected = metadata["source_news_sha256"][source]
        if source_hash != expected:
            raise ValueError(
                f"{source}/news.tsv is not the version used for the supplied embeddings: "
                f"{source_hash} != {expected}"
            )
        count = 0
        with news_path.open(encoding="utf-8") as handle:
            for line in handle:
                # MIND TSV fields are positional, not RFC-4180 quoted CSV. Using
                # csv.reader would remove literal quote characters from titles.
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) < 5:
                    raise ValueError(f"Malformed news row in {news_path}: {fields!r}")
                news_id, title, abstract = fields[0], fields[3], fields[4]
                if news_id in seen:
                    continue
                seen.add(news_id)
                if news_id not in index:
                    raise ValueError(f"Missing embedding index entry: {news_id}")
                text = (title.strip() + " " + abstract.strip()).strip()
                text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if text_hash != index[news_id][1]:
                    raise ValueError(f"Embedding text hash mismatch: {news_id}")
                count += 1
        counts[source] = count
    if seen != set(index):
        missing = sorted(set(index) - seen)[:10]
        raise ValueError(f"Embedding index and raw news differ; first unmatched IDs: {missing}")
    return {
        "source_news_sha256": source_hashes,
        "unique_news_per_source_after_global_dedup": counts,
        "verified_unique_news": len(seen),
        "embedding_index_rows": index_rows,
    }


def verify_splits(given_dir: Path, raw_dir: Path) -> dict:
    with (given_dir / "sample_split.csv").open(encoding="utf-8-sig", newline="") as handle:
        split_rows = list(csv.DictReader(handle))
    split_ids = {(row["source"], row["split"], row["impression_id"]) for row in split_rows}
    if len(split_ids) != len(split_rows):
        raise ValueError("sample_split.csv contains duplicate keys")
    raw_ids = {}
    for source in ("train", "dev"):
        with (raw_dir / source / "behaviors.tsv").open(encoding="utf-8") as handle:
            raw_ids[source] = {line.split("\t", 1)[0] for line in handle if line.strip()}
    counts = Counter((row["source"], row["split"]) for row in split_rows)
    for row in split_rows:
        if row["impression_id"] not in raw_ids[row["source"]]:
            raise ValueError(f"Split impression absent from raw data: {row}")
    return {
        "split_counts": {
            f"{source}/{split}": count for (source, split), count in sorted(counts.items())
        },
        "raw_impression_counts": {source: len(ids) for source, ids in raw_ids.items()},
        "split_rows": len(split_rows),
        "split_keys_unique": True,
        "all_split_ids_matched": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--given-zip", type=Path, default=None, help="Optional path to the assignment data ZIP"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    raw_dir = root / "data" / "raw"
    given_dir = root / "data" / "given"
    raw_dir.mkdir(parents=True, exist_ok=True)

    archives = {}
    for source, url in URLS.items():
        archive = raw_dir / f"MINDsmall_{source}.zip"
        download(url, archive)
        safe_extract(archive, raw_dir / source)
        archives[source] = {"url": url, "path": str(archive), "sha256": sha256_file(archive)}

    if args.given_zip is not None:
        extract_given(args.given_zip, given_dir)
    else:
        print(f"Using existing attachment files in {given_dir}")
    metadata = verify_given(given_dir)
    manifest = {
        "raw_archives": archives,
        "embedding_model": metadata["model"],
        "embedding_revision": metadata["revision"],
        "embedding_dimension": metadata["dimension"],
        **verify_news_text(raw_dir, given_dir, metadata),
        **verify_splits(given_dir, raw_dir),
    }
    output = root / "data" / "data_manifest.json"
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"All identity checks passed. Manifest: {output}")


if __name__ == "__main__":
    main()
