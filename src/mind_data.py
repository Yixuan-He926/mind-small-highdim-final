#!/usr/bin/env python3
"""Build model-ready arrays from the verified MIND-small files.

The processing is deliberately literal: MIND TSV files are split on tabs rather
than parsed as quoted CSV. Only impressions named by sample_split.csv enter the
three experiment files. No labels from E1/E2 are used by this script beyond
serialising them for the later, frozen evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
SPLIT_NAMES = ("train", "validation", "late")


def read_embedding_index(given_dir: Path) -> tuple[dict[str, int], list[str]]:
    mapping: dict[str, int] = {}
    rows: list[tuple[int, str]] = []
    with (given_dir / "news_embedding_index.tsv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            news_id, row_number = row["news_id"], int(row["row"])
            mapping[news_id] = row_number
            rows.append((row_number, news_id))
    rows.sort()
    if [row for row, _ in rows] != list(range(len(rows))):
        raise ValueError("Embedding rows are not a contiguous zero-based index")
    return mapping, [news_id for _, news_id in rows]


def build_news_metadata(root: Path, mapping: dict[str, int], ordered_ids: list[str]) -> None:
    categories = [""] * len(ordered_ids)
    subcategories = [""] * len(ordered_ids)
    seen = set()
    for source in ("train", "dev"):
        path = root / "data" / "raw" / source / "news.tsv"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                fields = line.rstrip("\r\n").split("\t")
                news_id = fields[0]
                if news_id in seen:
                    continue
                seen.add(news_id)
                row = mapping[news_id]
                categories[row] = fields[1]
                subcategories[row] = fields[2]
    if len(seen) != len(ordered_ids):
        raise ValueError("Raw news and embedding index do not describe the same news set")
    output = root / "data" / "processed" / "news_metadata.tsv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["row", "news_id", "category", "subcategory"])
        writer.writerows(zip(range(len(ordered_ids)), ordered_ids, categories, subcategories))


def read_split_keys(given_dir: Path) -> dict[str, dict[str, set[str]]]:
    keys = {"train": {"development": set()}, "dev": {"E1": set(), "E2": set()}}
    with (given_dir / "sample_split.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            keys[row["source"]][row["split"]].add(row["impression_id"])
    return keys


def parse_behaviors(path: Path, wanted_ids: set[str], mapping: dict[str, int]) -> list[dict]:
    records = []
    matched = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected 5 fields, got {len(fields)}")
            impression_id, user_id, time_text, history_text, candidates_text = fields
            if impression_id not in wanted_ids:
                continue
            matched.add(impression_id)
            timestamp = int(datetime.strptime(time_text, TIME_FORMAT).timestamp())
            history_ids = history_text.split() if history_text else []
            history_rows = [mapping[news_id] for news_id in history_ids]
            candidate_rows, labels = [], []
            for token in candidates_text.split():
                news_id, separator, label_text = token.rpartition("-")
                if not separator or label_text not in {"0", "1"}:
                    raise ValueError(
                        f"{path}:{line_number}: unlabeled or malformed candidate {token!r}"
                    )
                candidate_rows.append(mapping[news_id])
                labels.append(int(label_text))
            if not candidate_rows:
                raise ValueError(f"{path}:{line_number}: empty candidate list")
            records.append({
                "impression_id": int(impression_id),
                "user_id": user_id,
                "time": timestamp,
                "time_text": time_text,
                "history": history_rows,
                "candidates": candidate_rows,
                "labels": labels,
            })
    if matched != wanted_ids:
        raise ValueError(f"Missing {len(wanted_ids - matched)} requested impressions in {path}")
    records.sort(key=lambda row: (row["time"], row["impression_id"]))
    return records


def flatten_records(records: list[dict]) -> dict[str, np.ndarray]:
    n = len(records)
    history_offsets = np.zeros(n + 1, dtype=np.int64)
    candidate_offsets = np.zeros(n + 1, dtype=np.int64)
    for i, record in enumerate(records):
        history_offsets[i + 1] = history_offsets[i] + len(record["history"])
        candidate_offsets[i + 1] = candidate_offsets[i] + len(record["candidates"])
    history_news = np.empty(history_offsets[-1], dtype=np.int32)
    candidate_news = np.empty(candidate_offsets[-1], dtype=np.int32)
    labels = np.empty(candidate_offsets[-1], dtype=np.int8)
    for i, record in enumerate(records):
        hs, he = history_offsets[i], history_offsets[i + 1]
        cs, ce = candidate_offsets[i], candidate_offsets[i + 1]
        history_news[hs:he] = record["history"]
        candidate_news[cs:ce] = record["candidates"]
        labels[cs:ce] = record["labels"]
    return {
        "impression_id": np.asarray([r["impression_id"] for r in records], dtype=np.int32),
        "user_id": np.asarray([r["user_id"] for r in records]),
        "time": np.asarray([r["time"] for r in records], dtype=np.int64),
        "history_offsets": history_offsets,
        "history_news": history_news,
        "candidate_offsets": candidate_offsets,
        "candidate_news": candidate_news,
        "labels": labels,
    }


def add_development_partitions(arrays: dict[str, np.ndarray]) -> dict:
    n = len(arrays["impression_id"])
    times = arrays["time"]
    first_boundary = int(n * 0.60)
    second_boundary = int(n * 0.80)
    first_time = int(times[first_boundary])
    second_time = int(times[second_boundary])
    split = np.where(times < first_time, 0, np.where(times < second_time, 1, 2)).astype(np.int8)
    arrays["time_split"] = split
    train_users = set(arrays["user_id"][split == 0].tolist())
    arrays["seen_user_early"] = np.asarray(
        [user in train_users for user in arrays["user_id"]], dtype=bool
    )
    info = {
        "rule": (
            "time < 60% boundary => train; time < 80% boundary => validation; otherwise late;"
            " boundary timestamps stay whole"
        ),
        "boundary_times": [
            datetime.fromtimestamp(first_time).isoformat(),
            datetime.fromtimestamp(second_time).isoformat(),
        ],
        "counts": {name: int((split == code).sum()) for code, name in enumerate(SPLIT_NAMES)},
        "time_ranges": {},
        "seen_users_among_train_impressions": len(train_users),
    }
    for code, name in enumerate(SPLIT_NAMES):
        selected = times[split == code]
        info["time_ranges"][name] = [
            datetime.fromtimestamp(int(selected.min())).isoformat(),
            datetime.fromtimestamp(int(selected.max())).isoformat(),
        ]
        users = arrays["user_id"][split == code]
        info["counts"][name + "_seen_user_impressions"] = int(
            arrays["seen_user_early"][split == code].sum()
        )
        info["counts"][name + "_unique_users"] = len(set(users.tolist()))
    return info


def history_features(
    root: Path, name: str, arrays: dict[str, np.ndarray], embeddings: np.ndarray
) -> None:
    n = len(arrays["impression_id"])
    full = np.zeros((n, embeddings.shape[1]), dtype=np.float32)
    last5 = np.zeros_like(full)
    offsets, news = arrays["history_offsets"], arrays["history_news"]
    for i in range(n):
        rows = news[offsets[i] : offsets[i + 1]]
        if len(rows):
            full[i] = np.asarray(embeddings[rows]).mean(axis=0)
            recent = rows[-5:]
            last5[i] = np.asarray(embeddings[recent]).mean(axis=0)
    np.save(root / "data" / "processed" / f"{name}_history_full.npy", full)
    np.save(root / "data" / "processed" / f"{name}_history_last5.npy", last5)


def basic_stats(name: str, arrays: dict[str, np.ndarray]) -> dict:
    offsets, labels = arrays["candidate_offsets"], arrays["labels"]
    list_sizes = np.diff(offsets)
    positives = np.add.reduceat(labels, offsets[:-1])
    history_sizes = np.diff(arrays["history_offsets"])
    return {
        "impressions": len(list_sizes),
        "candidate_rows": int(len(labels)),
        "clicked_rows": int(labels.sum()),
        "candidate_ctr": float(labels.mean()),
        "candidate_list_size": summary(list_sizes),
        "history_length": summary(history_sizes),
        "empty_history_impressions": int((history_sizes == 0).sum()),
        "no_positive_impressions": int((positives == 0).sum()),
        "no_negative_impressions": int((positives == list_sizes).sum()),
        "common_metric_cohort": int(((positives > 0) & (positives < list_sizes)).sum()),
    }


def summary(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": int(np.min(values)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": int(np.max(values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    processed = root / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    mapping, ordered_ids = read_embedding_index(root / "data" / "given")
    build_news_metadata(root, mapping, ordered_ids)
    embeddings = np.load(root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
    if embeddings.shape != (len(mapping), 384) or embeddings.dtype != np.float32:
        raise ValueError(f"Unexpected embedding array: {embeddings.shape}, {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinity")
    norms = np.linalg.norm(embeddings, axis=1)
    if float(np.max(np.abs(norms - 1.0))) > 2e-5:
        raise ValueError("Supplied embeddings are not L2-normalised as documented")

    keys = read_split_keys(root / "data" / "given")
    stats = {
        "news": {
            "rows": len(mapping),
            "dimension": 384,
            "max_norm_error": float(np.max(np.abs(norms - 1.0))),
        }
    }
    for name, source in (("development", "train"), ("E1", "dev"), ("E2", "dev")):
        records = parse_behaviors(
            root / "data" / "raw" / source / "behaviors.tsv",
            keys[source][name],
            mapping,
        )
        arrays = flatten_records(records)
        if name == "development":
            stats["time_partition"] = add_development_partitions(arrays)
        np.savez_compressed(processed / f"{name}.npz", **arrays)
        history_features(root, name, arrays, embeddings)
        stats[name] = basic_stats(name, arrays)
        if name == "development":
            stats[name]["per_time_partition"] = {}
            for code, partition in enumerate(SPLIT_NAMES):
                indices = np.flatnonzero(arrays["time_split"] == code)
                subset = {key: value for key, value in arrays.items()}
                # Candidate-level statistics are computed directly for the time cohort.
                candidate_mask = np.zeros(len(arrays["labels"]), dtype=bool)
                for i in indices:
                    candidate_mask[
                        arrays["candidate_offsets"][i] : arrays["candidate_offsets"][i + 1]
                    ] = True
                cohort_labels = arrays["labels"][candidate_mask]
                sizes = np.diff(arrays["candidate_offsets"])[indices]
                positives = np.add.reduceat(arrays["labels"], arrays["candidate_offsets"][:-1])[
                    indices
                ]
                stats[name]["per_time_partition"][partition] = {
                    "impressions": len(indices),
                    "candidate_rows": int(candidate_mask.sum()),
                    "candidate_ctr": float(cohort_labels.mean()),
                    "seen_user_impressions": int(arrays["seen_user_early"][indices].sum()),
                    "common_metric_cohort": int(((positives > 0) & (positives < sizes)).sum()),
                }
    output = processed / "processed_data_summary.json"
    output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
