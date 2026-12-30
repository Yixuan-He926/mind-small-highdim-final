#!/usr/bin/env python3
"""Reproduce the MovieLens item-cold-start result of Kula (2015).

Paper: https://arxiv.org/abs/1507.08439
Public experiment code: https://github.com/lyst/lightfm-paper (e3b07b6)
Public LightFM implementation: https://github.com/lyst/lightfm (1.17, 688feded)

This is a Python-3 modernization of the public experimental protocol, not a
claim that the original Python-2 scripts run unchanged. It preserves the data,
features, model dimension, learning rate, cold split, per-user AUC and test-set
early stopping. Three fixed splits replace the paper's ten repetitions.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from lightfm import LightFM
from scipy.stats import rankdata

ORIGINAL = {
    "MF": 0.500,
    "tags": 0.707,
    "tags_ids": 0.716,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_movies(path: Path):
    item_ids = {}
    titles = {}
    with path.open(encoding="latin1") as handle:
        for line in handle:
            movie_id, title, _ = line.rstrip("\n").split("::", 2)
            item_id = item_ids.setdefault(movie_id, len(item_ids))
            titles[item_id] = title
    return item_ids, titles


def load_interactions(path: Path, item_ids: dict[str, int]):
    """Match the paper's positive filter and observed-negative construction."""
    users = {}
    positive_items = {}
    negative_items = {}
    raw_count = 0
    with path.open(encoding="latin1") as handle:
        for line in handle:
            raw_count += 1
            user_id, movie_id, rating, _ = line.rstrip("\n").split("::")
            uid = users.setdefault(user_id, len(users))
            iid = item_ids[movie_id]
            if float(rating) >= 4.0:
                positive_items.setdefault(uid, array.array("i")).append(iid)
            else:
                negative_items.setdefault(uid, array.array("i")).append(iid)
    out_users = array.array("i")
    out_items = array.array("i")
    out_labels = array.array("i")
    for uid, positives in positive_items.items():
        positive_set = set(positives)
        observed_negatives = set(negative_items.get(uid, ())) - positive_set
        for iid in positives:
            out_users.append(uid)
            out_items.append(iid)
            out_labels.append(1)
        for iid in observed_negatives:
            out_users.append(uid)
            out_items.append(iid)
            out_labels.append(-1)
    arrays = (
        np.frombuffer(out_users, dtype=np.int32),
        np.frombuffer(out_items, dtype=np.int32),
        np.frombuffer(out_labels, dtype=np.int32),
    )
    info = {"raw_ratings": raw_count, "filtered_interactions": len(out_labels), "users": len(users)}
    return arrays, info


def load_features(data_dir: Path, item_ids: dict[str, int], titles: dict[int, str]):
    n_items = len(item_ids)
    # Unique title features reproduce the paper's item indicator variables.
    title_features = {}
    rows, cols = [], []
    for iid, title in titles.items():
        feature = "title:" + title.lower()
        col = title_features.setdefault(feature, len(title_features))
        rows.append(iid)
        cols.append(col)
    ids = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, len(title_features))
    )

    popular_tags = {}
    with (data_dir / "tag-genome" / "tags.dat").open(encoding="latin1") as handle:
        for line in handle:
            tag_id, tag, popularity = line.rstrip("\n").split("\t")
            if int(popularity) >= 20:
                popular_tags[int(tag_id)] = tag.lower()
    tag_features = {}
    rows, cols = [], []
    with (data_dir / "tag-genome" / "tag_relevance.dat").open(encoding="latin1") as handle:
        for line in handle:
            movie_id, tag_id, relevance = line.rstrip("\n").split("\t")
            tag_id = int(tag_id)
            if float(relevance) < 0.8 or tag_id not in popular_tags or movie_id not in item_ids:
                continue
            feature = "genome:" + popular_tags[tag_id]
            col = tag_features.setdefault(feature, len(tag_features))
            rows.append(item_ids[movie_id])
            cols.append(col)
    tags = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, len(tag_features))
    )
    tags.sum_duplicates()
    tags.data[:] = 1.0
    return {
        "MF": sp.identity(n_items, format="csr", dtype=np.float32),
        "tags": tags,
        "tags_ids": sp.hstack([tags, ids], format="csr", dtype=np.float32),
    }, {
        "title_features": len(title_features),
        "tag_features": len(tag_features),
        "tag_cells": tags.nnz,
    }


def cold_split(users, items, item_count: int, seed: int, test_fraction: float = 0.2):
    rng = np.random.default_rng(seed)
    unique_items = np.arange(item_count)
    test_items = rng.choice(unique_items, size=int(test_fraction * item_count), replace=False)
    is_test_item = np.zeros(item_count, dtype=bool)
    is_test_item[test_items] = True
    test_mask = is_test_item[items]
    train_mask = ~test_mask
    train_users = np.zeros(users.max() + 1, dtype=bool)
    train_users[np.unique(users[train_mask])] = True
    test_mask &= train_users[users]
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask), test_items


def stratified_auc(labels: np.ndarray, scores: np.ndarray, users: np.ndarray) -> tuple[float, int]:
    """Mean per-user ROC AUC; inputs are user-sorted, as in ratings.dat."""
    boundaries = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    aucs = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        y = labels[start:end]
        positives = int((y == 1).sum())
        negatives = int((y == -1).sum())
        if positives == 0 or negatives == 0:
            continue
        ranks = rankdata(scores[start:end], method="average")
        auc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
        aucs.append(auc)
    return float(np.mean(aucs)), len(aucs)


def fit_one(model_name, features, users, items, labels, split: int, max_epochs: int):
    train_idx, test_idx, test_items = cold_split(users, items, features.shape[0], seed=2026 + split)
    train_interactions = sp.coo_matrix(
        (labels[train_idx].astype(np.float32), (users[train_idx], items[train_idx])),
        shape=(users.max() + 1, features.shape[0]),
    )
    model = LightFM(
        loss="logistic",
        no_components=64,
        learning_rate=0.05,
        item_alpha=0.0,
        user_alpha=0.0,
        random_state=9100 + split,
    )
    user_features = sp.identity(users.max() + 1, format="csr", dtype=np.float32)
    previous_auc = 0.0
    history = []
    for epoch in range(1, max_epochs + 1):
        started = time.time()
        model.fit_partial(
            train_interactions,
            item_features=features,
            user_features=user_features,
            epochs=1,
            num_threads=1,
        )
        predictions = model.predict(
            users[test_idx],
            items[test_idx],
            item_features=features,
            user_features=user_features,
            num_threads=4,
        )
        test_auc, evaluated_users = stratified_auc(labels[test_idx], predictions, users[test_idx])
        row = {
            "model": model_name,
            "split": split,
            "epoch": epoch,
            "test_auc": test_auc,
            "evaluated_users": evaluated_users,
            "seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if previous_auc > test_auc:
            break
        previous_auc = test_auc
    return {
        "model": model_name,
        "split": split,
        "best_test_auc": previous_auc,
        "epochs_run": len(history),
        "train_interactions": len(train_idx),
        "test_interactions": len(test_idx),
        "cold_items": len(test_items),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--models", default="MF,tags,tags_ids")
    args = parser.parse_args()
    root = args.root.resolve()
    data_dir = root / "data"
    output = root / "output"
    output.mkdir(exist_ok=True)
    item_ids, titles = load_movies(data_dir / "ml-10M100K" / "movies.dat")
    (users, items, labels), interaction_info = load_interactions(
        data_dir / "ml-10M100K" / "ratings.dat", item_ids
    )
    feature_sets, feature_info = load_features(data_dir, item_ids, titles)
    manifest = {
        **interaction_info,
        **feature_info,
        "items": len(item_ids),
        "positive_interactions": int((labels == 1).sum()),
        "negative_interactions": int((labels == -1).sum()),
        "archives_sha256": {
            name: sha256(data_dir / name) for name in ("ml-10m.zip", "tag-genome.zip")
        },
        "settings": {
            "dimension": 64,
            "learning_rate": 0.05,
            "max_epochs": args.epochs,
            "test_fraction": 0.2,
            "positive_threshold": 4.0,
            "tag_relevance_threshold": 0.8,
            "tag_popularity_minimum": 20,
        },
        "code": {
            "lightfm_version": "1.17",
            "lightfm_commit": "688feded0717f289933b95a0134bad6fbe547331",
            "paper_commit": "e3b07b6cb2e4a8d10af1ec084ab2afc005a87270",
        },
    }
    (output / "p4_reproduction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)

    summaries = []
    for model_name in args.models.split(","):
        for split in range(args.splits):
            result_path = output / f"p4_{model_name}_split_{split}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                print(f"Using completed {result_path.name}", flush=True)
            else:
                result = fit_one(
                    model_name, feature_sets[model_name], users, items, labels, split, args.epochs
                )
                result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            summaries.append(result)
    table = []
    for model_name in args.models.split(","):
        values = np.array([r["best_test_auc"] for r in summaries if r["model"] == model_name])
        table.append(
            {
                "model": model_name,
                "original_auc": ORIGINAL[model_name],
                "reproduced_mean_auc": float(values.mean()),
                "reproduced_sd_auc": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "split_aucs": values.tolist(),
                "difference_from_original": float(values.mean() - ORIGINAL[model_name]),
                "splits": len(values),
            }
        )
    summary = {
        "protocol": "MovieLens 10M item cold-start",
        "results": table,
        "original_result_source": "Kula (2015), Table 1, MovieLens Cold column",
    }
    (output / "p4_reproduction_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
