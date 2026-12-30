#!/usr/bin/env python3
"""Reproducible post-hoc diagnostics used in the report.

Outputs (all derived from existing predictions, processed arrays and final
model checkpoints; no model is retrained and no frozen file is modified):

* results/tables/p2_unseen_history_mechanism.csv
* results/tables/p2_late_unseen_history_mechanism.csv
* results/tables/p3_epoch_steps_diagnostics.csv
* results/tables/p2_model_weight_diagnostics.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from ranking import evaluate_scores, load_arrays, load_prediction
from run_development import split_development

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
PREDICTIONS = ROOT / "results" / "predictions"
BINS = ((0, 0, "0"), (1, 5, "1–5"), (6, 20, "6–20"), (21, 50, "21–50"), (51, 10**9, ">50"))


def impression_mrr(arrays, scores):
    return evaluate_scores(arrays, scores)["MRR"]


def history_bins(arrays):
    lengths = np.diff(arrays["history_offsets"])
    labels = np.empty(len(lengths), dtype=object)
    for low, high, label in BINS:
        labels[(lengths >= low) & (lengths <= high)] = label
    if any(label is None for label in labels):
        raise ValueError("Unassigned history bin")
    return labels


def unseen_mechanism():
    _, _, validation, late = split_development(ROOT)
    p2 = json.loads(
        (ROOT / "results" / "configs" / "p2_frozen_config.json").read_text(encoding="utf-8")
    )
    reg = float(p2["best_both_key"].rsplit("_", 1)[1])
    files = {
        "content": "p1_content_dual_full.npz",
        "item": f"p2_item_full_lambda_{reg:.0e}.npz",
        "user": f"p2_user_full_lambda_{reg:.0e}.npz",
        "both": f"p2_both_full_lambda_{reg:.0e}.npz",
    }
    arrays = validation
    bins = history_bins(arrays)
    masks = {}
    for key, filename in files.items():
        prediction = load_prediction(PREDICTIONS / filename)
        for identity in ("impression_id", "candidate_offsets", "candidate_news", "labels"):
            if not np.array_equal(prediction[identity], arrays[identity]):
                raise ValueError(f"Identity mismatch: {filename}/{identity}")
        masks[key] = impression_mrr(arrays, prediction["scores"])

    unseen = ~arrays["seen_user_early"]
    rows = []
    for _, _, label in BINS:
        mask = unseen & (bins == label)
        row = {"history_bin": label, "n_unseen": int(mask.sum())}
        for key in files:
            row[f"{key}_MRR"] = float(masks[key][mask].mean()) if mask.any() else np.nan
        row["both_minus_content"] = row["both_MRR"] - row["content_MRR"]
        row["item_minus_content"] = row["item_MRR"] - row["content_MRR"]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "p2_unseen_history_mechanism.csv", index=False)

    late_bins = history_bins(late)
    late_seen = late["seen_user_early"]
    selected = load_prediction(PREDICTIONS / "late_selected_once.npz")
    comparator = load_prediction(PREDICTIONS / "late_comparator_once.npz")
    for prediction in (selected, comparator):
        for identity in ("impression_id", "candidate_offsets", "candidate_news", "labels"):
            if not np.array_equal(prediction[identity], late[identity]):
                raise ValueError(f"Late identity mismatch: {identity}")
    selected_mrr = impression_mrr(late, selected["scores"])
    comparator_mrr = impression_mrr(late, comparator["scores"])
    late_rows = []
    for _, _, label in BINS:
        mask = (~late_seen) & (late_bins == label)
        late_rows.append(
            {
                "history_bin": label,
                "n_unseen": int(mask.sum()),
                "selected_MRR": float(selected_mrr[mask].mean()) if mask.any() else np.nan,
                "comparator_MRR": float(comparator_mrr[mask].mean()) if mask.any() else np.nan,
                "selected_minus_comparator": (
                    float((selected_mrr - comparator_mrr)[mask].mean()) if mask.any() else np.nan
                ),
            }
        )
    pd.DataFrame(late_rows).to_csv(TABLES / "p2_late_unseen_history_mechanism.csv", index=False)


def p3_epoch_steps():
    runs = pd.read_csv(TABLES / "p3_all_runs.csv")
    runs["batches_per_epoch"] = runs["training_impressions"].map(lambda n: math.ceil(n / 256))
    runs["best_steps"] = runs["batches_per_epoch"] * runs["best_epoch"]
    grouped = (
        runs.groupby(["rho", "structure", "history"], as_index=False)
        .agg(
            replicates=("best_epoch", "size"),
            training_impressions=("training_impressions", "first"),
            batches_per_epoch=("batches_per_epoch", "first"),
            best_epoch_mean=("best_epoch", "mean"),
            best_epoch_min=("best_epoch", "min"),
            best_epoch_max=("best_epoch", "max"),
            best_steps_mean=("best_steps", "mean"),
        )
        .sort_values(["rho", "structure", "history"])
    )
    grouped.to_csv(TABLES / "p3_epoch_steps_diagnostics.csv", index=False)


def model_weight_diagnostics():
    development = load_arrays(ROOT, "development")
    exposures = np.bincount(development["candidate_news"], minlength=65238).astype(float)
    clicks = np.bincount(
        development["candidate_news"], weights=development["labels"], minlength=65238
    )
    ctr = (clicks + 1.0) / (exposures + 2.0)
    mapping = np.load(ROOT / "results" / "logs" / "final_id_mappings.npz")["news_mapping"]
    rows = []
    for seed in (11, 22, 33):
        state = torch.load(ROOT / "results" / "logs" / f"final_model_seed_{seed}.pt")
        bias = state["item_bias.weight"].squeeze(1).numpy()
        item = state["item_embedding.weight"].numpy()
        user = state["user_embedding.weight"].numpy()
        seen_news = np.flatnonzero(mapping > 0)
        item_bias = bias[mapping[seen_news]]
        item_norm = np.linalg.norm(item[mapping[seen_news]], axis=1)
        user_norm = np.linalg.norm(user[1:], axis=1)
        rows.append(
            {
                "seed": seed,
                "seen_news_items": int(len(seen_news)),
                "item_bias_spearman_with_ctr": float(
                    spearmanr(item_bias, ctr[seen_news]).statistic
                ),
                "item_bias_sd": float(item_bias.std()),
                "item_residual_norm_mean": float(item_norm.mean()),
                "user_residual_norm_mean": float(user_norm.mean()),
            }
        )
    (TABLES / "p2_model_weight_diagnostics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    unseen_mechanism()
    p3_epoch_steps()
    model_weight_diagnostics()
    print("Wrote diagnostic tables")


if __name__ == "__main__":
    main()
