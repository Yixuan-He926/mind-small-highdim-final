#!/usr/bin/env python3
"""Independently recompute report tables from saved candidate-level predictions."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as student_t
import torch

from ranking import evaluate_scores, load_arrays, load_prediction, paired_bootstrap
from run_development import split_development

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
PREDICTIONS = ROOT / "results" / "predictions"
METRICS = ("MRR", "nDCG@5", "nDCG@10", "AUC")

checks = []
max_metric_error = 0.0


def record(name, passed, details=""):
    checks.append({"name": name, "passed": bool(passed), "details": details})


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prediction_metrics(filename, arrays):
    global max_metric_error
    prediction = load_prediction(PREDICTIONS / filename)
    for key in ("impression_id", "candidate_offsets", "candidate_news", "labels"):
        if not np.array_equal(prediction[key], arrays[key]):
            raise ValueError(f"Prediction identity mismatch: {filename}, {key}")
    return evaluate_scores(arrays, prediction["scores"])


def compare_value(name, observed, expected, tolerance=2e-6):
    global max_metric_error
    error = abs(float(observed) - float(expected))
    max_metric_error = max(max_metric_error, error)
    if error > tolerance:
        raise ValueError(f"{name}: observed={observed}, expected={expected}, error={error}")


def mean_sd_ci(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return mean, sd, mean - half, mean + half


def compare_groups(label, frame, metrics, masks):
    for group, mask in masks.items():
        row = frame[frame["group"] == group]
        if len(row) != 1:
            raise ValueError(f"{label}: expected one {group} row, got {len(row)}")
        row = row.iloc[0]
        compare_value(f"{label}/{group}/n", row["n"], int(mask.sum()), tolerance=0)
        if int(mask.sum()) == 0:
            for metric in METRICS:
                if not pd.isna(row[metric]):
                    raise ValueError(f"{label}/{group}/{metric}: empty group must be NaN")
            for column in ("MRR_ci95_low", "MRR_ci95_high"):
                if column in row.index and not pd.isna(row[column]):
                    raise ValueError(f"{label}/{group}/{column}: empty group must be NaN")
            continue
        for metric in METRICS:
            compare_value(f"{label}/{group}/{metric}", row[metric], metrics[metric][mask].mean())


def main():
    manifest = json.loads((ROOT / "data" / "data_manifest.json").read_text(encoding="utf-8"))
    record("split_keys_unique", manifest["split_keys_unique"])
    record("all_split_ids_matched", manifest["all_split_ids_matched"])
    record(
        "news_count", manifest["verified_unique_news"] == 65238 == manifest["embedding_index_rows"]
    )

    _, train, validation, late = split_development(ROOT)
    record(
        "development_time_order",
        train["time"].max()
        < validation["time"].min()
        < validation["time"].max()
        < late["time"].min(),
    )
    record(
        "development_partition_sizes",
        (len(train["impression_id"]), len(validation["impression_id"]), len(late["impression_id"]))
        == (19018, 6339, 6340),
    )

    p1 = pd.read_csv(TABLES / "p1_initial_results.csv")
    p1_files = {
        "p1_popularity": "p1_popularity.npz",
        "p1_content_cos_full": "p1_content_cos_full.npz",
        "p1_content_cos_last5": "p1_content_cos_last5.npz",
        "p1_content_dual_full": "p1_content_dual_full.npz",
    }
    seen = validation["seen_user_early"]
    masks = {"overall": np.ones(len(seen), dtype=bool), "seen": seen, "unseen": ~seen}
    for name, filename in p1_files.items():
        metrics = prediction_metrics(filename, validation)
        compare_groups(f"p1/{name}", p1[p1["model"] == name], metrics, masks)
    record("p1_predictions_recomputed", True)

    p2_cfg = json.loads(
        (ROOT / "results" / "configs" / "p2_frozen_config.json").read_text(encoding="utf-8")
    )
    reg = float(p2_cfg["best_both_key"].rsplit("_", 1)[1])
    p2_files = {"content_full": "p1_content_dual_full.npz", "content_last5": "p2_content_last5.npz"}
    for history in ("full", "last5"):
        for value in (1e-4, 1e-3, 1e-2):
            p2_files[f"both_{history}_{value:.0e}"] = f"p2_both_{history}_lambda_{value:.0e}.npz"
    p2_files["item_full"] = f"p2_item_full_lambda_{reg:.0e}.npz"
    p2_files["user_full"] = f"p2_user_full_lambda_{reg:.0e}.npz"
    p2 = pd.read_csv(TABLES / "p2_all_model_results.csv")
    for name, filename in p2_files.items():
        metrics = prediction_metrics(filename, validation)
        compare_groups(f"p2/{name}", p2[p2["model"] == name], metrics, masks)
    record("p2_predictions_recomputed", True)

    late_table = pd.read_csv(TABLES / "p2_late_holdout_once.csv")
    late_seen = late["seen_user_early"]
    late_masks = {
        "overall": np.ones(len(late_seen), dtype=bool),
        "seen": late_seen,
        "unseen": ~late_seen,
    }
    comparator_name = f"comparator_{p2_cfg['late_comparator']['structure']}"
    for name, filename in (
        ("selected", "late_selected_once.npz"),
        (comparator_name, "late_comparator_once.npz"),
    ):
        metrics = prediction_metrics(filename, late)
        compare_groups(f"late/{name}", late_table[late_table["model"] == name], metrics, late_masks)
    record("late_predictions_recomputed_once", p2_cfg["late_evaluated"])

    p3 = pd.read_csv(TABLES / "p3_all_runs.csv")
    for _, row in p3[p3["rho"] < 1].iterrows():
        name = f"p3_rho_{int(row['rho']*100)}_sample_{int(row['sample_seed'])}_{row['structure']}_{row['history']}"
        if row["adjusted"]:
            name += "_adjusted"
        metrics = prediction_metrics(name + ".npz", validation)
        for metric in METRICS:
            compare_value(f"p3/{name}/{metric}", row[metric], metrics[metric].mean())
    record("p3_subsample_predictions_recomputed", True)

    p3_aggregate = pd.read_csv(TABLES / "p3_aggregate.csv")
    for _, row in p3_aggregate.iterrows():
        group = p3[
            (p3["rho"] == row["rho"])
            & (p3["structure"] == row["structure"])
            & (p3["history"] == row["history"])
            & (p3["regularisation"] == row["regularisation"])
            & (p3["adjusted"] == row["adjusted"])
        ]
        compare_value(f"p3/aggregate/{row.name}/n", len(group), row["replicates"], tolerance=0)
        for metric in ("MRR", "nDCG@10", "AUC"):
            mean, sd, low, high = mean_sd_ci(group[metric])
            compare_value(f"p3/aggregate/{row.name}/{metric}/mean", row[f"{metric}_mean"], mean)
            compare_value(f"p3/aggregate/{row.name}/{metric}/sd", row[f"{metric}_sd"], sd)
            compare_value(f"p3/aggregate/{row.name}/{metric}/low", row[f"{metric}_ci95_low"], low)
            compare_value(
                f"p3/aggregate/{row.name}/{metric}/high", row[f"{metric}_ci95_high"], high
            )
    record("p3_aggregate_recomputed", True)

    p3_pairs = pd.read_csv(TABLES / "p3_paired_comparisons.csv")
    for _, row in p3_pairs.iterrows():
        common = p3["rho"] == row["rho"]
        if row["comparison"] == "hybrid - content":
            common = common & (p3["history"] == row["history"])
            left = p3[common & (p3["structure"] == "both") & ~p3["adjusted"]]
            right = p3[common & (p3["structure"] == "content") & ~p3["adjusted"]]
        elif row["comparison"] == "adjusted hybrid - unadjusted hybrid":
            common = common & (p3["history"] == row["history"])
            left = p3[common & (p3["structure"] == "both") & p3["adjusted"]]
            right = p3[common & (p3["structure"] == "both") & ~p3["adjusted"]]
        elif row["comparison"] in ("last5 - full within content", "last5 - full within both"):
            structure = "content" if row["comparison"].endswith("content") else "both"
            common = common & (p3["structure"] == structure) & ~p3["adjusted"]
            left = p3[common & (p3["history"] == "last5")]
            right = p3[common & (p3["history"] == "full")]
        else:
            raise ValueError(f"Unknown Problem 3 comparison: {row['comparison']}")
        paired = left.merge(right, on="sample_seed", suffixes=("_left", "_right"))
        compare_value(f"p3/pairs/{row.name}/n", len(paired), row["n_pairs"], tolerance=0)
        difference = paired[f"{row['metric']}_left"] - paired[f"{row['metric']}_right"]
        mean, sd, low, high = mean_sd_ci(difference)
        compare_value(f"p3/pairs/{row.name}/mean", row["difference_mean"], mean)
        compare_value(f"p3/pairs/{row.name}/sd", row["difference_sd"], sd)
        compare_value(f"p3/pairs/{row.name}/low", row["ci95_low"], low)
        compare_value(f"p3/pairs/{row.name}/high", row["ci95_high"], high)
    record("p3_paired_intervals_recomputed", True)

    # Post-hoc diagnostics tables derived from saved predictions.
    unseen_mech = pd.read_csv(TABLES / "p2_unseen_history_mechanism.csv")
    val_metrics = {
        "content": prediction_metrics("p1_content_dual_full.npz", validation),
        "item": prediction_metrics(f"p2_item_full_lambda_{reg:.0e}.npz", validation),
        "user": prediction_metrics(f"p2_user_full_lambda_{reg:.0e}.npz", validation),
        "both": prediction_metrics(f"p2_both_full_lambda_{reg:.0e}.npz", validation),
    }
    hist_bins = {
        "0": (0, 0),
        "1–5": (1, 5),
        "6–20": (6, 20),
        "21–50": (21, 50),
        ">50": (51, 10**9),
    }
    validation_hist = np.diff(validation["history_offsets"])
    validation_unseen = ~validation["seen_user_early"]
    for _, row in unseen_mech.iterrows():
        low, high = hist_bins[row["history_bin"]]
        mask = validation_unseen & (validation_hist >= low) & (validation_hist <= high)
        compare_value(f"diag/unseen/{row['history_bin']}/n", row["n_unseen"], mask.sum(), 0)
        for key, metrics in val_metrics.items():
            compare_value(
                f"diag/unseen/{row['history_bin']}/{key}",
                row[f"{key}_MRR"],
                metrics["MRR"][mask].mean(),
            )
        compare_value(
            f"diag/unseen/{row['history_bin']}/both_minus_content",
            row["both_minus_content"],
            (val_metrics["both"]["MRR"] - val_metrics["content"]["MRR"])[mask].mean(),
        )
        compare_value(
            f"diag/unseen/{row['history_bin']}/item_minus_content",
            row["item_minus_content"],
            (val_metrics["item"]["MRR"] - val_metrics["content"]["MRR"])[mask].mean(),
        )
    record("p2_unseen_history_mechanism_recomputed", True)

    late_mech = pd.read_csv(TABLES / "p2_late_unseen_history_mechanism.csv")
    late_selected_metrics = prediction_metrics("late_selected_once.npz", late)
    late_comparator_metrics = prediction_metrics("late_comparator_once.npz", late)
    late_hist = np.diff(late["history_offsets"])
    late_unseen = ~late["seen_user_early"]
    for _, row in late_mech.iterrows():
        low, high = hist_bins[row["history_bin"]]
        mask = late_unseen & (late_hist >= low) & (late_hist <= high)
        compare_value(f"diag/late_unseen/{row['history_bin']}/n", row["n_unseen"], mask.sum(), 0)
        compare_value(
            f"diag/late_unseen/{row['history_bin']}/selected",
            row["selected_MRR"],
            late_selected_metrics["MRR"][mask].mean(),
        )
        compare_value(
            f"diag/late_unseen/{row['history_bin']}/comparator",
            row["comparator_MRR"],
            late_comparator_metrics["MRR"][mask].mean(),
        )
        compare_value(
            f"diag/late_unseen/{row['history_bin']}/delta",
            row["selected_minus_comparator"],
            (late_selected_metrics["MRR"] - late_comparator_metrics["MRR"])[mask].mean(),
        )
    record("p2_late_unseen_history_mechanism_recomputed", True)

    p3_steps = pd.read_csv(TABLES / "p3_epoch_steps_diagnostics.csv")
    for _, row in p3_steps.iterrows():
        subset = p3[
            (p3["rho"] == row["rho"])
            & (p3["structure"] == row["structure"])
            & (p3["history"] == row["history"])
        ]
        compare_value(f"diag/p3_steps/{row.name}/n", row["replicates"], len(subset), 0)
        compare_value(
            f"diag/p3_steps/{row.name}/impressions",
            row["training_impressions"],
            subset["training_impressions"].iloc[0],
            0,
        )
        compare_value(
            f"diag/p3_steps/{row.name}/batches",
            row["batches_per_epoch"],
            int(np.ceil(subset["training_impressions"].iloc[0] / 256)),
            0,
        )
        compare_value(
            f"diag/p3_steps/{row.name}/epoch_mean",
            row["best_epoch_mean"],
            subset["best_epoch"].mean(),
        )
        compare_value(
            f"diag/p3_steps/{row.name}/steps_mean",
            row["best_steps_mean"],
            (
                np.ceil(subset["training_impressions"] / 256) * subset["best_epoch"]
            ).mean(),
        )
    record("p3_epoch_steps_diagnostics_recomputed", True)

    step_cfg = json.loads(
        (ROOT / "results" / "configs" / "step_control_config.json").read_text(
            encoding="utf-8"
        )
    )
    record(
        "step_control_completed_and_exploratory",
        step_cfg["status"] == "completed"
        and step_cfg["analysis_role"].startswith("post-hoc exploratory"),
    )
    record(
        "step_control_script_hash",
        sha256(ROOT / "src" / "run_step_control.py")
        == step_cfg["code_sha256"]["run_step_control.py"],
    )
    step_table = pd.read_csv(TABLES / "p3_step_control.csv")
    for _, row in step_table.iterrows():
        prediction = load_prediction(
            PREDICTIONS
            / f"p3_step_control_rho_{int(row['rho'] * 100)}_seed_{int(row['sample_seed'])}.npz"
        )
        metrics = evaluate_scores(prediction, prediction["scores"])
        prefix = f"step_control/{int(row['rho'] * 100)}/{int(row['sample_seed'])}"
        for metric in ("MRR", "nDCG@5", "nDCG@10", "AUC"):
            compare_value(f"{prefix}/{metric}", row[metric], float(metrics[metric].mean()))
        metadata = json.loads(str(prediction["metadata"]))
        compare_value(f"{prefix}/steps", row["steps"], metadata["steps"], 0)
        compare_value(
            f"{prefix}/training_impressions",
            row["training_impressions"],
            metadata["training_impressions"],
            0,
        )
    record("p3_step_control_recomputed", True)

    weight_diag = json.loads(
        (TABLES / "p2_model_weight_diagnostics.json").read_text(encoding="utf-8")
    )
    development = load_arrays(ROOT, "development")
    exposures = np.bincount(development["candidate_news"], minlength=65238).astype(float)
    clicks = np.bincount(
        development["candidate_news"], weights=development["labels"], minlength=65238
    )
    development_ctr = (clicks + 1.0) / (exposures + 2.0)
    final_mapping = np.load(ROOT / "results" / "logs" / "final_id_mappings.npz")["news_mapping"]
    seen_news_rows = np.flatnonzero(final_mapping > 0)
    for row in weight_diag:
        state = torch.load(ROOT / "results" / "logs" / f"final_model_seed_{row['seed']}.pt")
        bias = state["item_bias.weight"].squeeze(1).numpy()
        item = state["item_embedding.weight"].numpy()
        user = state["user_embedding.weight"].numpy()
        item_bias = bias[final_mapping[seen_news_rows]]
        compare_value(
            f"diag/weights/{row['seed']}/items", row["seen_news_items"], len(seen_news_rows), 0
        )
        compare_value(
            f"diag/weights/{row['seed']}/spearman",
            row["item_bias_spearman_with_ctr"],
            spearmanr(item_bias, development_ctr[seen_news_rows]).statistic,
        )
        compare_value(
            f"diag/weights/{row['seed']}/item_norm",
            row["item_residual_norm_mean"],
            np.linalg.norm(item[final_mapping[seen_news_rows]], axis=1).mean(),
        )
        compare_value(
            f"diag/weights/{row['seed']}/user_norm",
            row["user_residual_norm_mean"],
            np.linalg.norm(user[1:], axis=1).mean(),
        )
    record("p2_model_weight_diagnostics_recomputed", True)

    development = load_arrays(ROOT, "development")
    development_users = set(development["user_id"].tolist())
    final_table = pd.read_csv(TABLES / "final_E1_E2_results.csv")
    for split in ("E1", "E2"):
        target = load_arrays(ROOT, split)
        seen_final = np.asarray(
            [user in development_users for user in target["user_id"]], dtype=bool
        )
        final_masks = {
            "overall": np.ones(len(seen_final), dtype=bool),
            "seen_in_development": seen_final,
            "unseen_in_development": ~seen_final,
        }
        for model, filename in (
            ("selected", "selected"),
            ("popularity", "popularity"),
            ("content_cos_full", "content_cos_full"),
        ):
            metrics = prediction_metrics(f"final_{split}_{filename}.npz", target)
            subset = final_table[(final_table["split"] == split) & (final_table["model"] == model)]
            compare_groups(f"final/{split}/{model}", subset, metrics, final_masks)
    final_cfg = json.loads(
        (ROOT / "results" / "configs" / "final_frozen_config.json").read_text(encoding="utf-8")
    )
    record(
        "final_evaluated_once", final_cfg["E1_E2_evaluated"] and final_cfg["status"] == "completed"
    )
    for filename, expected in final_cfg["code_sha256"].items():
        record(f"final_code_hash/{filename}", sha256(ROOT / "src" / filename) == expected)
    record(
        "final_data_manifest_hash",
        sha256(ROOT / "data" / "data_manifest.json") == final_cfg["data_manifest_sha256"],
    )
    record(
        "final_protocol_hash",
        sha256(ROOT / "experiment_protocol.md") == final_cfg["protocol_sha256"],
    )
    record("final_predictions_recomputed", True)

    posthoc_cfg = json.loads(
        (ROOT / "results" / "configs" / "posthoc_content_dual_config.json").read_text(
            encoding="utf-8"
        )
    )
    record(
        "posthoc_completed_and_exploratory",
        posthoc_cfg["status"] == "completed"
        and posthoc_cfg["analysis_role"].startswith("post-hoc exploratory"),
    )
    record(
        "posthoc_script_hash",
        sha256(ROOT / "src" / "run_posthoc_content_dual.py")
        == posthoc_cfg["code_sha256"]["run_posthoc_content_dual.py"],
    )
    posthoc_results = pd.read_csv(TABLES / "posthoc_final_E1_E2_content_dual_results.csv")
    posthoc_pairs = pd.read_csv(TABLES / "posthoc_final_E1_E2_paired_comparisons.csv")
    for split in ("E1", "E2"):
        target = load_arrays(ROOT, split)
        seen_final = np.asarray(
            [user in development_users for user in target["user_id"]], dtype=bool
        )
        posthoc_masks = {
            "overall": np.ones(len(seen_final), dtype=bool),
            "seen_in_development": seen_final,
            "unseen_in_development": ~seen_final,
        }
        dual_metrics = prediction_metrics(f"final_{split}_content_dual_full.npz", target)
        compare_groups(
            f"posthoc/{split}/content_dual_full",
            posthoc_results[posthoc_results["split"] == split],
            dual_metrics,
            posthoc_masks,
        )
        selected_metrics = prediction_metrics(f"final_{split}_selected.npz", target)
        cosine_metrics = prediction_metrics(f"final_{split}_content_cos_full.npz", target)
        tests = {
            "selected_minus_content_dual_full": paired_bootstrap(dual_metrics, selected_metrics),
            "content_dual_full_minus_content_cos_full": paired_bootstrap(cosine_metrics, dual_metrics),
        }
        for comparison, test in tests.items():
            for metric, values in test.items():
                row = posthoc_pairs[
                    (posthoc_pairs["split"] == split)
                    & (posthoc_pairs["comparison"] == comparison)
                    & (posthoc_pairs["metric"] == metric)
                ].iloc[0]
                compare_value(
                    f"posthoc/{split}/{comparison}/{metric}/difference",
                    row["difference"],
                    values["difference"],
                )
                ci = json.loads(row["ci95"]) if isinstance(row["ci95"], str) else row["ci95"]
                compare_value(f"posthoc/{split}/{comparison}/{metric}/low", ci[0], values["ci95"][0])
                compare_value(
                    f"posthoc/{split}/{comparison}/{metric}/high", ci[1], values["ci95"][1]
                )
    record("posthoc_content_dual_recomputed", True)

    p4_root = ROOT / "reproduction" / "lightfm" / "output"
    p4_summary = json.loads((p4_root / "p4_reproduction_summary.json").read_text(encoding="utf-8"))
    for row in p4_summary["results"]:
        split_values = []
        for split in range(3):
            result = json.loads(
                (p4_root / f"p4_{row['model']}_split_{split}.json").read_text(encoding="utf-8")
            )
            split_values.append(result["best_test_auc"])
            compare_value(
                f"p4/{row['model']}/{split}/best",
                result["best_test_auc"],
                max(x["test_auc"] for x in result["history"]),
            )
        compare_value(f"p4/{row['model']}/mean", row["reproduced_mean_auc"], np.mean(split_values))
        compare_value(
            f"p4/{row['model']}/sd", row["reproduced_sd_auc"], np.std(split_values, ddof=1)
        )
    record("p4_split_summaries_recomputed", True)

    report_validation = json.loads(
        (ROOT / "report" / "pdf_validation.json").read_text(encoding="utf-8")
    )
    record(
        "report_body_page_limit",
        report_validation["body_page_limit_20"],
        str(report_validation["body_pages"]),
    )
    record("report_no_empty_pages", not report_validation["empty_pages"])

    failed = [check["name"] for check in checks if not check["passed"]]
    summary = {
        "all_passed": not failed,
        "checks": checks,
        "failed": failed,
        "max_metric_recomputation_error": max_metric_error,
        "validated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ROOT / "results" / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "all_passed": not failed,
                "checks": len(checks),
                "failed": failed,
                "max_metric_error": max_metric_error,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
