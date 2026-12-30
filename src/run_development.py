#!/usr/bin/env python3
"""Problem 1 and Problem 2 experiments on the early train/validation split."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from ranking import (
    METRICS,
    bootstrap_interval,
    build_id_mappings,
    content_cosine_scores,
    evaluate_scores,
    load_arrays,
    load_prediction,
    paired_bootstrap,
    popularity_scores,
    predict_flat,
    save_prediction,
    subset_impressions,
    summarise_metrics,
    train_model,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
COLORS = {"content": "#2878B5", "both": "#C82423", "item": "#F28E2B", "user": "#59A14F"}


def json_dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def split_development(root: Path):
    development = load_arrays(root, "development")
    train = subset_impressions(development, np.flatnonzero(development["time_split"] == 0))
    validation = subset_impressions(development, np.flatnonzero(development["time_split"] == 1))
    late = subset_impressions(development, np.flatnonzero(development["time_split"] == 2))
    return development, train, validation, late


def prediction_metrics(prediction: dict) -> dict[str, np.ndarray]:
    return evaluate_scores(prediction, prediction["scores"])


def metric_row(name: str, metrics: dict[str, np.ndarray], mask=None, **extra) -> dict:
    row = {"model": name, **extra}
    if mask is not None:
        row["n"] = int(mask.sum())
    else:
        row["n"] = len(next(iter(metrics.values())))
    row.update(summarise_metrics(metrics, mask))
    return row


def save_simple_baseline(
    root: Path, name: str, validation: dict, scores: np.ndarray, description: str
):
    path = root / "results" / "predictions" / f"{name}.npz"
    save_prediction(path, validation, scores, {"description": description})
    return load_prediction(path)


def train_ensemble(
    root: Path,
    train: dict,
    validation: dict,
    name: str,
    history: str,
    use_user: bool,
    use_item: bool,
    regularisation: float,
    seeds=(11, 22, 33),
    fixed_epochs: int | None = None,
    max_epochs: int = 40,
    evaluation_arrays: dict | None = None,
) -> dict:
    """Fit seeds, save the ensemble, and return validation metrics.

    If evaluation_arrays is supplied, early stopping still uses validation but the
    saved scores are computed only on evaluation_arrays. This is used for the
    one-time late holdout, never for model selection.
    """
    embeddings = np.load(root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
    user_mapping, news_mapping = build_id_mappings(train, embeddings.shape[0])
    target = validation if evaluation_arrays is None else evaluation_arrays
    score_list = []
    run_rows = []
    logs = {}
    for seed in seeds:
        result = train_model(
            embeddings,
            train,
            validation,
            history=history,
            use_user=use_user,
            use_item=use_item,
            seed=seed,
            id_regularisation=regularisation,
            fixed_epochs=fixed_epochs,
            max_epochs=max_epochs,
        )
        scores = predict_flat(result.model, target, history, user_mapping, news_mapping)
        score_list.append(scores)
        target_metrics = evaluate_scores(target, scores)
        row = metric_row(
            name, target_metrics, seed=seed, best_epoch=result.best_epoch, seconds=result.seconds
        )
        if "seen_user_early" in target:
            seen = target["seen_user_early"]
            for group, mask in (("seen", seen), ("unseen", ~seen)):
                for metric_name in METRICS:
                    row[f"{group}_{metric_name}"] = float(target_metrics[metric_name][mask].mean())
        run_rows.append(row)
        logs[str(seed)] = result.history
        print(
            f"{name} seed={seed} epoch={result.best_epoch} "
            f"MRR={row['MRR']:.5f} seconds={result.seconds:.1f}",
            flush=True,
        )
        del result
    ensemble = np.mean(np.vstack(score_list), axis=0, dtype=np.float32)
    metadata = {
        "name": name,
        "history": history,
        "use_user": use_user,
        "use_item": use_item,
        "id_regularisation": regularisation,
        "seeds": list(seeds),
        "fixed_epochs": fixed_epochs,
        "max_epochs": max_epochs,
        "best_epochs": [row["best_epoch"] for row in run_rows],
        "training_seconds": [row["seconds"] for row in run_rows],
        "target": "validation" if evaluation_arrays is None else "late",
    }
    path = root / "results" / "predictions" / f"{name}.npz"
    save_prediction(path, target, ensemble, metadata)
    json_dump(
        root / "results" / "logs" / f"{name}_training.json",
        {"runs": run_rows, "epoch_logs": logs, "config": metadata},
    )
    pd.DataFrame(run_rows).to_csv(
        root / "results" / "tables" / f"{name}_seed_metrics.csv", index=False
    )
    return load_prediction(path)


def content_analysis(root: Path, train: dict, validation: dict, embeddings: np.ndarray) -> None:
    tables = root / "results" / "tables"
    figures = root / "results" / "figures"
    metadata = pd.read_csv(root / "data" / "processed" / "news_metadata.tsv", sep="\t")
    categories = metadata.sort_values("row")["category"].to_numpy()
    subcategories = metadata.sort_values("row")["subcategory"].to_numpy()

    # Category clicks use only the earliest training impressions.
    train_categories = categories[train["candidate_news"]]
    frame = pd.DataFrame({"category": train_categories, "click": train["labels"]})
    grouped = frame.groupby("category")["click"].agg(["count", "sum"]).reset_index()
    grouped.columns = ["category", "exposures", "clicks"]
    global_ctr = float(train["labels"].mean())
    grouped["smoothed_ctr"] = (grouped["clicks"] + 1) / (grouped["exposures"] + 2)
    grouped["wilson_low"], grouped["wilson_high"] = wilson_interval(
        grouped["clicks"], grouped["exposures"]
    )
    grouped = grouped.sort_values("exposures", ascending=False)
    grouped.to_csv(tables / "p1_category_ctr.csv", index=False)

    top = grouped.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.barh(top["category"], top["smoothed_ctr"] * 100, color="#2878B5", alpha=0.85)
    ax.axvline(
        global_ctr * 100,
        color="#C82423",
        linestyle="--",
        label=f"Overall CTR = {global_ctr*100:.2f}%",
    )
    ax.set_xlabel("Smoothed CTR (%)")
    ax.set_ylabel("Category")
    ax.set_title("Training exposures and clicks differ substantially by category")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p1_category_ctr.png", dpi=220)
    plt.close(fig)

    # Within-impression clicked/non-clicked semantic contrast on validation.
    offsets = validation["candidate_offsets"]
    paired_rows = []
    candidate_rows = []
    for i in range(len(offsets) - 1):
        profile = validation["history_full"][i]
        if not np.any(profile):
            continue
        start, end = offsets[i], offsets[i + 1]
        news = validation["candidate_news"][start:end]
        labels = validation["labels"][start:end]
        profile = profile / np.linalg.norm(profile)
        similarity = np.asarray(embeddings[news]) @ profile
        positive = similarity[labels == 1]
        negative = similarity[labels == 0]
        paired_rows.append(
            {
                "impression_id": validation["impression_id"][i],
                "positive_mean": positive.mean(),
                "negative_mean": negative.mean(),
                "difference": positive.mean() - negative.mean(),
                "history_length": validation["history_offsets"][i + 1]
                - validation["history_offsets"][i],
                "seen_user": validation["seen_user_early"][i],
            }
        )
        candidate_rows.append(pd.DataFrame({"similarity": similarity, "label": labels}))
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(tables / "p1_semantic_paired_by_impression.csv", index=False)
    candidates = pd.concat(candidate_rows, ignore_index=True)
    candidates.groupby("label")["similarity"].agg(["count", "mean", "std", "median"]).to_csv(
        tables / "p1_semantic_candidate_summary.csv"
    )
    semantic_summary = {
        "nonempty_history_impressions": len(paired),
        "positive_candidate_mean": float(
            candidates.loc[candidates["label"] == 1, "similarity"].mean()
        ),
        "negative_candidate_mean": float(
            candidates.loc[candidates["label"] == 0, "similarity"].mean()
        ),
        "within_impression_difference": float(paired["difference"].mean()),
        "within_impression_difference_ci95": bootstrap_interval(paired["difference"].to_numpy()),
        "fraction_impressions_positive_above_negative": float((paired["difference"] > 0).mean()),
    }
    json_dump(tables / "p1_semantic_relation_summary.json", semantic_summary)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].hist(paired["positive_mean"], bins=45, alpha=0.6, density=True, label="Clicked mean")
    axes[0].hist(
        paired["negative_mean"], bins=45, alpha=0.6, density=True, label="Non-clicked mean"
    )
    axes[0].set_xlabel("Cosine similarity to full-history profile")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].set_title("Semantic similarity is informative but overlapping")
    axes[1].hist(paired["difference"], bins=50, color="#2878B5", alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].axvline(
        paired["difference"].mean(), color="#C82423", linestyle="--", label="Mean paired difference"
    )
    axes[1].set_xlabel("Clicked mean − non-clicked mean")
    axes[1].set_title("Within-impression contrast")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "p1_semantic_relation.png", dpi=220)
    plt.close(fig)

    # Exact nearest neighbours for a deterministic sample, batched over all news.
    rng = np.random.default_rng(2026)
    query = np.sort(rng.choice(len(categories), size=2000, replace=False))
    same_category = []
    same_subcategory = []
    for start in range(0, len(query), 100):
        indices = query[start : start + 100]
        similarity = np.asarray(embeddings[indices]) @ np.asarray(embeddings).T
        similarity[np.arange(len(indices)), indices] = -np.inf
        neighbours = np.argpartition(similarity, -10, axis=1)[:, -10:]
        same_category.extend((categories[neighbours] == categories[indices, None]).ravel())
        same_subcategory.extend((subcategories[neighbours] == subcategories[indices, None]).ravel())
    category_probability = pd.Series(categories).value_counts(normalize=True)
    subcategory_probability = pd.Series(subcategories).value_counts(normalize=True)
    neighbour_summary = {
        "query_news": len(query),
        "neighbours_per_query": 10,
        "same_category_rate": float(np.mean(same_category)),
        "same_category_random_expectation": float((category_probability**2).sum()),
        "same_subcategory_rate": float(np.mean(same_subcategory)),
        "same_subcategory_random_expectation": float((subcategory_probability**2).sum()),
    }
    json_dump(tables / "p1_embedding_neighbours.json", neighbour_summary)

    # PCA is unsupervised and restricted to candidate news in the early training set.
    early_news = np.unique(train["candidate_news"])
    early_embeddings = np.asarray(embeddings[early_news])
    pca = PCA(n_components=384, svd_solver="full")
    transformed = pca.fit_transform(early_embeddings)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components = {str(q): int(np.searchsorted(cumulative, q) + 1) for q in (0.5, 0.8, 0.9, 0.95)}
    json_dump(
        tables / "p1_embedding_pca.json",
        {
            "early_train_unique_news": len(early_news),
            "components_for_variance": components,
            "first_20_ratios": pca.explained_variance_ratio_[:20].tolist(),
        },
    )
    sample_rng = np.random.default_rng(42)
    sample = sample_rng.choice(len(early_news), size=min(3500, len(early_news)), replace=False)
    top_categories = set(grouped.head(8)["category"])
    point_categories = np.asarray(
        [cat if cat in top_categories else "Other" for cat in categories[early_news[sample]]]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for category in sorted(set(point_categories)):
        mask = point_categories == category
        axes[0].scatter(
            transformed[sample[mask], 0],
            transformed[sample[mask], 1],
            s=4,
            alpha=0.35,
            label=category,
        )
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title("MiniLM news embeddings (early-train candidates)")
    axes[0].legend(markerscale=3, fontsize=7, loc="best")
    axes[1].plot(np.arange(1, 385), cumulative, color="#2878B5")
    axes[1].axhline(0.9, color="#C82423", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Number of principal components")
    axes[1].set_ylabel("Cumulative explained variance")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p1_embedding_structure.png", dpi=220)
    plt.close(fig)


def wilson_interval(clicks: pd.Series, exposures: pd.Series, z: float = 1.959963984540054):
    p = clicks / exposures
    denominator = 1 + z**2 / exposures
    centre = (p + z**2 / (2 * exposures)) / denominator
    half = z * np.sqrt(p * (1 - p) / exposures + z**2 / (4 * exposures**2)) / denominator
    return centre - half, centre + half


def run_problem1(root: Path, train: dict, validation: dict, embeddings: np.ndarray) -> None:
    if not (root / "results" / "tables" / "p1_embedding_pca.json").exists():
        content_analysis(root, train, validation, embeddings)
    popularity = popularity_scores(train, validation, embeddings.shape[0])
    baseline_predictions = {
        "p1_popularity": save_simple_baseline(
            root, "p1_popularity", validation, popularity, "Beta(1,1)-smoothed early-train CTR"
        ),
    }
    for history in ("full", "last5"):
        cosine = content_cosine_scores(validation, embeddings, history, popularity)
        baseline_predictions[f"p1_content_cos_{history}"] = save_simple_baseline(
            root,
            f"p1_content_cos_{history}",
            validation,
            cosine,
            f"MiniLM {history}-history cosine; empty history uses popularity",
        )
    content_dual_path = root / "results" / "predictions" / "p1_content_dual_full.npz"
    if content_dual_path.exists():
        baseline_predictions["p1_content_dual_full"] = load_prediction(content_dual_path)
    else:
        baseline_predictions["p1_content_dual_full"] = train_ensemble(
            root, train, validation, "p1_content_dual_full", "full", False, False, 0.0
        )
    rows = []
    seen = validation["seen_user_early"]
    for name, prediction in baseline_predictions.items():
        metrics = prediction_metrics(prediction)
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            row = metric_row(name, metrics, mask, group=group)
            row["MRR_ci95_low"], row["MRR_ci95_high"] = bootstrap_interval(metrics["MRR"][mask])
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(root / "results" / "tables" / "p1_initial_results.csv", index=False)
    comparison_rows = []
    for label, first, second in (
        ("content_dual_minus_content_cos", "p1_content_dual_full", "p1_content_cos_full"),
        ("content_dual_minus_popularity", "p1_content_dual_full", "p1_popularity"),
        ("content_cos_minus_popularity", "p1_content_cos_full", "p1_popularity"),
    ):
        first_metrics = prediction_metrics(baseline_predictions[first])
        second_metrics = prediction_metrics(baseline_predictions[second])
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            first_subset = {metric: values[mask] for metric, values in first_metrics.items()}
            second_subset = {metric: values[mask] for metric, values in second_metrics.items()}
            test = paired_bootstrap(second_subset, first_subset)
            for metric, values in test.items():
                comparison_rows.append(
                    {"comparison": label, "group": group, "metric": metric, **values}
                )
    pd.DataFrame(comparison_rows).to_csv(
        root / "results" / "tables" / "p1_paired_comparisons.csv", index=False
    )
    print(table.to_string(index=False), flush=True)

    overall = table[table["group"] == "overall"].set_index("model")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(3)
    width = 0.23
    for j, (name, label) in enumerate(
        (
            ("p1_popularity", "Popularity"),
            ("p1_content_cos_full", "Content-Cos"),
            ("p1_content_dual_full", "Content-Dual"),
        )
    ):
        values = [overall.loc[name, metric] for metric in ("MRR", "nDCG@10", "AUC")]
        ax.bar(x + (j - 1) * width, values, width, label=label)
    ax.set_xticks(x, ["MRR", "nDCG@10", "AUC"])
    ax.set_ylabel("Validation score")
    ax.set_title("Initial ranking results (higher is better)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "results" / "figures" / "p1_initial_models.png", dpi=220)
    plt.close(fig)


def run_problem2(root: Path, train: dict, validation: dict) -> None:
    def fit_or_load(name, history, use_user, use_item, regularisation):
        path = root / "results" / "predictions" / f"{name}.npz"
        if path.exists():
            prediction = load_prediction(path)
            metadata = json.loads(str(prediction["metadata"]))
            expected = (history, bool(use_user), bool(use_item), float(regularisation))
            observed = (
                metadata["history"],
                metadata["use_user"],
                metadata["use_item"],
                metadata["id_regularisation"],
            )
            if observed != expected:
                raise ValueError(
                    f"Cached prediction configuration mismatch: {name}: {observed} != {expected}"
                )
            return prediction
        return train_ensemble(
            root, train, validation, name, history, use_user, use_item, regularisation
        )

    # Content-full was fitted in Problem 1 with the identical configuration.
    predictions = {
        "content_full": load_prediction(
            root / "results" / "predictions" / "p1_content_dual_full.npz"
        )
    }
    predictions["content_last5"] = fit_or_load("p2_content_last5", "last5", False, False, 0.0)
    for history in ("full", "last5"):
        for regularisation in (1e-4, 1e-3, 1e-2):
            name = f"p2_both_{history}_lambda_{regularisation:.0e}"
            predictions[f"both_{history}_{regularisation:.0e}"] = fit_or_load(
                name, history, True, True, regularisation
            )

    seen = validation["seen_user_early"]
    candidate_keys = [key for key in predictions if key.startswith("both_")]
    selection_rows = []
    for key, prediction in predictions.items():
        metrics = prediction_metrics(prediction)
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            selection_rows.append(metric_row(key, metrics, mask, group=group))
    selection = pd.DataFrame(selection_rows)
    selection.to_csv(
        root / "results" / "tables" / "p2_history_regularisation_results.csv", index=False
    )

    overall_mrr = {
        key: float(prediction_metrics(predictions[key])["MRR"].mean()) for key in candidate_keys
    }
    best_key = max(candidate_keys, key=lambda key: overall_mrr[key])
    tied = []
    best_metrics = prediction_metrics(predictions[best_key])
    for key in candidate_keys:
        if key == best_key:
            continue
        comparison = paired_bootstrap(best_metrics, prediction_metrics(predictions[key]))
        # Difference best minus competitor contains zero => statistically tied.
        if comparison["MRR"]["ci95"][0] <= 0 <= comparison["MRR"]["ci95"][1]:
            tied.append(key)
    if tied:
        tied.append(best_key)

        def tie_priority(key):
            regularisation = float(key.rsplit("_", 1)[1])
            history_penalty = 0 if "last5" in key else 1
            return (-regularisation, history_penalty, -overall_mrr[key])

        best_key = sorted(tied, key=tie_priority)[0]
    best_history = "last5" if "last5" in best_key else "full"
    best_regularisation = float(best_key.rsplit("_", 1)[1])

    # Ablation at the selected ID penalty explains where the gain originates.
    for structure, use_user, use_item in (("item", False, True), ("user", True, False)):
        key = f"{structure}_full"
        predictions[key] = fit_or_load(
            f"p2_{structure}_full_lambda_{best_regularisation:.0e}",
            "full",
            use_user,
            use_item,
            best_regularisation,
        )

    all_rows = []
    for key, prediction in predictions.items():
        metrics = prediction_metrics(prediction)
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            row = metric_row(key, metrics, mask, group=group)
            low, high = bootstrap_interval(metrics["MRR"][mask])
            row["MRR_ci95_low"], row["MRR_ci95_high"] = low, high
            all_rows.append(row)
    all_results = pd.DataFrame(all_rows)
    all_results.to_csv(root / "results" / "tables" / "p2_all_model_results.csv", index=False)

    # Select the best content history independently, then compare the best
    # content and best hybrid candidates. This avoids forcing the content
    # fallback to inherit the hybrid's preferred history length.
    content_mrr = {
        key: float(prediction_metrics(predictions[key])["MRR"].mean())
        for key in ("content_full", "content_last5")
    }
    best_content_key = max(content_mrr, key=content_mrr.get)
    content_history_test = paired_bootstrap(
        prediction_metrics(predictions["content_full"]),
        prediction_metrics(predictions["content_last5"]),
    )
    if content_history_test["MRR"]["ci95"][0] <= 0 <= content_history_test["MRR"]["ci95"][1]:
        best_content_key = "content_last5"
    best_content_history = "last5" if best_content_key == "content_last5" else "full"

    selected_both_metrics = prediction_metrics(predictions[best_key])
    best_content_metrics = prediction_metrics(predictions[best_content_key])
    selection_test = paired_bootstrap(best_content_metrics, selected_both_metrics)
    selection_difference = selection_test["MRR"]["difference"]
    selection_ci = selection_test["MRR"]["ci95"]
    if selection_difference > 0 and selection_ci[0] > 0:
        final_structure = "both"
        final_history = best_history
        final_regularisation = best_regularisation
    else:
        # Prefer content when the paired interval crosses zero (pre-registered
        # simplicity rule) or when the hybrid is significantly worse.
        final_structure = "content"
        final_history = best_content_history
        final_regularisation = 0.0
    selected_prediction = predictions[
        f"{final_structure}_{final_history}" if final_structure == "content" else best_key
    ]
    selected_metadata = json.loads(str(selected_prediction["metadata"]))
    frozen = {
        "status": "frozen_after_validation_only",
        "structure": final_structure,
        "history": final_history,
        "id_regularisation": final_regularisation,
        "best_both_key": best_key,
        "best_content_key": best_content_key,
        "content_history_test_last5_minus_full": content_history_test,
        "seeds": [11, 22, 33],
        "dimension": 64,
        "final_epoch_median": int(np.median(selected_metadata["best_epochs"])),
        "selection_test_both_minus_content": selection_test,
        "late_evaluated": False,
        "E1_E2_evaluated": False,
    }
    json_dump(root / "results" / "configs" / "p2_frozen_config.json", frozen)

    comparisons = [
        ("both_vs_content_full", "content_full", f"both_full_{best_regularisation:.0e}"),
        ("both_vs_content_last5", "content_last5", f"both_last5_{best_regularisation:.0e}"),
        ("last5_minus_full_content", "content_full", "content_last5"),
        (
            "last5_minus_full_both",
            f"both_full_{best_regularisation:.0e}",
            f"both_last5_{best_regularisation:.0e}",
        ),
        ("item_minus_content_full", "content_full", "item_full"),
        ("user_minus_content_full", "content_full", "user_full"),
        ("both_minus_content_full", "content_full", f"both_full_{best_regularisation:.0e}"),
    ]
    comparison_rows = []
    for label, first, second in comparisons:
        first_metrics = prediction_metrics(predictions[first])
        second_metrics = prediction_metrics(predictions[second])
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            first_subset = {metric: values[mask] for metric, values in first_metrics.items()}
            second_subset = {metric: values[mask] for metric, values in second_metrics.items()}
            test = paired_bootstrap(first_subset, second_subset)
            for metric, values in test.items():
                comparison_rows.append(
                    {"comparison": label, "group": group, "metric": metric, **values}
                )
    pd.DataFrame(comparison_rows).to_csv(
        root / "results" / "tables" / "p2_paired_comparisons.csv", index=False
    )
    history_stratified_analysis(root, validation, predictions, best_regularisation)
    plot_problem2(root, predictions, best_regularisation)
    print(json.dumps(frozen, ensure_ascii=False, indent=2), flush=True)


def history_stratified_analysis(
    root: Path, validation: dict, predictions: dict, regularisation: float
) -> None:
    lengths = np.diff(validation["history_offsets"])
    bins = np.select(
        [lengths == 0, lengths <= 5, lengths <= 20, lengths <= 50],
        [0, 1, 2, 3],
        default=4,
    )
    labels = ["0", "1–5", "6–20", "21–50", ">50"]
    seen = validation["seen_user_early"]
    rows = []
    for model in ("content", "both"):
        first_key = f"{model}_full" if model == "content" else f"both_full_{regularisation:.0e}"
        second_key = f"{model}_last5" if model == "content" else f"both_last5_{regularisation:.0e}"
        first = prediction_metrics(predictions[first_key])
        second = prediction_metrics(predictions[second_key])
        for group, group_mask in (("seen", seen), ("unseen", ~seen)):
            for code, bin_label in enumerate(labels):
                mask = group_mask & (bins == code)
                if not mask.any():
                    continue
                for metric in ("MRR", "nDCG@10"):
                    difference = second[metric][mask] - first[metric][mask]
                    low, high = bootstrap_interval(difference)
                    rows.append(
                        {
                            "model": model,
                            "group": group,
                            "history_bin": bin_label,
                            "n": int(mask.sum()),
                            "metric": metric,
                            "last5_minus_full": float(difference.mean()),
                            "ci95_low": low,
                            "ci95_high": high,
                        }
                    )
    pd.DataFrame(rows).to_csv(
        root / "results" / "tables" / "p2_history_stratified.csv", index=False
    )


def plot_problem2(root: Path, predictions: dict, regularisation: float) -> None:
    figures = root / "results" / "figures"
    groups = ("overall", "seen", "unseen")
    model_keys = [
        "content_full",
        "content_last5",
        f"both_full_{regularisation:.0e}",
        f"both_last5_{regularisation:.0e}",
    ]
    labels = ["Content full", "Content last5", "Hybrid full", "Hybrid last5"]
    # Recover seen mask from a prediction's impression order through development.
    development = load_arrays(root, "development")
    seen = development["seen_user_early"][development["time_split"] == 1]
    masks = (np.ones(len(seen), dtype=bool), seen, ~seen)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(model_keys))
    width = 0.25
    for j, (group, mask) in enumerate(zip(groups, masks)):
        values = [
            float(prediction_metrics(predictions[key])["MRR"][mask].mean()) for key in model_keys
        ]
        ax.bar(x + (j - 1) * width, values, width, label=group)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Validation MRR")
    ax.set_title("History length effect by reader status")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p2_history_by_user.png", dpi=220)
    plt.close(fig)

    ablation_keys = ["content_full", "item_full", "user_full", f"both_full_{regularisation:.0e}"]
    ablation_labels = ["Content", "+Item", "+User", "+Both"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(4)
    for j, (group, mask) in enumerate(zip(groups[1:], masks[1:])):
        values = [
            float(prediction_metrics(predictions[key])["MRR"][mask].mean()) for key in ablation_keys
        ]
        ax.bar(x + (j - 0.5) * 0.36, values, 0.36, label=group)
    ax.set_xticks(x, ablation_labels)
    ax.set_ylabel("Validation MRR")
    ax.set_title("Behavioural residual ablation")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p2_ablation.png", dpi=220)
    plt.close(fig)

    table = pd.read_csv(root / "results" / "tables" / "p2_history_stratified.csv")
    table = table[(table["model"] == "both") & (table["metric"] == "MRR")]
    order = ["0", "1–5", "6–20", "21–50", ">50"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for group, color in (("seen", "#2878B5"), ("unseen", "#C82423")):
        subset = table[table["group"] == group].set_index("history_bin").reindex(order)
        ax.errorbar(
            order,
            subset["last5_minus_full"],
            yerr=[
                subset["last5_minus_full"] - subset["ci95_low"],
                subset["ci95_high"] - subset["last5_minus_full"],
            ],
            marker="o",
            capsize=4,
            label=group,
            color=color,
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("ΔMRR (last5 − full), Hybrid")
    ax.set_xlabel("Available history length")
    ax.set_title("History-length strata separate reader status from history volume")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p2_history_strata.png", dpi=220)
    plt.close(fig)


def run_late_once(root: Path, train: dict, validation: dict, late: dict) -> None:
    config_path = root / "results" / "configs" / "p2_frozen_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("late_evaluated"):
        raise RuntimeError("Late holdout has already been evaluated; refusing to repeat it")
    structure = config["structure"]
    selected_prediction = train_ensemble(
        root,
        train,
        validation,
        "late_selected_once",
        config["history"],
        structure in {"user", "both"},
        structure in {"item", "both"},
        config["id_regularisation"],
        evaluation_arrays=late,
    )
    if structure == "content":
        comparator_structure = "both"
        comparator_regularisation = float(config["best_both_key"].rsplit("_", 1)[1])
    else:
        comparator_structure = "content"
        comparator_regularisation = 0.0
    comparator_prediction = train_ensemble(
        root,
        train,
        validation,
        "late_comparator_once",
        config["history"],
        comparator_structure in {"user", "both"},
        comparator_structure in {"item", "both"},
        comparator_regularisation,
        evaluation_arrays=late,
    )
    seen = late["seen_user_early"]
    rows = []
    comparison_rows = []
    for model_name, prediction in (
        ("selected", selected_prediction),
        (f"comparator_{comparator_structure}", comparator_prediction),
    ):
        metrics = prediction_metrics(prediction)
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen", seen),
            ("unseen", ~seen),
        ):
            row = metric_row(model_name, metrics, mask, group=group)
            row["MRR_ci95_low"], row["MRR_ci95_high"] = bootstrap_interval(metrics["MRR"][mask])
            rows.append(row)
    selected_metrics = prediction_metrics(selected_prediction)
    comparator_metrics = prediction_metrics(comparator_prediction)
    for group, mask in (
        ("overall", np.ones(len(seen), dtype=bool)),
        ("seen", seen),
        ("unseen", ~seen),
    ):
        first = {metric: values[mask] for metric, values in comparator_metrics.items()}
        second = {metric: values[mask] for metric, values in selected_metrics.items()}
        test = paired_bootstrap(first, second)
        for metric, values in test.items():
            comparison_rows.append(
                {
                    "comparison": f"selected_minus_{comparator_structure}",
                    "group": group,
                    "metric": metric,
                    **values,
                }
            )
    pd.DataFrame(rows).to_csv(root / "results" / "tables" / "p2_late_holdout_once.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(
        root / "results" / "tables" / "p2_late_paired_comparisons.csv", index=False
    )
    config["late_evaluated"] = True
    config["late_prediction_file"] = "late_selected_once.npz"
    config["late_comparator"] = {
        "structure": comparator_structure,
        "history": config["history"],
        "id_regularisation": comparator_regularisation,
    }
    json_dump(config_path, config)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("p1", "p2", "late"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, train, validation, late = split_development(args.root)
    embeddings = np.load(args.root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
    if args.stage == "p1":
        run_problem1(args.root, train, validation, embeddings)
    elif args.stage == "p2":
        run_problem2(args.root, train, validation)
    else:
        run_late_once(args.root, train, validation, late)


if __name__ == "__main__":
    main()
