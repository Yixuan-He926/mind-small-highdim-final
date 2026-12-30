#!/usr/bin/env python3
"""Problem 3: refit on 15%, 35% and 100% whole-impression samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t

from ranking import load_arrays, load_prediction, subset_impressions
from run_development import prediction_metrics, split_development, train_ensemble

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def json_dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_single(
    root, train, validation, rho, sample_seed, structure, history, regularisation, adjusted=False
):
    rng = np.random.default_rng(sample_seed)
    size = int(round(rho * len(train["impression_id"])))
    indices = np.sort(rng.choice(len(train["impression_id"]), size=size, replace=False))
    sampled = subset_impressions(train, indices)
    name = f"p3_rho_{int(rho*100)}_sample_{sample_seed}_{structure}_{history}"
    if adjusted:
        name += "_adjusted"
    prediction_path = root / "results" / "predictions" / f"{name}.npz"
    if prediction_path.exists():
        prediction = load_prediction(prediction_path)
        cached = json.loads(str(prediction["metadata"]))
        expected = (
            history,
            structure == "both",
            structure == "both",
            float(regularisation),
            [sample_seed],
        )
        observed = (
            cached["history"],
            cached["use_user"],
            cached["use_item"],
            cached["id_regularisation"],
            cached["seeds"],
        )
        if observed != expected:
            raise ValueError(f"Cached Problem 3 configuration mismatch: {name}")
    else:
        prediction = train_ensemble(
            root,
            sampled,
            validation,
            name,
            history,
            structure == "both",
            structure == "both",
            regularisation,
            seeds=(sample_seed,),
        )
    metrics = prediction_metrics(prediction)
    metadata = json.loads(str(prediction["metadata"]))
    row = {
        "rho": rho,
        "sample_seed": sample_seed,
        "structure": structure,
        "history": history,
        "regularisation": regularisation,
        "adjusted": adjusted,
        "training_impressions": size,
        "best_epoch": metadata["best_epochs"][0],
        "seconds": metadata["training_seconds"][0],
    }
    row.update({metric: float(values.mean()) for metric, values in metrics.items()})
    return row


def full_data_runs(root, regularisation):
    configurations = [
        ("content", "full", 0.0, "p1_content_dual_full_seed_metrics.csv"),
        ("content", "last5", 0.0, "p2_content_last5_seed_metrics.csv"),
        (
            "both",
            "full",
            regularisation,
            f"p2_both_full_lambda_{regularisation:.0e}_seed_metrics.csv",
        ),
        (
            "both",
            "last5",
            regularisation,
            f"p2_both_last5_lambda_{regularisation:.0e}_seed_metrics.csv",
        ),
    ]
    rows = []
    for structure, history, reg, filename in configurations:
        frame = pd.read_csv(root / "results" / "tables" / filename)
        for _, source in frame.iterrows():
            rows.append(
                {
                    "rho": 1.0,
                    "sample_seed": int(source["seed"]),
                    "structure": structure,
                    "history": history,
                    "regularisation": reg,
                    "adjusted": False,
                    "training_impressions": 19018,
                    "best_epoch": int(source["best_epoch"]),
                    "seconds": float(source["seconds"]),
                    "MRR": float(source["MRR"]),
                    "nDCG@5": float(source["nDCG@5"]),
                    "nDCG@10": float(source["nDCG@10"]),
                    "AUC": float(source["AUC"]),
                }
            )
    return rows


def aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["rho", "structure", "history", "regularisation", "adjusted"]
    for values, group in runs.groupby(keys, dropna=False):
        n = len(group)
        row = dict(zip(keys, values))
        row["replicates"] = n
        row["uncertainty"] = (
            "impression sampling + optimisation" if row["rho"] < 1 else "optimisation only"
        )
        for metric in ("MRR", "nDCG@5", "nDCG@10", "AUC", "best_epoch", "seconds"):
            mean = float(group[metric].mean())
            row[metric + "_mean"] = mean
            row[metric + "_sd"] = float(group[metric].std(ddof=1)) if n > 1 else 0.0
            if n > 1:
                half = float(student_t.ppf(0.975, n - 1) * group[metric].std(ddof=1) / np.sqrt(n))
            else:
                half = 0.0
            row[metric + "_ci95_low"] = mean - half
            row[metric + "_ci95_high"] = mean + half
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["rho", "structure", "history", "adjusted"])


def paired_comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    """Paired contrasts using identical impression samples and optimisation seeds."""
    rows = []
    for rho in (0.15, 0.35, 1.0):
        for history in ("full", "last5"):
            for adjusted in (False, True):
                common = (runs["rho"] == rho) & (runs["history"] == history)
                if adjusted:
                    left = runs[common & (runs["structure"] == "both") & runs["adjusted"]]
                    right = runs[common & (runs["structure"] == "both") & ~runs["adjusted"]]
                    comparison = "adjusted hybrid - unadjusted hybrid"
                else:
                    left = runs[common & (runs["structure"] == "both") & ~runs["adjusted"]]
                    right = runs[common & (runs["structure"] == "content") & ~runs["adjusted"]]
                    comparison = "hybrid - content"
                if left.empty or right.empty:
                    continue
                paired = left.merge(right, on="sample_seed", suffixes=("_left", "_right"))
                if len(paired) != len(left) or len(paired) != len(right):
                    raise RuntimeError("Problem 3 paired samples are not one-to-one")
                for metric in ("MRR", "nDCG@10", "AUC"):
                    difference = paired[f"{metric}_left"] - paired[f"{metric}_right"]
                    n = len(difference)
                    mean = float(difference.mean())
                    sd = float(difference.std(ddof=1)) if n > 1 else 0.0
                    half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
                    rows.append(
                        {
                            "comparison": comparison,
                            "rho": rho,
                            "history": history,
                            "adjusted": adjusted,
                            "metric": metric,
                            "n_pairs": n,
                            "difference_mean": mean,
                            "difference_sd": sd,
                            "ci95_low": mean - half,
                            "ci95_high": mean + half,
                            "left_regularisation": float(paired["regularisation_left"].iloc[0]),
                            "right_regularisation": float(paired["regularisation_right"].iloc[0]),
                        }
                    )
    for rho in (0.15, 0.35, 1.0):
        for structure in ("content", "both"):
            common = (runs["rho"] == rho) & (runs["structure"] == structure) & ~runs["adjusted"]
            left = runs[common & (runs["history"] == "last5")]
            right = runs[common & (runs["history"] == "full")]
            if left.empty or right.empty:
                continue
            paired = left.merge(right, on="sample_seed", suffixes=("_left", "_right"))
            if len(paired) != len(left) or len(paired) != len(right):
                raise RuntimeError("Problem 3 history samples are not one-to-one")
            for metric in ("MRR", "nDCG@10", "AUC"):
                difference = paired[f"{metric}_left"] - paired[f"{metric}_right"]
                n = len(difference)
                mean = float(difference.mean())
                sd = float(difference.std(ddof=1)) if n > 1 else 0.0
                half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
                rows.append(
                    {
                        "comparison": f"last5 - full within {structure}",
                        "rho": rho,
                        "history": "last5 - full",
                        "adjusted": False,
                        "metric": metric,
                        "n_pairs": n,
                        "difference_mean": mean,
                        "difference_sd": sd,
                        "ci95_low": mean - half,
                        "ci95_high": mean + half,
                        "left_regularisation": float(paired["regularisation_left"].iloc[0]),
                        "right_regularisation": float(paired["regularisation_right"].iloc[0]),
                    }
                )
    return pd.DataFrame(rows)


def plot_learning_curves(root, aggregate, runs):
    figures = root / "results" / "figures"
    labels = {
        ("content", "full"): "Content full",
        ("content", "last5"): "Content last5",
        ("both", "full"): "Hybrid full",
        ("both", "last5"): "Hybrid last5",
    }
    colors = {
        ("content", "full"): "#2878B5",
        ("content", "last5"): "#76B7B2",
        ("both", "full"): "#C82423",
        ("both", "last5"): "#F28E2B",
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for key, label in labels.items():
        subset = aggregate[
            (aggregate["structure"] == key[0])
            & (aggregate["history"] == key[1])
            & (~aggregate["adjusted"])
        ].sort_values("rho")
        x = subset["rho"] * 100
        y = subset["MRR_mean"]
        low = subset["MRR_ci95_low"]
        high = subset["MRR_ci95_high"]
        ax.plot(x, y, marker="o", label=label, color=colors[key])
        ax.fill_between(x, low, high, alpha=0.12, color=colors[key])
    ax.set_xlabel("Training impressions retained (%)")
    ax.set_ylabel("Validation MRR")
    ax.set_title("Data-size sensitivity on the fixed validation set")
    ax.set_xticks([15, 35, 100], ["15%", "35%", "100%"])
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "p3_learning_curves.png", dpi=220)
    plt.close(fig)

    paired = paired_comparisons(runs)
    paired = paired[(paired["comparison"] == "hybrid - content") & (paired["metric"] == "MRR")]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for history, color in (("full", "#C82423"), ("last5", "#F28E2B")):
        subset = paired[paired["history"] == history].set_index("rho").loc[[0.15, 0.35, 1.0]]
        x = np.array([15, 35, 100])
        y = subset["difference_mean"].to_numpy()
        lower = y - subset["ci95_low"].to_numpy()
        upper = subset["ci95_high"].to_numpy() - y
        ax.errorbar(
            x,
            y,
            yerr=np.vstack([lower, upper]),
            marker="o",
            capsize=4,
            label=history,
            color=color,
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks([15, 35, 100], ["15%", "35%", "100%"])
    ax.set_xlabel("Training impressions retained (%)")
    ax.set_ylabel("ΔMRR (Hybrid − Content)")
    ax.set_title("Does the behavioural gain survive data reduction?")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "p3_hybrid_gain.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, train, validation, _ = split_development(root)
    config = json.loads(
        (root / "results" / "configs" / "p2_frozen_config.json").read_text(encoding="utf-8")
    )
    best_regularisation = float(config["best_both_key"].rsplit("_", 1)[1])
    rows = []
    for rho, seeds in ((0.15, (11, 22, 33, 44, 55)), (0.35, (11, 22, 33, 44, 55))):
        for sample_seed in seeds:
            for structure in ("content", "both"):
                for history in ("full", "last5"):
                    reg = best_regularisation if structure == "both" else 0.0
                    row = run_single(
                        root, train, validation, rho, sample_seed, structure, history, reg
                    )
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(
                        root / "results" / "tables" / "p3_subsample_runs_in_progress.csv",
                        index=False,
                    )
    rows.extend(full_data_runs(root, best_regularisation))
    runs = pd.DataFrame(rows)
    runs.to_csv(root / "results" / "tables" / "p3_all_runs.csv", index=False)
    aggregate = aggregate_runs(runs)
    aggregate.to_csv(root / "results" / "tables" / "p3_aggregate.csv", index=False)

    # Pre-registered adjustment: only if the unadjusted hybrid loses to content.
    adjustment_rows = []
    for rho in (0.15, 0.35):
        for history in ("full", "last5"):
            point = aggregate[
                (aggregate["rho"] == rho)
                & (aggregate["history"] == history)
                & (~aggregate["adjusted"])
            ]
            hybrid_mrr = point[point["structure"] == "both"]["MRR_mean"].iloc[0]
            content_mrr = point[point["structure"] == "content"]["MRR_mean"].iloc[0]
            if hybrid_mrr < content_mrr:
                for sample_seed in (11, 22, 33, 44, 55):
                    row = run_single(
                        root,
                        train,
                        validation,
                        rho,
                        sample_seed,
                        "both",
                        history,
                        best_regularisation / rho,
                        adjusted=True,
                    )
                    adjustment_rows.append(row)
    if adjustment_rows:
        all_rows = pd.concat([runs, pd.DataFrame(adjustment_rows)], ignore_index=True)
        all_rows.to_csv(root / "results" / "tables" / "p3_all_runs.csv", index=False)
        aggregate = aggregate_runs(all_rows)
        aggregate.to_csv(root / "results" / "tables" / "p3_aggregate.csv", index=False)

    all_rows = (
        pd.concat([runs, pd.DataFrame(adjustment_rows)], ignore_index=True)
        if adjustment_rows
        else runs
    )
    paired = paired_comparisons(all_rows)
    paired.to_csv(root / "results" / "tables" / "p3_paired_comparisons.csv", index=False)

    selection = {}
    base = aggregate[~aggregate["adjusted"]]
    for rho in (0.15, 0.35, 1.0):
        subset = base[base["rho"] == rho]
        best = subset.loc[subset["MRR_mean"].idxmax()]
        selection[str(rho)] = {
            "structure": best["structure"],
            "history": best["history"],
            "MRR_mean": best["MRR_mean"],
            "matches_p2_structure": best["structure"] == config["structure"],
            "matches_p2_history": best["history"] == config["history"],
        }
    json_dump(root / "results" / "configs" / "p3_selection_by_fraction.json", selection)
    plot_learning_curves(root, aggregate, all_rows)
    print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
