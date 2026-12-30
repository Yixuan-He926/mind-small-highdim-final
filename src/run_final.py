#!/usr/bin/env python3
"""One-time frozen evaluation on E1 and E2.

The final models are fitted on all development impressions with a pre-frozen
number of epochs. No validation metrics are computed during this fit. E1/E2
scores are evaluated only after every seed has finished training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ranking import (
    METRICS,
    bootstrap_interval,
    build_id_mappings,
    content_cosine_scores,
    evaluate_scores,
    load_arrays,
    paired_bootstrap,
    popularity_scores,
    predict_flat,
    save_prediction,
    summarise_metrics,
    train_model,
)
from run_development import prediction_metrics

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    final_config_path = root / "results" / "configs" / "final_frozen_config.json"
    if final_config_path.exists():
        existing = json.loads(final_config_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            raise RuntimeError("E1/E2 evaluation is already complete; refusing to repeat it")
    p2_path = root / "results" / "configs" / "p2_frozen_config.json"
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    if not p2.get("late_evaluated"):
        raise RuntimeError("The one-time late development holdout must be completed first")
    if not (root / "results" / "tables" / "p3_aggregate.csv").exists():
        raise RuntimeError("Problem 3 must be completed before final evaluation")

    code_dir = root / "src"
    experiment_code_files = [
        "prepare_data.py",
        "mind_data.py",
        "ranking.py",
        "run_development.py",
        "run_data_size.py",
        "run_final.py",
    ]
    frozen = {
        "status": "frozen_before_final_training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "structure": p2["structure"],
            "history": p2["history"],
            "id_regularisation": p2["id_regularisation"],
            "dimension": p2["dimension"],
            "fixed_epochs": p2["final_epoch_median"],
            "seeds": p2["seeds"],
            "training_data": "all 31,697 development impressions",
            "validation_during_final_fit": False,
        },
        "baselines": [
            "all-development smoothed popularity",
            "full-history Content-Cos with popularity fallback",
        ],
        "code_sha256": {name: sha256(code_dir / name) for name in experiment_code_files},
        "data_manifest_sha256": sha256(root / "data" / "data_manifest.json"),
        "protocol_sha256": sha256(root / "experiment_protocol.md"),
        "p2_config_sha256": sha256(p2_path),
        "E1_E2_evaluated": False,
    }
    json_dump(final_config_path, frozen)

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    development = load_arrays(root, "development")
    targets = {name: load_arrays(root, name) for name in ("E1", "E2")}
    development_users = set(development["user_id"].tolist())
    for target in targets.values():
        target["seen_user_final"] = np.asarray(
            [user in development_users for user in target["user_id"]], dtype=bool
        )
    embeddings = np.load(root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
    user_mapping, news_mapping = build_id_mappings(development, embeddings.shape[0])
    np.savez_compressed(
        root / "results" / "logs" / "final_id_mappings.npz", news_mapping=news_mapping
    )

    score_lists = {name: [] for name in targets}
    training_seconds = {}
    epoch_logs = {}
    for seed in frozen["model"]["seeds"]:
        result = train_model(
            embeddings,
            development,
            development,
            history=frozen["model"]["history"],
            use_user=frozen["model"]["structure"] in {"user", "both"},
            use_item=frozen["model"]["structure"] in {"item", "both"},
            seed=seed,
            id_regularisation=frozen["model"]["id_regularisation"],
            fixed_epochs=frozen["model"]["fixed_epochs"],
            evaluate_during_training=False,
        )
        state = {
            key: value for key, value in result.model.state_dict().items() if key != "semantic"
        }
        torch.save(state, root / "results" / "logs" / f"final_model_seed_{seed}.pt")
        epoch_logs[str(seed)] = result.history
        for name, target in targets.items():
            scores = predict_flat(
                result.model, target, frozen["model"]["history"], user_mapping, news_mapping
            )
            score_lists[name].append(scores)
        training_seconds[str(seed)] = result.seconds
        print(f"Finished frozen final seed {seed}; no test early stopping", flush=True)
        del result

    # Baselines are also frozen before reading final metrics.
    baseline_predictions = {}
    for name, target in targets.items():
        popularity = popularity_scores(development, target, embeddings.shape[0])
        cosine = content_cosine_scores(target, embeddings, "full", popularity)
        save_prediction(
            root / "results" / "predictions" / f"final_{name}_popularity.npz",
            target,
            popularity,
            {"model": "popularity", "training": "all development"},
        )
        save_prediction(
            root / "results" / "predictions" / f"final_{name}_content_cos_full.npz",
            target,
            cosine,
            {"model": "content_cos_full", "training": "all development"},
        )
        baseline_predictions[(name, "popularity")] = popularity
        baseline_predictions[(name, "content_cos_full")] = cosine

    seed_rows = []
    for name, target in targets.items():
        for seed, scores in zip(frozen["model"]["seeds"], score_lists[name]):
            metrics = evaluate_scores(target, scores)
            seed_rows.append(
                {
                    "split": name,
                    "seed": seed,
                    **summarise_metrics(metrics),
                    "seconds": training_seconds[str(seed)],
                }
            )

    result_rows = []
    comparison_rows = []
    selected_metrics_by_split = {}
    for name, target in targets.items():
        selected_scores = np.mean(np.vstack(score_lists[name]), axis=0, dtype=np.float32)
        save_prediction(
            root / "results" / "predictions" / f"final_{name}_selected.npz",
            target,
            selected_scores,
            frozen["model"],
        )
        predictions = {
            "selected": selected_scores,
            "popularity": baseline_predictions[(name, "popularity")],
            "content_cos_full": baseline_predictions[(name, "content_cos_full")],
        }
        seen = target["seen_user_final"]
        for model_name, scores in predictions.items():
            metrics = evaluate_scores(target, scores)
            if model_name == "selected":
                selected_metrics_by_split[name] = metrics
            for group, mask in (
                ("overall", np.ones(len(seen), dtype=bool)),
                ("seen_in_development", seen),
                ("unseen_in_development", ~seen),
            ):
                row = {
                    "split": name,
                    "model": model_name,
                    "group": group,
                    "n": int(mask.sum()),
                    **summarise_metrics(metrics, mask),
                }
                row["MRR_ci95_low"], row["MRR_ci95_high"] = bootstrap_interval(metrics["MRR"][mask])
                result_rows.append(row)
        selected_metrics = selected_metrics_by_split[name]
        for baseline in ("popularity", "content_cos_full"):
            baseline_metrics = evaluate_scores(target, predictions[baseline])
            test = paired_bootstrap(baseline_metrics, selected_metrics)
            for metric, values in test.items():
                comparison_rows.append(
                    {
                        "split": name,
                        "comparison": f"selected_minus_{baseline}",
                        "metric": metric,
                        **values,
                    }
                )

    pd.DataFrame(seed_rows).to_csv(
        root / "results" / "tables" / "final_seed_metrics.csv", index=False
    )
    pd.DataFrame(result_rows).to_csv(
        root / "results" / "tables" / "final_E1_E2_results.csv", index=False
    )
    pd.DataFrame(comparison_rows).to_csv(
        root / "results" / "tables" / "final_E1_E2_paired_comparisons.csv", index=False
    )
    json_dump(root / "results" / "logs" / "final_training_epoch_logs.json", epoch_logs)

    results = pd.DataFrame(result_rows)
    overall = results[(results["model"] == "selected") & (results["group"] == "overall")]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = np.arange(3)
    width = 0.34
    for j, split in enumerate(("E1", "E2")):
        subset = overall[overall["split"] == split].iloc[0]
        ax.bar(
            x + (j - 0.5) * width,
            [subset[metric] for metric in ("MRR", "nDCG@10", "AUC")],
            width,
            label=split,
        )
    ax.set_xticks(x, ["MRR", "nDCG@10", "AUC"])
    ax.set_ylabel("Score")
    ax.set_title("Frozen final model evaluated separately on E1 and E2")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "results" / "figures" / "final_E1_E2.png", dpi=220)
    plt.close(fig)

    frozen["status"] = "completed"
    frozen["E1_E2_evaluated"] = True
    frozen["completed_utc"] = datetime.now(timezone.utc).isoformat()
    json_dump(final_config_path, frozen)
    p2["E1_E2_evaluated"] = True
    json_dump(p2_path, p2)
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
