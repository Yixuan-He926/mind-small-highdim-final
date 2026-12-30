#!/usr/bin/env python3
"""Post-hoc exploratory Content-Dual comparator on E1 and E2.

The primary frozen model in ``final_frozen_config.json`` is not changed here.
This script only trains the learnable full-history content comparator that was
used as the late-development comparator, fits it on all development
impressions with a fixed epoch budget, and evaluates it once on E1/E2.  The
result is explicitly exploratory and is never used for model selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ranking import (
    bootstrap_interval,
    build_id_mappings,
    evaluate_scores,
    load_arrays,
    paired_bootstrap,
    predict_flat,
    save_prediction,
    summarise_metrics,
    train_model,
)

SEEDS = [11, 22, 33]
FIXED_EPOCHS = 24  # median of P1 Content-Dual best epochs: 23, 33, 24
HISTORY = "full"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = root / "results" / "configs" / "posthoc_content_dual_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            raise RuntimeError(
                "Post-hoc Content-Dual comparator already evaluated; refusing to repeat"
            )

    frozen = {
        "status": "frozen_before_posthoc_training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_role": "post-hoc exploratory comparator; never used for model selection",
        "model": {
            "structure": "content_dual",
            "history": HISTORY,
            "dimension": 64,
            "fixed_epochs": FIXED_EPOCHS,
            "fixed_epoch_rule": "median of P1 Content-Dual development best epochs (23, 33, 24)",
            "seeds": SEEDS,
            "training_data": "all 31,697 development impressions",
            "validation_during_fit": False,
        },
        "evaluation_splits": ["E1", "E2"],
        "code_sha256": {
            name: sha256(root / "src" / name)
            for name in ("ranking.py", "mind_data.py", "run_posthoc_content_dual.py")
        },
    }
    json_dump(config_path, frozen)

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

    score_lists = {name: [] for name in targets}
    seed_rows = []
    training_seconds = {}
    epoch_logs = {}
    for seed in SEEDS:
        result = train_model(
            embeddings,
            development,
            development,
            history=HISTORY,
            use_user=False,
            use_item=False,
            seed=seed,
            id_regularisation=0.0,
            fixed_epochs=FIXED_EPOCHS,
            evaluate_during_training=False,
        )
        epoch_logs[str(seed)] = result.history
        training_seconds[str(seed)] = result.seconds
        for name, target in targets.items():
            scores = predict_flat(result.model, target, HISTORY, user_mapping, news_mapping)
            score_lists[name].append(scores)
            metrics = evaluate_scores(target, scores)
            seed_rows.append(
                {
                    "split": name,
                    "seed": seed,
                    **summarise_metrics(metrics),
                    "seconds": result.seconds,
                }
            )
        print(f"Finished post-hoc Content-Dual seed {seed}", flush=True)
        del result

    result_rows = []
    comparison_rows = []
    for name, target in targets.items():
        ensemble = np.mean(np.vstack(score_lists[name]), axis=0, dtype=np.float32)
        save_prediction(
            root / "results" / "predictions" / f"final_{name}_content_dual_full.npz",
            target,
            ensemble,
            {
                "model": "content_dual_full",
                "training": "all development",
                "fixed_epochs": FIXED_EPOCHS,
                "seeds": SEEDS,
                "analysis_role": "post-hoc exploratory comparator",
            },
        )
        metrics = evaluate_scores(target, ensemble)
        seen = target["seen_user_final"]
        for group, mask in (
            ("overall", np.ones(len(seen), dtype=bool)),
            ("seen_in_development", seen),
            ("unseen_in_development", ~seen),
        ):
            row = {
                "split": name,
                "model": "content_dual_full",
                "group": group,
                "n": int(mask.sum()),
                **summarise_metrics(metrics, mask),
            }
            if mask.any():
                row["MRR_ci95_low"], row["MRR_ci95_high"] = bootstrap_interval(metrics["MRR"][mask])
            else:
                row["MRR_ci95_low"], row["MRR_ci95_high"] = np.nan, np.nan
            result_rows.append(row)

        selected = np.load(root / "results" / "predictions" / f"final_{name}_selected.npz")[
            "scores"
        ]
        cosine = np.load(root / "results" / "predictions" / f"final_{name}_content_cos_full.npz")[
            "scores"
        ]
        comparisons = {
            "selected_minus_content_dual_full": (
                evaluate_scores(target, ensemble),
                evaluate_scores(target, selected),
            ),
            "content_dual_full_minus_content_cos_full": (
                evaluate_scores(target, cosine),
                evaluate_scores(target, ensemble),
            ),
        }
        for label, (first, second) in comparisons.items():
            test = paired_bootstrap(first, second)
            for metric, values in test.items():
                comparison_rows.append(
                    {"split": name, "comparison": label, "metric": metric, **values}
                )

    pd.DataFrame(seed_rows).to_csv(
        root / "results" / "tables" / "posthoc_content_dual_seed_metrics.csv", index=False
    )
    pd.DataFrame(result_rows).to_csv(
        root / "results" / "tables" / "posthoc_final_E1_E2_content_dual_results.csv",
        index=False,
    )
    pd.DataFrame(comparison_rows).to_csv(
        root / "results" / "tables" / "posthoc_final_E1_E2_paired_comparisons.csv",
        index=False,
    )
    json_dump(root / "results" / "logs" / "posthoc_content_dual_epoch_logs.json", epoch_logs)

    frozen["status"] = "completed"
    frozen["completed_utc"] = datetime.now(timezone.utc).isoformat()
    frozen["training_seconds"] = training_seconds
    json_dump(config_path, frozen)
    print(pd.DataFrame(result_rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
