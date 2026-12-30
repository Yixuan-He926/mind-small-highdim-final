#!/usr/bin/env python3
"""Post-hoc fixed-step control for Problem 3.

This script does not modify any frozen main result. It trains the selected
+both/full structure on 15%, 35% and 100% of the development training
impressions for the same number of optimizer steps (75 steps, equal to one
pass over the 100% data), evaluates on the development validation split only,
and records the outcome as an exploratory optimization-step diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ranking import (
    DualRanker,
    build_id_mappings,
    evaluate_scores,
    load_arrays,
    prepare_tensors,
    save_prediction,
    set_seed,
    subset_impressions,
    summarise_metrics,
)
from run_development import split_development

TARGET_STEPS = 75
BATCH_SIZE = 256
SEEDS = [11, 22, 33]
RHOS = [0.15, 0.35, 1.0]
REGULARISATION = 1e-2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def train_fixed_steps(sampled, embeddings, seed, steps):
    set_seed(seed)
    user_mapping, news_mapping = build_id_mappings(sampled, embeddings.shape[0])
    tensors = prepare_tensors(sampled, "full", user_mapping, news_mapping)
    model = DualRanker(
        embeddings,
        len(user_mapping),
        int(news_mapping.max()),
        dimension=64,
        use_user=True,
        use_item=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    n = len(sampled["impression_id"])
    completed = 0
    model.train()
    while completed < steps:
        permutation = torch.randperm(n)
        for start in range(0, n, BATCH_SIZE):
            if completed >= steps:
                break
            indices = permutation[start : start + BATCH_SIZE]
            batch = {key: value[indices] for key, value in tensors.items()}
            scores, regularisation = model(
                batch["history"],
                batch["candidate_news"],
                batch["candidate_items"],
                batch["users"],
                batch["mask"],
            )
            targets = batch["labels"] / batch["labels"].sum(dim=1, keepdim=True)
            loss = -(torch.log_softmax(scores, dim=1) * targets).sum(dim=1).mean()
            loss = loss + REGULARISATION * regularisation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            completed += 1
    return model, user_mapping, news_mapping, completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = root / "results" / "configs" / "step_control_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            raise RuntimeError("Fixed-step diagnostic already evaluated; refusing to repeat")

    frozen = {
        "status": "frozen_before_step_control_training",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_role": (
            "post-hoc exploratory optimization-step control on validation only; "
            "never used for model selection"
        ),
        "spec": {
            "structure": "both",
            "history": "full",
            "dimension": 64,
            "id_regularisation": REGULARISATION,
            "rhos": RHOS,
            "seeds": SEEDS,
            "target_steps": TARGET_STEPS,
            "batch_size": BATCH_SIZE,
            "evaluation_split": "validation",
        },
        "code_sha256": {
            name: sha256(root / "src" / name)
            for name in ("ranking.py", "mind_data.py", "run_step_control.py")
        },
    }
    json_dump(config_path, frozen)

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, train, validation, _ = split_development(root)
    embeddings = np.load(root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
    rows = []
    for rho in RHOS:
        for seed in SEEDS:
            if rho == 1.0:
                sampled = train
            else:
                rng = np.random.default_rng(seed)
                size = int(round(rho * len(train["impression_id"])))
                indices = np.sort(
                    rng.choice(len(train["impression_id"]), size=size, replace=False)
                )
                sampled = subset_impressions(train, indices)
            started = time.time()
            model, user_mapping, news_mapping, completed = train_fixed_steps(
                sampled, embeddings, seed, TARGET_STEPS
            )
            elapsed = time.time() - started
            model.eval()
            with torch.no_grad():
                validation_tensors = prepare_tensors(validation, "full", user_mapping, news_mapping)
                scores = []
                for start in range(0, len(validation_tensors["history"]), 128):
                    batch = {
                        key: value[start : start + 128]
                        for key, value in validation_tensors.items()
                    }
                    output, _ = model(
                        batch["history"],
                        batch["candidate_news"],
                        batch["candidate_items"],
                        batch["users"],
                        batch["mask"],
                    )
                    scores.append(output.cpu())
                padded = torch.cat(scores)
                flat_scores = padded[validation_tensors["mask"]].numpy().astype(np.float32)
            prediction_path = (
                root
                / "results"
                / "predictions"
                / f"p3_step_control_rho_{int(rho * 100)}_seed_{seed}.npz"
            )
            save_prediction(
                prediction_path,
                validation,
                flat_scores,
                {
                    "model": "step_control_both_full",
                    "rho": rho,
                    "seed": seed,
                    "steps": completed,
                    "target_steps": TARGET_STEPS,
                    "training_impressions": int(len(sampled["impression_id"])),
                    "analysis_role": "post-hoc exploratory step control",
                },
            )
            metrics = evaluate_scores(validation, flat_scores)
            batches = int(np.ceil(len(sampled["impression_id"]) / BATCH_SIZE))
            rows.append(
                {
                    "rho": rho,
                    "sample_seed": seed,
                    "training_impressions": int(len(sampled["impression_id"])),
                    "batches_per_epoch": batches,
                    "steps": completed,
                    "MRR": float(metrics["MRR"].mean()),
                    "nDCG@5": float(metrics["nDCG@5"].mean()),
                    "nDCG@10": float(metrics["nDCG@10"].mean()),
                    "AUC": float(metrics["AUC"].mean()),
                    "seconds": elapsed,
                }
            )
            print(f"rho={rho} seed={seed} MRR={rows[-1]['MRR']:.4f} steps={completed}", flush=True)
            del model

    frame = pd.DataFrame(rows)
    frame.to_csv(root / "results" / "tables" / "p3_step_control.csv", index=False)
    frozen["status"] = "completed"
    frozen["completed_utc"] = datetime.now(timezone.utc).isoformat()
    json_dump(config_path, frozen)
    print(frame.groupby("rho")["MRR"].agg(["mean", "std"]).to_string(), flush=True)


if __name__ == "__main__":
    main()