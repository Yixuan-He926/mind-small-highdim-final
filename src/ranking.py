#!/usr/bin/env python3
"""Ranking data, models, metrics and uncertainty utilities for MIND."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

METRICS = ("MRR", "nDCG@5", "nDCG@10", "AUC")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_arrays(root: Path, name: str) -> dict[str, np.ndarray]:
    with np.load(root / "data" / "processed" / f"{name}.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["history_full"] = np.load(root / "data" / "processed" / f"{name}_history_full.npy")
    arrays["history_last5"] = np.load(root / "data" / "processed" / f"{name}_history_last5.npy")
    return arrays


def subset_impressions(arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    """Copy a ragged impression subset while preserving candidate/history order."""
    indices = np.asarray(indices, dtype=np.int64)
    n = len(indices)
    result = {
        "impression_id": arrays["impression_id"][indices].copy(),
        "user_id": arrays["user_id"][indices].copy(),
        "time": arrays["time"][indices].copy(),
        "history_full": arrays["history_full"][indices].copy(),
        "history_last5": arrays["history_last5"][indices].copy(),
    }
    for key in ("time_split", "seen_user_early"):
        if key in arrays:
            result[key] = arrays[key][indices].copy()
    for kind in ("candidate", "history"):
        offsets = arrays[f"{kind}_offsets"]
        values = arrays[f"{kind}_news"]
        new_offsets = np.zeros(n + 1, dtype=np.int64)
        lengths = np.diff(offsets)[indices]
        new_offsets[1:] = np.cumsum(lengths)
        new_values = np.empty(new_offsets[-1], dtype=values.dtype)
        new_labels = np.empty(new_offsets[-1], dtype=np.int8) if kind == "candidate" else None
        for j, i in enumerate(indices):
            start, end = offsets[i], offsets[i + 1]
            new_start, new_end = new_offsets[j], new_offsets[j + 1]
            new_values[new_start:new_end] = values[start:end]
            if kind == "candidate":
                new_labels[new_start:new_end] = arrays["labels"][start:end]
        result[f"{kind}_offsets"] = new_offsets
        result[f"{kind}_news"] = new_values
        if kind == "candidate":
            result["labels"] = new_labels
    return result


def build_id_mappings(
    train: dict[str, np.ndarray], all_news_rows: int = 65238
) -> tuple[dict[str, int], np.ndarray]:
    user_mapping = {user: i + 1 for i, user in enumerate(sorted(set(train["user_id"].tolist())))}
    news_mapping = np.zeros(all_news_rows, dtype=np.int64)
    seen_news = np.unique(train["candidate_news"])
    news_mapping[seen_news] = np.arange(1, len(seen_news) + 1)
    return user_mapping, news_mapping


def map_users(arrays: dict[str, np.ndarray], mapping: dict[str, int]) -> np.ndarray:
    return np.asarray([mapping.get(user, 0) for user in arrays["user_id"]], dtype=np.int64)


def popularity_scores(
    train: dict[str, np.ndarray], evaluation: dict[str, np.ndarray], news_count: int = 65238
) -> np.ndarray:
    exposures = np.bincount(train["candidate_news"], minlength=news_count).astype(np.float64)
    clicks = np.bincount(train["candidate_news"], weights=train["labels"], minlength=news_count)
    smoothed_ctr = (clicks + 1.0) / (exposures + 2.0)
    global_ctr = float(clicks.sum() / exposures.sum())
    ctr = np.where(exposures > 0, smoothed_ctr, global_ctr)
    # Click count is a near-tie breaker only, consistent with the protocol.
    score_by_news = ctr + 1e-10 * np.log1p(clicks)
    return score_by_news[evaluation["candidate_news"]].astype(np.float64)


def content_cosine_scores(
    evaluation: dict[str, np.ndarray], embeddings: np.ndarray, history: str, fallback: np.ndarray
) -> np.ndarray:
    profiles = evaluation[f"history_{history}"]
    scores = np.empty(len(evaluation["candidate_news"]), dtype=np.float64)
    offsets = evaluation["candidate_offsets"]
    for i in range(len(offsets) - 1):
        start, end = offsets[i], offsets[i + 1]
        rows = evaluation["candidate_news"][start:end]
        norm = float(np.linalg.norm(profiles[i]))
        if norm > 0:
            unit_profile = profiles[i] / norm
            scores[start:end] = np.asarray(embeddings[rows]) @ unit_profile
        else:
            scores[start:end] = fallback[start:end]
    return scores


class DualRanker(nn.Module):
    def __init__(
        self,
        semantic_embeddings: np.ndarray,
        user_count: int,
        item_count: int,
        dimension: int = 64,
        use_user: bool = False,
        use_item: bool = False,
    ) -> None:
        super().__init__()
        # Copy the read-only memmap into writable CPU memory. Some Windows
        # PyTorch builds can otherwise crash inside advanced indexing kernels.
        self.register_buffer(
            "semantic", torch.from_numpy(np.array(semantic_embeddings, dtype=np.float32, copy=True))
        )
        input_dimension = self.semantic.shape[1]
        self.user_linear = nn.Linear(input_dimension, dimension)
        self.news_linear = nn.Linear(input_dimension, dimension)
        self.dimension = dimension
        self.use_user = use_user
        self.use_item = use_item
        if use_user:
            self.user_embedding = nn.Embedding(user_count + 1, dimension, padding_idx=0)
            nn.init.zeros_(self.user_embedding.weight)
        if use_item:
            self.item_embedding = nn.Embedding(item_count + 1, dimension, padding_idx=0)
            self.item_bias = nn.Embedding(item_count + 1, 1, padding_idx=0)
            nn.init.zeros_(self.item_embedding.weight)
            nn.init.zeros_(self.item_bias.weight)

    def forward(self, history, candidate_news, candidate_items, users, mask):
        candidate_semantic = self.semantic[candidate_news]
        query = self.user_linear(history)
        values = self.news_linear(candidate_semantic)
        regularisation = history.new_zeros(())
        if self.use_user:
            user_residual = self.user_embedding(users)
            query = query + user_residual
            regularisation = regularisation + user_residual.pow(2).sum() / history.shape[0]
        if self.use_item:
            item_residual = self.item_embedding(candidate_items)
            values = values + item_residual
            active = mask.unsqueeze(-1)
            regularisation = (
                regularisation + (item_residual.pow(2) * active).sum() / history.shape[0]
            )
        scores = (query.unsqueeze(1) * values).sum(dim=-1) / math.sqrt(self.dimension)
        if self.use_item:
            bias = self.item_bias(candidate_items).squeeze(-1)
            scores = scores + bias
            regularisation = regularisation + (bias.pow(2) * mask).sum() / history.shape[0]
        scores = scores.masked_fill(~mask, -1e9)
        return scores, regularisation


@dataclass
class TrainResult:
    model: DualRanker
    best_epoch: int
    best_mrr: float | None
    history: list[dict]
    seconds: float


def prepare_tensors(
    arrays: dict[str, np.ndarray],
    history: str,
    user_mapping: dict[str, int],
    news_mapping: np.ndarray,
) -> dict[str, torch.Tensor]:
    offsets = arrays["candidate_offsets"]
    sizes = np.diff(offsets)
    n, max_size = len(sizes), int(sizes.max())
    candidate_news = np.zeros((n, max_size), dtype=np.int64)
    candidate_items = np.zeros((n, max_size), dtype=np.int64)
    labels = np.zeros((n, max_size), dtype=np.float32)
    mask = np.zeros((n, max_size), dtype=bool)
    for i in range(n):
        start, end = offsets[i], offsets[i + 1]
        size = end - start
        rows = arrays["candidate_news"][start:end]
        candidate_news[i, :size] = rows
        candidate_items[i, :size] = news_mapping[rows]
        labels[i, :size] = arrays["labels"][start:end]
        mask[i, :size] = True
    return {
        "history": torch.from_numpy(arrays[f"history_{history}"]),
        "candidate_news": torch.from_numpy(candidate_news),
        "candidate_items": torch.from_numpy(candidate_items),
        "labels": torch.from_numpy(labels),
        "mask": torch.from_numpy(mask),
        "users": torch.from_numpy(map_users(arrays, user_mapping)),
    }


def train_model(
    embeddings: np.ndarray,
    train: dict[str, np.ndarray],
    validation: dict[str, np.ndarray],
    history: str,
    use_user: bool,
    use_item: bool,
    seed: int,
    id_regularisation: float,
    max_epochs: int = 40,
    patience: int = 6,
    batch_size: int = 256,
    dimension: int = 64,
    fixed_epochs: int | None = None,
    evaluate_during_training: bool = True,
    verbose: bool = False,
) -> TrainResult:
    started = time.time()
    if fixed_epochs is None and not evaluate_during_training:
        raise ValueError("Early stopping requires validation metrics")
    set_seed(seed)
    user_mapping, news_mapping = build_id_mappings(train, embeddings.shape[0])
    train_tensors = prepare_tensors(train, history, user_mapping, news_mapping)
    validation_tensors = (
        prepare_tensors(validation, history, user_mapping, news_mapping)
        if evaluate_during_training
        else None
    )
    model = DualRanker(
        embeddings,
        len(user_mapping),
        int(news_mapping.max()),
        dimension=dimension,
        use_user=use_user,
        use_item=use_item,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    n = len(train["impression_id"])
    best_mrr = -float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    log = []
    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            indices = permutation[start : start + batch_size]
            batch = {key: value[indices] for key, value in train_tensors.items()}
            scores, regularisation = model(
                batch["history"],
                batch["candidate_news"],
                batch["candidate_items"],
                batch["users"],
                batch["mask"],
            )
            targets = batch["labels"] / batch["labels"].sum(dim=1, keepdim=True)
            loss = -(torch.log_softmax(scores, dim=1) * targets).sum(dim=1).mean()
            loss = loss + id_regularisation * regularisation
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(indices)
        mrr = None
        if evaluate_during_training:
            scores = predict_padded(model, validation_tensors, batch_size=128)
            metric_arrays = padded_metric_arrays(scores, validation_tensors)
            mrr = float(metric_arrays["MRR"].mean())
        log.append({"epoch": epoch, "loss": epoch_loss / n, "validation_mrr": mrr})
        if verbose and evaluate_during_training:
            print(f"epoch={epoch} loss={epoch_loss/n:.5f} val_MRR={mrr:.5f}", flush=True)
        elif verbose:
            print(f"epoch={epoch} loss={epoch_loss/n:.5f}", flush=True)
        if fixed_epochs is None:
            if mrr > best_mrr + 1e-7:
                best_mrr = mrr
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                    if key != "semantic"
                }
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
    if fixed_epochs is not None:
        best_epoch = fixed_epochs
        best_mrr = mrr
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
            if key != "semantic"
        }
    model.load_state_dict(best_state, strict=False)
    return TrainResult(model, best_epoch, best_mrr, log, time.time() - started)


def predict_padded(
    model: DualRanker, tensors: dict[str, torch.Tensor], batch_size: int = 128
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(tensors["history"]), batch_size):
            batch = {key: value[start : start + batch_size] for key, value in tensors.items()}
            scores, _ = model(
                batch["history"],
                batch["candidate_news"],
                batch["candidate_items"],
                batch["users"],
                batch["mask"],
            )
            outputs.append(scores.cpu())
    return torch.cat(outputs)


def padded_metric_arrays(
    scores: torch.Tensor, tensors: dict[str, torch.Tensor]
) -> dict[str, np.ndarray]:
    flat_scores = scores[tensors["mask"]].numpy()
    flat_labels = tensors["labels"][tensors["mask"]].numpy().astype(np.int8)
    flat_news = tensors["candidate_news"][tensors["mask"]].numpy().astype(np.int32)
    offsets = np.concatenate([[0], np.cumsum(tensors["mask"].sum(dim=1).numpy())])
    return metric_arrays(flat_scores, flat_labels, offsets, flat_news)


def predict_flat(
    model: DualRanker,
    arrays: dict[str, np.ndarray],
    history: str,
    user_mapping: dict[str, int],
    news_mapping: np.ndarray,
) -> np.ndarray:
    tensors = prepare_tensors(arrays, history, user_mapping, news_mapping)
    scores = predict_padded(model, tensors)
    return scores[tensors["mask"]].numpy().astype(np.float32)


def model_mappings(
    model: DualRanker, train: dict[str, np.ndarray]
) -> tuple[dict[str, int], np.ndarray]:
    return build_id_mappings(train, model.semantic.shape[0])


def metric_arrays(
    scores: np.ndarray, labels: np.ndarray, offsets: np.ndarray, candidate_news: np.ndarray
) -> dict[str, np.ndarray]:
    n = len(offsets) - 1
    result = {metric: np.zeros(n, dtype=np.float64) for metric in METRICS}
    for i in range(n):
        start, end = offsets[i], offsets[i + 1]
        s = np.asarray(scores[start:end], dtype=np.float64)
        y = np.asarray(labels[start:end], dtype=np.int8)
        news = candidate_news[start:end]
        order = np.lexsort((news, -s))
        ranked = y[order]
        positive_positions = np.flatnonzero(ranked) + 1
        result["MRR"][i] = 1.0 / positive_positions[0]
        gains = (np.exp2(ranked) - 1.0) / np.log2(np.arange(2, len(ranked) + 2))
        ideal = np.sort(y)[::-1]
        ideal_gains = (np.exp2(ideal) - 1.0) / np.log2(np.arange(2, len(ideal) + 2))
        for k in (5, 10):
            result[f"nDCG@{k}"][i] = gains[:k].sum() / ideal_gains[:k].sum()
        positives = int(y.sum())
        negatives = len(y) - positives
        ranks = rankdata(s, method="average")
        result["AUC"][i] = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (
            positives * negatives
        )
    return result


def evaluate_scores(arrays: dict[str, np.ndarray], scores: np.ndarray) -> dict[str, np.ndarray]:
    return metric_arrays(
        scores, arrays["labels"], arrays["candidate_offsets"], arrays["candidate_news"]
    )


def summarise_metrics(
    metrics: dict[str, np.ndarray], mask: np.ndarray | None = None
) -> dict[str, float]:
    if mask is None:
        mask = np.ones(len(next(iter(metrics.values()))), dtype=bool)
    return {metric: float(values[mask].mean()) for metric, values in metrics.items()}


def bootstrap_interval(
    values: np.ndarray, seed: int = 2026, resamples: int = 2000
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(values)
    # Chunking avoids a large resamples x n temporary array.
    means = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 250):
        count = min(250, resamples - start)
        indices = rng.integers(0, n, size=(count, n))
        means[start : start + count] = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


def paired_bootstrap(
    first: dict[str, np.ndarray],
    second: dict[str, np.ndarray],
    seed: int = 2026,
    resamples: int = 2000,
) -> dict:
    """Return second minus first paired differences and percentile intervals."""
    output = {}
    for metric in METRICS:
        difference = second[metric] - first[metric]
        low, high = bootstrap_interval(difference, seed=seed, resamples=resamples)
        output[metric] = {"difference": float(difference.mean()), "ci95": [low, high]}
    return output


def save_prediction(
    path: Path, arrays: dict[str, np.ndarray], scores: np.ndarray, metadata: dict
) -> None:
    np.savez_compressed(
        path,
        impression_id=arrays["impression_id"],
        candidate_offsets=arrays["candidate_offsets"],
        candidate_news=arrays["candidate_news"],
        labels=arrays["labels"],
        scores=scores,
        metadata=json.dumps(metadata, ensure_ascii=False),
    )


def load_prediction(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
