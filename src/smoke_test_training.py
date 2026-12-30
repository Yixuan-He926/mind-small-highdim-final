#!/usr/bin/env python3
"""Small deterministic smoke test for forward/backward/evaluation kernels."""

from pathlib import Path

import numpy as np
import torch

from ranking import evaluate_scores, load_arrays, subset_impressions, train_model
from run_development import split_development

root = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
_, train, validation, _ = split_development(root)
train_small = subset_impressions(train, np.arange(512))
validation_small = subset_impressions(validation, np.arange(256))
embeddings = np.load(root / "data" / "given" / "news_embedding.npy", mmap_mode="r")
for use_user, use_item in ((False, False), (True, True)):
    result = train_model(
        embeddings,
        train_small,
        validation_small,
        history="full",
        use_user=use_user,
        use_item=use_item,
        seed=11,
        id_regularisation=1e-3,
        fixed_epochs=2,
        batch_size=64,
    )
    print(use_user, use_item, result.best_epoch, result.best_mrr, result.seconds)
final_smoke = train_model(
    embeddings,
    train_small,
    validation_small,
    history="full",
    use_user=True,
    use_item=True,
    seed=11,
    id_regularisation=1e-3,
    fixed_epochs=1,
    evaluate_during_training=False,
    batch_size=64,
)
assert all(row["validation_mrr"] is None for row in final_smoke.history)
print("SMOKE_TEST_OK")
