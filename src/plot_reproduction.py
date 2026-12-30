#!/usr/bin/env python3
"""Create the Problem 4 comparison table and figure from saved outputs."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

root = Path(__file__).resolve().parents[1]
output = root / "reproduction" / "lightfm" / "output"
summary = json.loads((output / "p4_reproduction_summary.json").read_text(encoding="utf-8"))
frame = pd.DataFrame(summary["results"])
frame.to_csv(root / "results" / "tables" / "p4_reproduction_comparison.csv", index=False)

labels = {"MF": "MF", "tags": "LightFM (tags)", "tags_ids": "LightFM (tags + IDs)"}
colors = {"MF": "#9E9E9E", "tags": "#2878B5", "tags_ids": "#C82423"}
fig, ax = plt.subplots(figsize=(8.8, 5.0))
x = np.arange(len(frame))
width = 0.34
ax.bar(x - width / 2, frame["original_auc"], width, label="Paper (10 repetitions)", color="#B8C4CE")
ax.bar(
    x + width / 2,
    frame["reproduced_mean_auc"],
    width,
    label="Reproduction (3 fixed splits)",
    color="#2878B5",
)
for i, row in frame.iterrows():
    split_values = np.asarray(row["split_aucs"], dtype=float)
    jitter = np.linspace(-0.055, 0.055, len(split_values))
    ax.scatter(
        np.full(len(split_values), i + width / 2) + jitter,
        split_values,
        color="#17252A",
        s=18,
        zorder=3,
    )
    ax.text(
        i + width / 2,
        row["reproduced_mean_auc"] + 0.012,
        f"{row['reproduced_mean_auc']:.4f}",
        ha="center",
        fontsize=9,
    )
ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
ax.set_xticks(x, [labels[name] for name in frame["model"]])
ax.set_ylim(0.45, 0.77)
ax.set_ylabel("Mean per-user ROC AUC (item cold-start)")
ax.set_title("Kula (2015): MovieLens 10M cold-start reproduction")
ax.legend(loc="upper left")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(root / "results" / "figures" / "p4_lightfm_reproduction.png", dpi=220)
plt.close(fig)
print(frame.to_string(index=False))
