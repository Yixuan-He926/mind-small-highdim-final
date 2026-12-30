"""Crop real VSCode figure screenshots to the displayed image rectangle.

Input:  report/figure_screenshots/raw_01.png ... raw_11.png (full-screen captures)
Output: report/figure_screenshots/fig_01_<source>.png ... fig_11_<source>.png

The crop rectangle is detected from the bright image area against VSCode's dark
UI: rows/columns whose bright-pixel coverage is high, with a small 1-D closing
to bridge thin axes/grid lines that cross the image.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SHOT_DIR = ROOT / "report" / "figure_screenshots"
FIG_DIR = ROOT / "results" / "figures"

ITEMS = [
    ("01", "p1_category_ctr.png"),
    ("02", "p1_embedding_structure.png"),
    ("03", "p1_semantic_relation.png"),
    ("04", "p1_initial_models.png"),
    ("05", "p2_history_by_user.png"),
    ("06", "p2_ablation.png"),
    ("07", "p2_history_strata.png"),
    ("08", "p3_learning_curves.png"),
    ("09", "p3_hybrid_gain.png"),
    ("10", "p4_lightfm_reproduction.png"),
    ("11", "final_E1_E2.png"),
]


def longest_true_run(vec: np.ndarray, close_k: int = 11) -> tuple[int, int]:
    closed = ndimage.binary_closing(vec, structure=np.ones(close_k))
    idx = np.where(closed)[0]
    if len(idx) == 0:
        raise RuntimeError("no bright run found")
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    run = max(runs, key=len)
    return int(run[0]), int(run[-1]) + 1


def detect_rectangle(arr: np.ndarray) -> tuple[int, int, int, int]:
    h, w = arr.shape[:2]
    # Use the max channel (not the mean) so saturated green/orange bars still
    # count as picture pixels against the dark UI background.
    bright = arr.max(axis=2) > 70
    # A central horizontal band lies inside every figure preview; rows of the
    # displayed image are almost entirely non-dark.
    x_lo, x_hi = int(w * 0.125), int(w * 0.9375)
    row_frac = bright[:, x_lo:x_hi].mean(axis=1)
    y0, y1 = longest_true_run(row_frac > 0.55)
    col_frac = bright[y0:y1].mean(axis=0)
    x0, x1 = longest_true_run(col_frac > 0.55)
    return x0, y0, x1, y1


def main() -> None:
    print(f"{'idx':>3} {'source':32} {'raw':>10} {'crop':>11} {'orig':>10} {'ar_diff':>8}")
    for idx, src_name in ITEMS:
        raw_path = SHOT_DIR / f"raw_{idx}.png"
        if not raw_path.exists():
            raise FileNotFoundError(raw_path)
        raw = Image.open(raw_path).convert("RGB")
        arr = np.asarray(raw)
        x0, y0, x1, y1 = detect_rectangle(arr)
        # Trim a 1 px anti-aliased boundary on each side so the crop contains
        # only the image preview, not VSCode chrome.
        x0, y0, x1, y1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
        crop = raw.crop((x0, y0, x1, y1))
        orig = Image.open(FIG_DIR / src_name)
        out_name = f"fig_{idx}_{src_name}"
        crop.save(SHOT_DIR / out_name)
        ar_crop = crop.width / crop.height
        ar_orig = orig.width / orig.height
        diff = (ar_crop - ar_orig) / ar_orig * 100
        print(
            f"{idx:>3} {src_name:32} {raw.width}x{raw.height:<4} "
            f"{crop.width}x{crop.height:<5} {orig.width}x{orig.height:<4} {diff:+.3f}%"
        )
        assert abs(diff) < 0.8, f"aspect mismatch for {src_name}: {diff:.3f}%"


if __name__ == "__main__":
    main()
