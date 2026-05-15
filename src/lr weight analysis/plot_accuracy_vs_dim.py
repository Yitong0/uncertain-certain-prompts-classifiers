"""
plot_accuracy_vs_dimensions.py
-------------------------------
Plot model performance as a function of number of dimensions used.

Supervisor-style plot:
    x-axis = number of dimensions
    y-axis = metric

Usage:
    python plot_accuracy_vs_dimensions.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


results = {
    "dimensions": [5, 10, 20, 50, 100, 200, 512],
    "accuracy":   [0.8911, 0.9002, 0.9156, 0.9441, 0.9715, 0.9869, 0.9875],
    "macro_f1":   [0.5872, 0.6570, 0.7441, 0.8540, 0.9291, 0.9673, 0.9692],
    "f1_certain": [0.2329, 0.3682, 0.5346, 0.7394, 0.8744, 0.9421, 0.9455],
    "f1_uncertain":[0.9414, 0.9458, 0.9536, 0.9687, 0.9839, 0.9926, 0.9929],
    "auc":        [0.8369, 0.8545, 0.9087, 0.9728, 0.9914, 0.9968, 0.9972],
}

df = pd.DataFrame(results)

OUT_DIR = Path("results/lr_weight_analysis/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(12, 7))

# Colors
accuracy_color = "#7C3AED"
macrof1_color = "#EC4899"
auc_color = "#059669"

x = df["dimensions"]

# Accuracy
plt.plot(
    x,
    df["accuracy"],
    marker="o",
    markersize=9,
    linewidth=3,
    color=accuracy_color,
    label="Accuracy",
)

# Macro F1
plt.plot(
    x,
    df["macro_f1"],
    marker="o",
    markersize=9,
    linewidth=3,
    color=macrof1_color,
    label="Macro F1",
)

# AUC
plt.plot(
    x,
    df["auc"],
    marker="o",
    markersize=9,
    linewidth=3,
    color=auc_color,
    label="AUC",
)

# Log-scale x-axis
plt.xscale("log")

plt.xlabel(
    "Number of selected dimensions (log scale)",
    fontsize=14,
)

plt.ylabel(
    "Performance score",
    fontsize=14,
)

plt.title(
    "Performance vs Number of Selected CLIP Dimensions",
    fontsize=16,
    pad=16,
)

# Exact dimension ticks
plt.xticks(
    ticks=x,
    labels=[str(v) for v in x],
    fontsize=12,
)

plt.yticks(fontsize=12)

plt.ylim(0.5, 1.02)

plt.grid(
    alpha=0.25,
    linestyle="--",
)

plt.legend(
    fontsize=12,
    frameon=True,
)

plt.tight_layout()

out_path = OUT_DIR / "performance_vs_dimensions.png"

plt.savefig(
    out_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print(f"Saved plot → {out_path}")