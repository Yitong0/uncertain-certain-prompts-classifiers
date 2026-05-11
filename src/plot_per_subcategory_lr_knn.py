"""
plot_per_subcategory_lr_knn.py
------------------------------
Compare Logistic Regression and KNN performance per uncertain subcategory.

Creates:
1. Accuracy comparison
2. Macro F1 comparison
3. AUC comparison
4. Combined 3-panel plot

Usage:
    python plot_per_subcategory_lr_knn.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT_DIR = Path("results/per_subcategory_comparison/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


data = {
    "subcategory": [
        "Adversarial\nNonsense",
        "Corrupted",
        "Gibberish",
        "Nonword",
        "Word\nSalad",
    ],

    "lr_accuracy": [1.0000, 0.9877, 1.0000, 0.9948, 0.9923],
    "lr_macro_f1": [1.0000, 0.9788, 1.0000, 0.9948, 0.9923],
    "lr_auc": [1.0000, 0.9976, 1.0000, 1.0000, 0.9999],

    "knn_accuracy": [1.0000, 0.8674, 1.0000, 0.9356, 0.8222],
    "knn_macro_f1": [1.0000, 0.6935, 1.0000, 0.9355, 0.8214],
    "knn_auc": [1.0000, 0.8827, 1.0000, 0.9750, 0.8766],
}

df = pd.DataFrame(data)


def plot_metric(metric_name: str, lr_col: str, knn_col: str, filename: str):
    x = np.arange(len(df))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 6))

    lr_color = "#7C3AED"   # purple
    knn_color = "#EC4899"  # pink

    ax.bar(
        x - width / 2,
        df[lr_col],
        width,
        label="Logistic Regression",
        color=lr_color,
    )

    ax.bar(
        x + width / 2,
        df[knn_col],
        width,
        label="KNN",
        color=knn_color,
    )

    ax.set_title(
        f"LR vs KNN per Uncertainty Subcategory ({metric_name})",
        fontsize=16,
        pad=14,
    )

    ax.set_xlabel("Uncertainty Subcategory", fontsize=13)
    ax.set_ylabel(metric_name, fontsize=13)

    ax.set_xticks(x)
    ax.set_xticklabels(df["subcategory"], fontsize=11)

    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    ax.legend(fontsize=11)

    for i, value in enumerate(df[lr_col]):
        ax.text(
            i - width / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            fontsize=9,
        )

    for i, value in enumerate(df[knn_col]):
        ax.text(
            i + width / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            fontsize=9,
        )

    plt.tight_layout()

    out_path = OUT_DIR / filename
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved → {out_path}")


plot_metric(
    metric_name="Accuracy",
    lr_col="lr_accuracy",
    knn_col="knn_accuracy",
    filename="lr_vs_knn_accuracy_per_subcategory.png",
)

plot_metric(
    metric_name="Macro F1",
    lr_col="lr_macro_f1",
    knn_col="knn_macro_f1",
    filename="lr_vs_knn_macro_f1_per_subcategory.png",
)

plot_metric(
    metric_name="AUC",
    lr_col="lr_auc",
    knn_col="knn_auc",
    filename="lr_vs_knn_auc_per_subcategory.png",
)



metrics = [
    ("Accuracy", "lr_accuracy", "knn_accuracy"),
    ("Macro F1", "lr_macro_f1", "knn_macro_f1"),
    ("AUC", "lr_auc", "knn_auc"),
]

x = np.arange(len(df))
width = 0.36

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

lr_color = "#7C3AED"
knn_color = "#EC4899"

for ax, (metric_name, lr_col, knn_col) in zip(axes, metrics):
    ax.bar(
        x - width / 2,
        df[lr_col],
        width,
        label="Logistic Regression",
        color=lr_color,
    )

    ax.bar(
        x + width / 2,
        df[knn_col],
        width,
        label="KNN",
        color=knn_color,
    )

    ax.set_title(metric_name, fontsize=15, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df["subcategory"], fontsize=10, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    for i, value in enumerate(df[lr_col]):
        ax.text(
            i - width / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            fontsize=8,
        )

    for i, value in enumerate(df[knn_col]):
        ax.text(
            i + width / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            fontsize=8,
        )

axes[0].set_ylabel("Score", fontsize=13)
axes[1].set_xlabel("Uncertainty Subcategory", fontsize=13)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.97),
    ncol=2,
    fontsize=12,
    frameon=True,
)

fig.suptitle(
    "Logistic Regression vs KNN",
    fontsize=18,
    y=1.05,
)

plt.tight_layout(rect=[0, 0, 1, 0.90])

combined_path = OUT_DIR / "lr_vs_knn_per_subcategory_combined.png"
plt.savefig(combined_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Saved → {combined_path}")