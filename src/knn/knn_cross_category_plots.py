"""
knn_cross_category_plots.py
---------------------------------------
Create heatmap matrices for:
1. Accuracy
2. Macro F1
3. AUC

Usage:
    python knn_cross_category_plots.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


labels = [
    "Adversarial\nNonsense",
    "Corrupted",
    "Gibberish",
    "Nonword",
    "Word\nSalad",
]

accuracy = np.array([
    [1.0000, 0.2169, 1.0000, 0.5490, 0.5077],
    [0.4342, 0.8674, 0.6675, 0.6675, 0.6289],
    [0.9868, 0.2406, 1.0000, 0.5773, 0.5103],
    [0.9474, 0.7217, 0.9768, 0.9356, 0.5541],
    [0.8816, 0.4706, 0.9124, 0.5928, 0.8222],
])

macro_f1 = np.array([
    [1.0000, 0.2047, 1.0000, 0.4338, 0.3503],
    [0.4236, 0.6935, 0.6262, 0.6262, 0.5938],
    [0.9731, 0.2329, 1.0000, 0.4854, 0.3558],
    [0.9032, 0.6697, 0.9768, 0.9355, 0.4695],
    [0.8048, 0.4551, 0.9123, 0.5543, 0.8214],
])

auc = np.array([
    [1.0000, 0.5675, 1.0000, 0.5750, 0.5155],
    [0.9347, 0.8827, 0.9485, 0.9432, 0.6874],
    [0.9853, 0.5661, 1.0000, 0.6031, 0.5180],
    [0.9851, 0.9014, 1.0000, 0.9750, 0.6660],
    [0.9306, 0.6901, 0.9554, 0.6223, 0.8766],
])

OUT_DIR = Path("results/knn_cross_subcategory/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_heatmap(matrix, title, cmap, filename):
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))

    ax.set_xticklabels(labels, fontsize=13)
    ax.set_yticklabels(labels, fontsize=13)

    plt.setp(
        ax.get_xticklabels(),
        rotation=20,
        ha="right",
        rotation_mode="anchor",
    )

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text_color = "white" if value > 0.72 else "black"

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=13,
                fontweight="bold",
            )

    ax.set_title(
        title,
        fontsize=22,
        pad=28,
    )

    ax.set_xlabel(
        "Test Uncertainty Subcategory",
        fontsize=16,
        labelpad=18,
    )

    ax.set_ylabel(
        "Train Uncertainty Subcategory",
        fontsize=16,
        labelpad=18,
    )

    cbar = fig.colorbar(im)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label("Score", fontsize=15)

    plt.tight_layout()

    out_path = OUT_DIR / filename

    plt.savefig(
        out_path,
        dpi=320,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved → {out_path}")


make_heatmap(
    accuracy,
    "KNN Cross-Subcategory Generalization (Accuracy)",
    cmap="Purples",
    filename="knn_cross_accuracy.png",
)

make_heatmap(
    macro_f1,
    "KNN Cross-Subcategory Generalization (Macro F1)",
    cmap="Blues",
    filename="knn_cross_macro_f1.png",
)

make_heatmap(
    auc,
    "KNN Cross-Subcategory Generalization (AUC)",
    cmap="RdPu",
    filename="knn_cross_auc.png",
)