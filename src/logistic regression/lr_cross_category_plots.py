"""
lr_cross_category_plots.py
-------------------------------------
Create heatmaps for Logistic Regression cross-subcategory
generalization experiments.

Plots:
1. Accuracy
2. Macro F1
3. AUC

Usage:
    python lr_cross_category_plots.py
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
    [1.0000, 0.2511, 1.0000, 0.5799, 0.5000],
    [0.9956, 0.9877, 0.9974, 0.9974, 0.9124],
    [0.8553, 0.1958, 1.0000, 0.5593, 0.5000],
    [0.9868, 0.8665, 1.0000, 0.9948, 0.6082],
    [0.9561, 0.5891, 1.0000, 0.7861, 0.9923],
])

macro_f1 = np.array([
    [1.0000, 0.2450, 1.0000, 0.4899, 0.3333],
    [0.9915, 0.9788, 0.9974, 0.9974, 0.9118],
    [0.4894, 0.1785, 1.0000, 0.4530, 0.3333],
    [0.9731, 0.8155, 1.0000, 0.9948, 0.5372],
    [0.9012, 0.5621, 1.0000, 0.7758, 0.9923],
])

auc = np.array([
    [1.0000, 0.8791, 1.0000, 0.9162, 0.7813],
    [1.0000, 0.9976, 1.0000, 1.0000, 0.9782],
    [0.9874, 0.9297, 1.0000, 0.9810, 0.8833],
    [0.9953, 0.9874, 1.0000, 1.0000, 0.9183],
    [0.9986, 0.9265, 1.0000, 0.9629, 0.9999],
])

OUT_DIR = Path("results/lr_cross_subcategory/plots")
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
    "Logistic Regression Cross-Subcategory Generalization (Accuracy)",
    cmap="Purples",
    filename="lr_cross_accuracy.png",
)

make_heatmap(
    macro_f1,
    "Logistic Regression Cross-Subcategory Generalization (Macro F1)",
    cmap="Blues",
    filename="lr_cross_macro_f1.png",
)

make_heatmap(
    auc,
    "Logistic Regression Cross-Subcategory Generalization (AUC)",
    cmap="RdPu",
    filename="lr_cross_auc.png",
)