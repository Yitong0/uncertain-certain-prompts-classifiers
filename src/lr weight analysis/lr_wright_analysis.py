"""
lr_weight_analysis.py
---------------------
Analyze Logistic Regression weights over CLIP embedding dimensions.

Does:
1. Train LR on all embedding dimensions.
2. Save weight per CLIP dimension.
3. Plot histogram of LR weights.
4. Rank dimensions by absolute weight.
5. Retrain LR using only top-k dimensions.
6. Compare performance, including AUC.

Usage:
    python src/train/lr_weight_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from config import RANDOM_STATE, RESULTS_DIR, LR_CONFIG
from utils import load_embeddings, split


MODEL_NAME = "lr_weight_analysis"

TOP_K_VALUES = [5, 10, 20, 50, 100, 200]


def train_lr(X_train, y_train):
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    **LR_CONFIG,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    pipe.fit(X_train, y_train)
    return pipe


def evaluate(pipe, X_test, y_test):
    y_pred = pipe.predict(X_test)

    # Probability of class 1 = uncertain
    y_score = pipe.predict_proba(X_test)[:, 1]

    class_report = classification_report(
        y_test,
        y_pred,
        target_names=["certain", "uncertain"],
        output_dict=True,
        zero_division=0,
    )

    auc = None
    if len(np.unique(y_test)) == 2:
        auc = float(roc_auc_score(y_test, y_score))

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "f1_certain": float(class_report["certain"]["f1-score"]),
        "f1_uncertain": float(class_report["uncertain"]["f1-score"]),
        "auc": auc,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def get_lr_weights(pipe) -> np.ndarray:
    clf = pipe.named_steps["clf"]

    # Binary LR has shape (1, n_features)
    weights = clf.coef_[0]

    return weights


def plot_weight_histogram(weights: np.ndarray, out_dir: Path):
    plt.figure(figsize=(9, 6))
    plt.hist(weights, bins=60, alpha=0.85)
    plt.axvline(0, linestyle="--", linewidth=1)

    plt.xlabel("Logistic regression weight")
    plt.ylabel("Number of embedding dimensions")
    plt.title("Histogram of LR weights over CLIP embedding dimensions")

    plt.tight_layout()
    out_path = out_dir / "lr_weight_histogram.png"
    plt.savefig(out_path, dpi=220)
    plt.close()

    print(f"Saved histogram → {out_path}")


def plot_absolute_weight_histogram(weights: np.ndarray, out_dir: Path):
    abs_weights = np.abs(weights)

    plt.figure(figsize=(9, 6))
    plt.hist(abs_weights, bins=60, alpha=0.85)

    plt.xlabel("Absolute LR weight")
    plt.ylabel("Number of embedding dimensions")
    plt.title("Histogram of absolute LR weights")

    plt.tight_layout()
    out_path = out_dir / "lr_absolute_weight_histogram.png"
    plt.savefig(out_path, dpi=220)
    plt.close()

    print(f"Saved absolute histogram → {out_path}")


def save_weight_table(weights: np.ndarray, out_dir: Path) -> pd.DataFrame:
    df_weights = pd.DataFrame(
        {
            "dimension": np.arange(len(weights)),
            "weight": weights,
            "abs_weight": np.abs(weights),
        }
    )

    df_weights = df_weights.sort_values("abs_weight", ascending=False)

    out_path = out_dir / "lr_dimension_weights.csv"
    df_weights.to_csv(out_path, index=False)

    print(f"Saved weights table → {out_path}")

    return df_weights


def run_top_k_experiments(
    X_train,
    X_test,
    y_train,
    y_test,
    ranked_dims: np.ndarray,
) -> list[dict]:

    results = []

    for k in TOP_K_VALUES:
        selected_dims = ranked_dims[:k]

        X_train_k = X_train[:, selected_dims]
        X_test_k = X_test[:, selected_dims]

        pipe_k = train_lr(X_train_k, y_train)
        result = evaluate(pipe_k, X_test_k, y_test)

        result["top_k_dimensions"] = int(k)
        result["selected_dimensions"] = selected_dims.tolist()

        results.append(result)

        print("\n" + "=" * 60)
        print(f"Top-{k} dimensions only")
        print("=" * 60)
        print(f"Accuracy    : {result['accuracy']:.4f}")
        print(f"Macro F1    : {result['macro_f1']:.4f}")
        print(f"F1 certain  : {result['f1_certain']:.4f}")
        print(f"F1 uncertain: {result['f1_uncertain']:.4f}")

        if result["auc"] is not None:
            print(f"AUC         : {result['auc']:.4f}")
        else:
            print("AUC         : not available")

    return results


def main():
    out_dir = RESULTS_DIR / MODEL_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    X, meta = load_embeddings()
    X_train, X_test, y_train, y_test, _, _ = split(X, meta)

    print("Training full Logistic Regression model...")
    full_pipe = train_lr(X_train, y_train)
    full_result = evaluate(full_pipe, X_test, y_test)

    print("\n" + "=" * 60)
    print("Full model")
    print("=" * 60)
    print(f"Accuracy    : {full_result['accuracy']:.4f}")
    print(f"Macro F1    : {full_result['macro_f1']:.4f}")
    print(f"F1 certain  : {full_result['f1_certain']:.4f}")
    print(f"F1 uncertain: {full_result['f1_uncertain']:.4f}")

    if full_result["auc"] is not None:
        print(f"AUC         : {full_result['auc']:.4f}")
    else:
        print("AUC         : not available")

    weights = get_lr_weights(full_pipe)

    plot_weight_histogram(weights, out_dir)
    plot_absolute_weight_histogram(weights, out_dir)

    df_weights = save_weight_table(weights, out_dir)

    ranked_dims = df_weights["dimension"].to_numpy()

    top_k_results = run_top_k_experiments(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ranked_dims=ranked_dims,
    )

    all_results = {
        "full_model": full_result,
        "top_k_results": top_k_results,
        "note": (
            "Weights correspond to CLIP embedding dimensions, not necessarily individual CLIP neurons."
        ),
    }

    json_path = out_dir / "lr_weight_analysis_results.json"

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved results → {json_path}")

    summary_rows = []

    summary_rows.append(
        {
            "model": "full",
            "top_k": "all",
            "accuracy": full_result["accuracy"],
            "macro_f1": full_result["macro_f1"],
            "f1_certain": full_result["f1_certain"],
            "f1_uncertain": full_result["f1_uncertain"],
            "auc": full_result["auc"],
        }
    )

    for r in top_k_results:
        summary_rows.append(
            {
                "model": "top_k",
                "top_k": r["top_k_dimensions"],
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "f1_certain": r["f1_certain"],
                "f1_uncertain": r["f1_uncertain"],
                "auc": r["auc"],
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    csv_path = out_dir / "top_k_performance_summary.csv"
    df_summary.to_csv(csv_path, index=False)

    print(f"Saved summary CSV → {csv_path}")


if __name__ == "__main__":
    main()