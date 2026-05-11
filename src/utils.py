"""
train/utils.py
--------------
Shared helpers used by all classifier scripts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score


import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EMBEDDINGS_FILE, TEST_SIZE, RANDOM_STATE, RESULTS_DIR



def load_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    """
    Returns
    -------
    X : np.ndarray, shape (N, emb_dim)
    meta : pd.DataFrame with columns [prompt_id, prompt_text, category,
                                       subcategory, binary_label]
    """
    df = pd.read_parquet(EMBEDDINGS_FILE)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    X = df[emb_cols].to_numpy(dtype=np.float32)
    meta = df.drop(columns=emb_cols).reset_index(drop=True)
    return X, meta


def split(
    X: np.ndarray,
    meta: pd.DataFrame,
    label_col: str = "binary_label",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test, meta_train, meta_test."""
    y = meta[label_col].to_numpy()
    idx = np.arange(len(X))

    idx_train, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    return (
        X[idx_train], X[idx_test],
        y[idx_train], y[idx_test],
        meta.iloc[idx_train].reset_index(drop=True),
        meta.iloc[idx_test].reset_index(drop=True),
    )

def print_report(report: dict, model_name: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {model_name}")
    print("=" * 60)

    overall = report["overall"]
    print(f"  Overall accuracy : {overall['accuracy']:.4f}")
    print(f"  Macro F1         : {overall['macro_f1']:.4f}")
    print(f"  F1 certain       : {overall['f1_certain']:.4f}")
    print(f"  F1 uncertain     : {overall['f1_uncertain']:.4f}")

    if overall["auc"] is not None:
        print(f"  AUC              : {overall['auc']:.4f}")
    else:
        print("  AUC              : not available")

    print("\n  Confusion matrix:")
    print("                 predicted certain   predicted uncertain")
    cm = overall["confusion_matrix"]
    print(f"  true certain          {cm[0][0]:5d}              {cm[0][1]:5d}")
    print(f"  true uncertain        {cm[1][0]:5d}              {cm[1][1]:5d}")

    print("\n  Per-subcategory accuracy:")
    for subcat, values in report["per_subcategory"].items():
        print(
            f"    {subcat:35s} "
            f"acc={values['accuracy']:.3f}  "
            f"errors={values['errors']:3d}/{values['n']}"
        )


def subcategory_report(y_test, y_pred, meta_test, y_score=None) -> dict:
    class_report = classification_report(
        y_test,
        y_pred,
        target_names=["certain", "uncertain"],
        output_dict=True,
        zero_division=0,
    )

    if y_score is not None and len(np.unique(y_test)) == 2:
        auc = float(roc_auc_score(y_test, y_score))
    else:
        auc = None

    report = {}

    report["overall"] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "f1_certain": float(class_report["certain"]["f1-score"]),
        "f1_uncertain": float(class_report["uncertain"]["f1-score"]),
        "auc": auc,
        "classification_report": class_report,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    subcat_results = {}

    for subcat in sorted(meta_test["subcategory"].unique()):
        mask = meta_test["subcategory"] == subcat

        y_true_sub = y_test[mask]
        y_pred_sub = y_pred[mask]

        n = len(y_true_sub)
        correct = int(np.sum(y_true_sub == y_pred_sub))
        errors = int(n - correct)

        subcat_results[subcat] = {
            "n": int(n),
            "accuracy": float(correct / n) if n > 0 else None,
            "correct": correct,
            "errors": errors,
        }

    report["per_subcategory"] = subcat_results

    return report

def save_report(report: dict, model_name: str) -> None:
    out_path = RESULTS_DIR / f"{model_name}_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved → {out_path}")