"""
train/logistic_regression_cross_subcategory.py
-------------------------------------------------------------
Train Logistic Regression on:
    certain vs ONE uncertain subcategory

Then test on:
    certain vs EACH uncertain subcategory

Usage:
    python src/train/logistic_regression_cross_subcategory_generalization.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import RANDOM_STATE, TEST_SIZE, RESULTS_DIR, LR_CONFIG
from utils import load_embeddings, subcategory_report


MODEL_NAME = "logistic_regression_cross_subcategory_generalization"

UNCERTAIN_SUBCATEGORIES = [
    "adversarial_nonsense",
    "corrupted",
    "gibberish",
    "nonword",
    "word_salad",
]


def make_subset(X, meta, uncertain_subcategory: str):
    mask = (meta["subcategory"] == "certain") | (
        meta["subcategory"] == uncertain_subcategory
    )

    X_sub = X[mask.to_numpy()]
    meta_sub = meta[mask].reset_index(drop=True)

    y_sub = np.where(meta_sub["subcategory"] == "certain", 0, 1)

    meta_sub = meta_sub.copy()
    meta_sub["binary_label"] = y_sub

    return X_sub, y_sub, meta_sub


def split_subset(X_sub, y_sub, meta_sub):
    idx = np.arange(len(X_sub))

    idx_train, idx_test = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_sub,
    )

    return (
        X_sub[idx_train],
        X_sub[idx_test],
        y_sub[idx_train],
        y_sub[idx_test],
        meta_sub.iloc[idx_train].reset_index(drop=True),
        meta_sub.iloc[idx_test].reset_index(drop=True),
    )


def print_cross_result(train_subcat: str, test_subcat: str, report: dict) -> None:
    overall = report["overall"]
    cm = overall["confusion_matrix"]

    print("\n" + "=" * 80)
    print(f"Train on: certain vs {train_subcat}")
    print(f"Test on : certain vs {test_subcat}")
    print("=" * 80)

    print(f"Accuracy      : {overall['accuracy']:.4f}")
    print(f"Macro F1      : {overall['macro_f1']:.4f}")
    print(f"F1 certain    : {overall['f1_certain']:.4f}")
    print(f"F1 uncertain  : {overall['f1_uncertain']:.4f}")

    if overall["auc"] is not None:
        print(f"AUC           : {overall['auc']:.4f}")
    else:
        print("AUC           : not available")

    print("\nConfusion matrix:")
    print("                 predicted certain   predicted uncertain")
    print(f"true certain           {cm[0][0]:5d}              {cm[0][1]:5d}")
    print(f"true uncertain         {cm[1][0]:5d}              {cm[1][1]:5d}")

    print("\nPer-subcategory accuracy:")
    for subcat, values in report["per_subcategory"].items():
        print(
            f"  {subcat:35s} "
            f"acc={values['accuracy']:.3f}  "
            f"errors={values['errors']:3d}/{values['n']}"
        )


def make_model():
    return Pipeline(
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


def run() -> dict:
    X, meta = load_embeddings()

    all_results = {}

    for train_subcat in UNCERTAIN_SUBCATEGORIES:
        print("\n" + "#" * 90)
        print(f"TRAINING MODEL ON: certain vs {train_subcat}")
        print("#" * 90)

        X_train_full, y_train_full, meta_train_full = make_subset(
            X,
            meta,
            train_subcat,
        )

        X_train, X_train_test, y_train, y_train_test, _, meta_train_test = split_subset(
            X_train_full,
            y_train_full,
            meta_train_full,
        )

        clf = make_model()
        clf.fit(X_train, y_train)

        all_results[train_subcat] = {}

        # Test on same subcategory holdout
        y_pred_same = clf.predict(X_train_test)
        y_score_same = clf.predict_proba(X_train_test)[:, 1]

        same_report = subcategory_report(
            y_train_test,
            y_pred_same,
            meta_train_test,
            y_score=y_score_same,
        )

        all_results[train_subcat][train_subcat] = same_report
        print_cross_result(train_subcat, train_subcat, same_report)

        # Test on every other subcategory
        for test_subcat in UNCERTAIN_SUBCATEGORIES:
            if test_subcat == train_subcat:
                continue

            X_test_full, y_test_full, meta_test_full = make_subset(
                X,
                meta,
                test_subcat,
            )

            _, X_test, _, y_test, _, meta_test = split_subset(
                X_test_full,
                y_test_full,
                meta_test_full,
            )

            y_pred = clf.predict(X_test)
            y_score = clf.predict_proba(X_test)[:, 1]

            report = subcategory_report(
                y_test,
                y_pred,
                meta_test,
                y_score=y_score,
            )

            all_results[train_subcat][test_subcat] = report
            print_cross_result(train_subcat, test_subcat, report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULTS_DIR / f"{MODEL_NAME}.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved full report → {json_path}")

    rows = []

    for train_subcat, test_dict in all_results.items():
        for test_subcat, report in test_dict.items():
            overall = report["overall"]

            rows.append(
                {
                    "train_uncertain_subcategory": train_subcat,
                    "test_uncertain_subcategory": test_subcat,
                    "accuracy": overall["accuracy"],
                    "macro_f1": overall["macro_f1"],
                    "f1_certain": overall["f1_certain"],
                    "f1_uncertain": overall["f1_uncertain"],
                    "auc": overall["auc"],
                }
            )

    df_summary = pd.DataFrame(rows)

    csv_path = RESULTS_DIR / f"{MODEL_NAME}_summary.csv"
    df_summary.to_csv(csv_path, index=False)

    print(f"Saved summary CSV → {csv_path}")

    print("\nSummary matrix: Macro F1")
    matrix = df_summary.pivot(
        index="train_uncertain_subcategory",
        columns="test_uncertain_subcategory",
        values="macro_f1",
    )
    print(matrix.round(4).to_string())

    print("\nSummary matrix: AUC")
    auc_matrix = df_summary.pivot(
        index="train_uncertain_subcategory",
        columns="test_uncertain_subcategory",
        values="auc",
    )
    print(auc_matrix.round(4).to_string())

    return all_results


if __name__ == "__main__":
    run()