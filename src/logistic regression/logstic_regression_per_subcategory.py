"""
train/logistic_regression_per_subcategory.py
--------------------------------------------
Train one binary Logistic Regression classifier per uncertain subcategory:

certain vs adversarial_nonsense
certain vs corrupted
certain vs gibberish
certain vs nonword
certain vs word_salad

Usage:
    python src/train/logistic_regression_per_subcategory.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import RANDOM_STATE, TEST_SIZE, RESULTS_DIR, LR_CONFIG
from utils import load_embeddings


MODEL_NAME = "logistic_regression_per_subcategory"

UNCERTAIN_SUBCATEGORIES = [
    "adversarial_nonsense",
    "corrupted",
    "gibberish",
    "nonword",
    "word_salad",
]


def run_one_subcategory(X, meta, subcategory: str) -> dict:
    # Keep only certain + selected uncertain subclass
    mask = (meta["subcategory"] == "certain") | (
        meta["subcategory"] == subcategory
    )

    X_sub = X[mask.to_numpy()]
    meta_sub = meta[mask].reset_index(drop=True)

    # Labels:
    # 0 = certain
    # 1 = selected uncertain subclass
    y = np.where(meta_sub["subcategory"] == "certain", 0, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sub,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    **LR_CONFIG,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Probability/score for class 1 = selected uncertain subclass
    y_score = clf.predict_proba(X_test)[:, 1]

    class_names = ["certain", subcategory]

    clf_report = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred).tolist()

    auc = None
    if len(np.unique(y_test)) == 2:
        auc = float(roc_auc_score(y_test, y_score))

    result = {
        "subcategory": subcategory,
        "n_total": int(len(y)),
        "n_test": int(len(y_test)),
        "n_certain_test": int(np.sum(y_test == 0)),
        "n_uncertain_test": int(np.sum(y_test == 1)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "f1_certain": float(clf_report["certain"]["f1-score"]),
        "f1_uncertain_subcategory": float(
            clf_report[subcategory]["f1-score"]
        ),
        "auc": auc,
        "classification_report": clf_report,
        "confusion_matrix": cm,
    }

    return result


def print_result(result: dict) -> None:
    subcat = result["subcategory"]

    print("\n" + "=" * 72)
    print(f"  Logistic Regression: certain vs {subcat}")
    print("=" * 72)

    print(f"  Total samples       : {result['n_total']}")
    print(f"  Test samples        : {result['n_test']}")
    print(f"  Accuracy            : {result['accuracy']:.4f}")
    print(f"  Macro F1            : {result['macro_f1']:.4f}")
    print(f"  F1 certain          : {result['f1_certain']:.4f}")
    print(
        f"  F1 {subcat:17s}: "
        f"{result['f1_uncertain_subcategory']:.4f}"
    )

    if result["auc"] is not None:
        print(f"  AUC                 : {result['auc']:.4f}")
    else:
        print("  AUC                 : not available")

    cm = result["confusion_matrix"]

    print("\n  Confusion matrix:")
    print(f"                 predicted certain   predicted {subcat}")
    print(f"  true certain          {cm[0][0]:5d}              {cm[0][1]:5d}")
    print(f"  true {subcat:17s} {cm[1][0]:5d}              {cm[1][1]:5d}")


def run() -> dict:
    X, meta = load_embeddings()

    all_results = {}

    for subcategory in UNCERTAIN_SUBCATEGORIES:
        result = run_one_subcategory(X, meta, subcategory)
        all_results[subcategory] = result
        print_result(result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{MODEL_NAME}.json"

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved results → {out_path}")

    return all_results


if __name__ == "__main__":
    run()