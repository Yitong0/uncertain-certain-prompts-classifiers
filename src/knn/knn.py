"""
train/knn.py
------------
K-Nearest Neighbours classifier on frozen CLIP embeddings.
Uses cosine metric — appropriate since CLIP embeddings are L2-normalised.

Usage:
    python -m train.knn
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.neighbors import KNeighborsClassifier

from config import KNN_CONFIG
from utils import (
    load_embeddings,
    split,
    subcategory_report,
    print_report,
    save_report,
)

MODEL_NAME = "knn"


def run() -> dict:
    X, meta = load_embeddings()

    X_train, X_test, y_train, y_test, _, meta_test = split(X, meta)

    clf = KNeighborsClassifier(
        **KNN_CONFIG,
        n_jobs=-1,
    )

    print(
        f"Training KNN "
        f"(k={KNN_CONFIG['n_neighbors']}, "
        f"metric={KNN_CONFIG['metric']}) …"
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Probability of class 1 = uncertain
    y_score = clf.predict_proba(X_test)[:, 1]

    report = subcategory_report(
        y_test,
        y_pred,
        meta_test,
        y_score=y_score,
    )

    print_report(report, MODEL_NAME)
    save_report(report, MODEL_NAME)

    return report


if __name__ == "__main__":
    run()