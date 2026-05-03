"""
train/logistic_regression.py
-----------------------------
Logistic Regression on frozen CLIP embeddings.

Usage:
    python -m train.logistic_regression
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from config import LR_CONFIG, RANDOM_STATE
from utils import load_embeddings, split, subcategory_report, print_report, save_report

MODEL_NAME = "logistic_regression"


def run() -> dict:
    X, meta = load_embeddings()
    X_train, X_test, y_train, y_test, _, meta_test = split(X, meta)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            **LR_CONFIG,
            random_state=RANDOM_STATE,
        )),
    ])

    print(f"Training Logistic Regression …")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    report = subcategory_report(y_test, y_pred, meta_test)
    print_report(report, MODEL_NAME)
    save_report(report, MODEL_NAME)
    return report


if __name__ == "__main__":
    run()