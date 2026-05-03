"""
preprocessing.py
----------------
Loads all CSV files, unifies them into a single DataFrame with:
  - binary_label  : 0 = certain, 1 = uncertain
  - subcategory   : fine-grained uncertain type (or "certain")
"""

from __future__ import annotations

import pandas as pd

from config import CSV_FILES, SUBCATEGORY_LABELS


_KEEP_COLS = {
    "certain":              ["prompt_id", "prompt_text", "category", "template_type"],
    "nonword":              ["prompt_id", "prompt_text", "category", "subcategory", "template_type"],
    "corrupted":            ["prompt_id", "prompt_text", "category", "subcategory", "template_type"],
    "gibberish":            ["prompt_id", "prompt_text", "category", "subcategory", "template_type"],
    "adversarial_nonsense": ["prompt_id", "prompt_text", "category", "subcategory", "template_type"],
    "word_salad":           ["prompt_id", "prompt_text", "category", "subcategory", "template_type"],
}


def _load_one(name: str) -> pd.DataFrame:
    path = CSV_FILES[name]
    df = pd.read_csv(path)

    cols = [c for c in _KEEP_COLS[name] if c in df.columns]
    df = df[cols].copy()

    # Certain dataset has no subcategory column
    if "subcategory" not in df.columns:
        df["subcategory"] = "certain"

    # Normalise subcategory names via the mapping in config
    df["subcategory"] = df["subcategory"].map(
        lambda s: SUBCATEGORY_LABELS.get(s, s)
    )

    return df


def load_all() -> pd.DataFrame:
    """Return a unified DataFrame with all prompts from all sources."""
    parts = [_load_one(name) for name in CSV_FILES]
    df = pd.concat(parts, ignore_index=True)

    # 0 = certain, 1 = uncertain
    df["binary_label"] = (df["category"] != "certain").astype(int)

    df = df.dropna(subset=["prompt_text"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["prompt_text"]).reset_index(drop=True)

    return df


def summary(df: pd.DataFrame) -> None:
    """Print a quick breakdown of the dataset."""
    print(f"\nTotal prompts : {len(df):,}")
    print(f"\nBinary label distribution:")
    print(df["binary_label"].value_counts().rename({0: "certain", 1: "uncertain"}))
    print(f"\nSubcategory distribution:")
    print(df["subcategory"].value_counts())


if __name__ == "__main__":
    df = load_all()
    summary(df)