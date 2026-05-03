from pathlib import Path
import pandas as pd


RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_FILE = OUT_DIR / "prompts_clean.csv"

FILES = {
    "certain": "base_prompts.csv",
    "adversarial_nonsense": "adversarial_nonsense_variants.csv",
    "corrupted": "corrupted_variants.csv",
    "gibberish": "gibberish_variants.csv",
    "nonword": "nonword_variants.csv",
    "word_salad": "word_salad_variants.csv",
}

dfs = []

for category, filename in FILES.items():
    path = RAW_DIR / filename
    df = pd.read_csv(path)

    df["prompt_text"] = df["prompt_text"].astype(str).fillna("").str.strip()
    df = df[df["prompt_text"] != ""].copy()

    df["category"] = category
    df["subcategory"] = category
    df["binary_label"] = 0 if category == "certain" else 1
    df["source_file"] = filename

    # Keep original prompt_id if it exists
    if "prompt_id" not in df.columns:
        df["prompt_id"] = None

    # Add metadata columns if missing
    for col in ["base_prompt_id", "source_prompt_text"]:
        if col not in df.columns:
            df[col] = None

    dfs.append(
        df[
            [
                "prompt_id",
                "prompt_text",
                "category",
                "subcategory",
                "binary_label",
                "base_prompt_id",
                "source_prompt_text",
                "source_file",
            ]
        ]
    )

out = pd.concat(dfs, ignore_index=True)

# If any prompt_id is missing, create one
missing_id = out["prompt_id"].isna() | (out["prompt_id"].astype(str).str.strip() == "")
out.loc[missing_id, "prompt_id"] = [
    f"id_{i:05d}" for i in range(missing_id.sum())
]

out = out.reset_index(drop=True)

OUT_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_FILE, index=False)

print(f"Saved {len(out)} rows to {OUT_FILE}")
print("Columns:")
print(out.columns.tolist())