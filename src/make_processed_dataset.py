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

    df["prompt_text"] = df["prompt_text"].astype(str).str.strip()
    df = df[df["prompt_text"] != ""]

    df["category"] = category
    df["subcategory"] = category

    df["binary_label"] = 0 if category == "certain" else 1

    dfs.append(df[["prompt_text", "category", "subcategory", "binary_label"]])

out = pd.concat(dfs, ignore_index=True)
out["prompt_id"] = [f"id_{i:05d}" for i in range(len(out))]

out = out[
    ["prompt_id", "prompt_text", "category", "subcategory", "binary_label"]
]

OUT_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_FILE, index=False)

print(f"Saved {len(out)} rows to {OUT_FILE}")