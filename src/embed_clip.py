"""
embed_clip_hf.py
----------------
Create CLIP text embeddings using Hugging Face transformers.

Input:
    data/processed/prompts_clean.csv

Required columns:
    prompt_id
    prompt_text
    category
    subcategory
    binary_label

Output:
    data/embeddings/clip_embeddings.parquet

Usage:
    python src/embed_clip_hf.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import CLIPTokenizer, CLIPModel


INPUT_FILE = Path("data/processed/prompts_clean.csv")
OUTPUT_FILE = Path("data/embeddings/clip_embeddings.parquet")

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 256
MAX_LENGTH = 77

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_prompts() -> pd.DataFrame:
    df = pd.read_csv(INPUT_FILE)

    required = [
        "prompt_id",
        "prompt_text",
        "category",
        "subcategory",
        "binary_label",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["prompt_text"] = df["prompt_text"].astype(str).fillna("").str.strip()
    df = df[df["prompt_text"] != ""].reset_index(drop=True)

    return df

@torch.no_grad()
def encode_texts(
    texts: list[str],
    model: CLIPModel,
    tokenizer: CLIPTokenizer,
) -> np.ndarray:

    all_embeddings = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding"):
        batch = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        pooled_output = outputs.pooler_output
        emb = model.text_projection(pooled_output)

        emb = emb / emb.norm(dim=-1, keepdim=True)

        all_embeddings.append(emb.cpu().numpy())

    return np.vstack(all_embeddings)

def save_embeddings(df: pd.DataFrame, embeddings: np.ndarray) -> None:
    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    emb_df = pd.DataFrame(embeddings, columns=emb_cols)

    metadata_cols = [
        c for c in [
            "prompt_id",
            "prompt_text",
            "category",
            "subcategory",
            "binary_label",
            "base_prompt_id",
            "source_prompt_text",
            "source_file",
        ]
        if c in df.columns
    ]

    out = pd.concat(
        [
            df[metadata_cols].reset_index(drop=True),
            emb_df,
        ],
        axis=1,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTPUT_FILE, index=False)


def main() -> None:
    print(f"Using device: {DEVICE}")
    print("Loading prompts...")

    df = load_prompts()
    texts = df["prompt_text"].tolist()

    print(f"{len(df):,} prompts loaded")

    print(f"Loading model: {MODEL_NAME}")
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    embeddings = encode_texts(texts, model, tokenizer)

    print("Saving parquet...")
    save_embeddings(df, embeddings)

    print(f"Done. Saved to {OUTPUT_FILE}")
    print(f"Embedding shape: {embeddings.shape}")


if __name__ == "__main__":
    main()