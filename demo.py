from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

from transformers import CLIPTokenizer, CLIPModel
from diffusers import DPMSolverMultistepScheduler

# streamlit config

st.set_page_config(
    page_title="CLIP Prompt Uncertainty Demo",
    layout="wide",
)

# config

EMBEDDINGS_FILE = Path("data/embeddings/clip_embeddings.parquet")
MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH = 77

EXAMPLES = {
    "Certain": "a photo of a red bicycle in the rain",
    "Corrupted": "a phoot of a red bicyle in teh rain",
    "Word Salad": "rain bicycle red photo in",
    "Nonword": "a photo of a flarnok bicycle in the rain",
    "Gibberish": "flarnok zibble kren tulv",
    "Adversarial Nonsense": "a transparent shadow holding a silent explosion",
}

DISPLAY_NAMES = {
    "certain": "Certain",
    "uncertain": "Uncertain",
    "adversarial_nonsense": "Adversarial Nonsense",
    "corrupted": "Corrupted",
    "gibberish": "Gibberish",
    "nonword": "Nonword",
    "word_salad": "Word Salad",
}


def pretty_label(value: str) -> str:
    value = str(value)
    return DISPLAY_NAMES.get(value, value.replace("_", " ").title())


# load data

@st.cache_data
def load_embeddings():
    df = pd.read_parquet(EMBEDDINGS_FILE)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]

    X = df[emb_cols].to_numpy(dtype=np.float32)

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    X = X / norms

    meta = df.drop(columns=emb_cols).reset_index(drop=True)

    return X, meta


# load clip

@st.cache_resource
def load_clip():
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def encode_prompt(prompt: str, tokenizer, model) -> np.ndarray:
    inputs = tokenizer(
        [prompt],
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

    return emb.cpu().numpy()[0]


# train demo classifiers

@st.cache_resource
def train_classifiers(X, meta):
    y_binary = meta["binary_label"].to_numpy()

    binary_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    binary_clf.fit(X, y_binary)

    uncertain_mask = meta["category"] != "certain"

    X_uncertain = X[uncertain_mask]
    y_subcategory = meta.loc[uncertain_mask, "subcategory"].to_numpy()

    subcategory_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    subcategory_clf.fit(X_uncertain, y_subcategory)

    return binary_clf, subcategory_clf


# nearest prompts

def get_nearest_prompts(prompt_emb, X, meta, k=5):
    sims = cosine_similarity(prompt_emb.reshape(1, -1), X)[0]
    top_idx = np.argsort(sims)[::-1][:k]

    out = meta.iloc[top_idx].copy()
    out["cosine_similarity"] = sims[top_idx]

    cols = [
        "prompt_text",
        "category",
        "subcategory",
        "cosine_similarity",
    ]

    cols = [c for c in cols if c in out.columns]
    out = out[cols]

    if "category" in out.columns:
        out["category"] = out["category"].apply(pretty_label)

    if "subcategory" in out.columns:
        out["subcategory"] = out["subcategory"].apply(pretty_label)

    out = out.rename(
        columns={
            "prompt_text": "Prompt",
            "category": "Category",
            "subcategory": "Subcategory",
            "cosine_similarity": "Cosine Similarity",
        }
    )

    if "Cosine Similarity" in out.columns:
        out["Cosine Similarity"] = out["Cosine Similarity"].round(4)

    return out


# image generation

@st.cache_resource
def load_image_generator():
    try:
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

        if torch.backends.mps.is_available():
            device = "mps"
            dtype = torch.float32
        elif torch.cuda.is_available():
            device = "cuda"
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config
        )

        pipe = pipe.to(device)

        if device == "mps":
            pipe.enable_attention_slicing()

        return pipe, device

    except Exception as e:
        st.error(f"Image generator could not be loaded: {e}")
        return None, None


def generate_image(prompt: str):
    pipe, device = load_image_generator()

    if pipe is None:
        return None

    try:
        image = pipe(
            prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
        ).images[0]

        return image

    except Exception as e:
        st.error(f"Image generation failed: {e}")
        return None


# app title

st.title("CLIP Prompt Uncertainty Demo")

st.markdown(
    """
This demo shows how a prompt is encoded by **CLIP**, classified as **Certain** or **Uncertain**, and optionally used to generate an image.
"""
)


# initialize model a

X, meta = load_embeddings()
tokenizer, clip_model = load_clip()
binary_clf, subcategory_clf = train_classifiers(X, meta)


# sidebar input

st.sidebar.header("Prompt Input")

example_choice = st.sidebar.selectbox(
    "Choose example prompt",
    list(EXAMPLES.keys()),
)

default_prompt = EXAMPLES[example_choice]

prompt = st.sidebar.text_area(
    "Enter prompt",
    value=default_prompt,
    height=120,
)

generate = st.sidebar.checkbox("Generate image", value=False)

run_button = st.sidebar.button("Run demo")


# run the demo

if run_button:
    prompt_emb = encode_prompt(prompt, tokenizer, clip_model)

    binary_pred = binary_clf.predict(prompt_emb.reshape(1, -1))[0]
    binary_prob = binary_clf.predict_proba(prompt_emb.reshape(1, -1))[0]

    prob_certain = binary_prob[0]
    prob_uncertain = binary_prob[1]

    label = "Uncertain" if binary_pred == 1 else "Certain"

    if binary_pred == 1:
        subcategory_pred = subcategory_clf.predict(prompt_emb.reshape(1, -1))[0]
        subcategory_probs = subcategory_clf.predict_proba(
            prompt_emb.reshape(1, -1)
        )[0]
        subcategory_classes = subcategory_clf.named_steps["clf"].classes_

        sub_df = pd.DataFrame(
            {
                "Subcategory": [pretty_label(c) for c in subcategory_classes],
                "Probability": subcategory_probs,
            }
        ).sort_values("Probability", ascending=False)

        sub_df["Probability"] = sub_df["Probability"].round(4)

    else:
        subcategory_pred = "N/A"
        sub_df = None

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Classifier Output")

        st.metric("Prediction", label)
        st.metric("Probability: Certain", f"{prob_certain:.3f}")
        st.metric("Probability: Uncertain", f"{prob_uncertain:.3f}")

        if binary_pred == 1:
            st.metric("Predicted Subcategory", pretty_label(subcategory_pred))

            st.write("Subcategory Probabilities")
            st.dataframe(sub_df, use_container_width=True, hide_index=True)

        st.subheader("Nearest Prompts in Dataset")

        neighbours = get_nearest_prompts(prompt_emb, X, meta, k=5)
        st.dataframe(neighbours, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Generated Image")

        if generate:
            with st.spinner("Generating image..."):
                image = generate_image(prompt)

            if image is not None:
                st.image(image, caption=prompt, use_container_width=True)
            else:
                st.info("Image generation unavailable in this environment.")
        else:
            st.info("Enable 'Generate image' in the sidebar to generate an image.")

    st.subheader("Interpretation")

    st.markdown(
        f"""
The prompt is embedded using the frozen CLIP text encoder and normalized before classification.

- The binary classifier predicts: **{label}**
- The uncertainty score is: **{prob_uncertain:.3f}**
- If the prompt is predicted as uncertain, the demo also estimates the closest uncertainty subtype.

This lets you compare whether prompts that are geometrically classified as uncertain also produce visibly different or less stable generated images.
"""
    )

else:
    st.info("Choose a prompt and click **Run demo**.")