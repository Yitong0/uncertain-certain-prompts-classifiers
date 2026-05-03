from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

RAW_DIR = DATA_DIR / "raw"

EMBEDDINGS_DIR = DATA_DIR / "embeddings"
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "clip_embeddings.parquet"


RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)


CSV_FILES = {
    "certain":              RAW_DIR / "base_prompts.csv",
    "nonword":              RAW_DIR / "nonword_variants.csv",
    "corrupted":            RAW_DIR / "corrupted_variants.csv",
    "gibberish":            RAW_DIR / "gibberish_variants.csv",
    "adversarial_nonsense": RAW_DIR / "adversarial_nonsense_variants.csv",
    "word_salad":           RAW_DIR / "word_salad_variants.csv",
}

# clip
CLIP_MODEL = "ViT-B/32"          # change to ViT-L/14 for a larger model
CLIP_BATCH_SIZE = 256
CLIP_DEVICE = "cpu"              # "cuda" if GPU is available

# train text split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# model hyperparameters
LR_CONFIG = {
    "C": 1.0,
    "max_iter": 1000,
    "solver": "lbfgs",
}

KNN_CONFIG = {
    "n_neighbors": 5,
    "metric": "cosine",
    "weights": "uniform",
}

MLP_CONFIG = {
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "max_iter": 300,
    "early_stopping": True,
    "random_state": RANDOM_STATE,
}

DBSCAN_CONFIG = {
    "eps": 0.3,
    "min_samples": 5,
    "metric": "cosine",
    "algorithm": "brute",
}

# Maps each uncertain subcategory name to a consistent label used in reports
SUBCATEGORY_LABELS = {
    "non_word":                     "nonword",
    "corrupted_noisy":              "corrupted",
    "gibberish":                    "gibberish",
    "clear_factual_contradiction":  "adversarial_nonsense",
    "ambiguous_concept_contradiction": "adversarial_nonsense",
    "word_salad":                   "word_salad",
}