Goal:
Can classifiers distinguish certain from uncertain prompts using only CLIP text embeddings?

Models:
- Logistic Regression
- KNN
- MLP
- DBSCAN

Input:
Prompt text + category labels

Features:
Frozen CLIP text embeddings

Main evaluation:
Binary classification: certain vs uncertain

Extra evaluation:
Performance per uncertain subcategory:
- corrupted/noisy
- non-word
- word salad
- gibberish
- adversarial nonsense