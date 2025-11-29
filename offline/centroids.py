"""
Build centroids per intent from labeled emails — Apple Silicon optimized.
"""

import os
# MUST be before any torch/sentence-transformers import!
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"      # Crucial on macOS
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Prevents tokenizer warnings/deadlocks
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LABELED = DATA_DIR / "labeled_emails.jsonl"
CENTROIDS = DATA_DIR / "centroids.json"


def build_centroids():
    print("Loading model on MPS (Metal GPU)...")
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

    # Warm-up once (important on MPS)
    model.encode("warmup", show_progress_bar=False)

    print("Loading and grouping emails by intent...")
    by_intent = defaultdict(list)   # intent → list of raw texts
    intent_to_texts = defaultdict(list)

    for email in open(LABELED, "r", encoding="utf-8"):
        email = json.loads(email.strip())
        intent = email["intent"]
        text = (email.get("subject", "") + " " + email.get("body", "")).strip()
        if text:
            intent_to_texts[intent].append(text)

    print(f"Found {len(intent_to_texts)} intents, encoding all texts in batches...")

    centroids = {}

    for intent, texts in intent_to_texts.items():
        print(f"  Encoding {len(texts)} emails for intent: {intent}")

        # THIS IS THE KEY: one big batched + multi-process call per intent
        embeddings = model.encode(
            texts,
            batch_size=64,                    # tune: 32–128 works great on M-series
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            # encode_multi_process=True,        # ← uses multiple processes safely
            # num_workers=os.cpu_count() or 8,  # usually 8–10 on M1/M2/M3/M4
        )

        centroid = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        centroids[intent] = centroid.tolist()

    # Save
    with open(CENTROIDS, "w", encoding="utf-8") as f:
        json.dump(centroids, f, indent=2)

    print(f"\nDone! {len(centroids)} centroids saved to {CENTROIDS}")


if __name__ == "__main__":
    build_centroids()