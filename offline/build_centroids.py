"""
Build centroids per intent from labeled emails.

Run:
    python -m offline.build_centroids
"""

import os
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"      # ← THIS IS THE KEY ONE ON MAC
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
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


def load_labeled():
    with open(LABELED, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def build_centroids():
    model = SentenceTransformer("all-MiniLM-L6-v2", device="mps")
    by_intent = defaultdict(list)

    for email in load_labeled():
        intent = email["intent"]
        text = (email.get("subject", "") + " " + email.get("body", "")).strip()
        vec = model.encode(text, normalize_embeddings=True, num_workers=8)
        by_intent[intent].append(vec)

    centroids = {}
    for intent, vecs in by_intent.items():
        arr = np.vstack(vecs)
        cen = arr.mean(axis=0)
        norm = np.linalg.norm(cen)
        if norm > 0:
            cen = cen / norm
        centroids[intent] = cen.tolist()

    with open(CENTROIDS, "w", encoding="utf-8") as f:
        json.dump(centroids, f, indent=2)

    print("Centroids saved to", CENTROIDS)


if __name__ == "__main__":
    build_centroids()