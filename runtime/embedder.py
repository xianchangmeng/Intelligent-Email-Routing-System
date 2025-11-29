import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from typing import Dict, Any

import json
import numpy as np
from sentence_transformers import SentenceTransformer


class EmailEmbedder:
    def __init__(self, centroids_path: Path, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

        # load centroids
        with open(centroids_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # normalize centroids
        self.centroids: Dict[str, np.ndarray] = {}
        
        for k, v in raw.items():
            v = np.array(v, dtype="float32")
            n = np.linalg.norm(v)
            if n > 0:
                v = v / n
            self.centroids[k] = v

        # print("Loaded centroids:")
        # for name, vec in self.centroids.items():
        #     print(" -", name, "norm:", np.linalg.norm(vec), "  first 5:", vec[:5])

    def embed_preprocessed(self, prep: Dict[str, Any]) -> np.ndarray:
        text = (prep["subject"] + " " + prep["body"]).strip()

        # request normalized embedding
        vec = self.model.encode(text, normalize_embeddings=True)

        # 🚨 SAFETY NORMALIZATION — REQUIRED on MPS/CPU
        n = np.linalg.norm(vec)
        if n > 0:
            vec = vec / n

        # print("EMAIL TEXT:", text[:80], "...")
        # print("vec_norm:", np.linalg.norm(vec))

        return vec.astype("float32")

    def score_intent(self, intent_name: str, email_vec: np.ndarray) -> float:
        cen = self.centroids.get(intent_name)
        if cen is None:
            return 0.0
        return float(np.dot(email_vec, cen))



# import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

# from pathlib import Path
# from typing import Dict, Any

# import json
# import numpy as np
# from sentence_transformers import SentenceTransformer


# class EmailEmbedder:
#     def __init__(self, centroids_path: Path, model_name: str = "all-MiniLM-L6-v2"):
#         self.model = SentenceTransformer(model_name)

#         with open(centroids_path, "r", encoding="utf-8") as f:
#             raw = json.load(f)

#         self.centroids: Dict[str, np.ndarray] = {
#             k: np.array(v, dtype="float32") for k, v in raw.items()
#         }
#         for k, v in self.centroids.items():
#             norm = np.linalg.norm(v)
#             if norm > 0:
#                 self.centroids[k] = v / norm

#     def embed_preprocessed(self, prep: Dict[str, Any]) -> np.ndarray:
#         text = prep["subject"] + " " + prep["body"]
#         vec = self.model.encode(text, normalize_embeddings=True)
#         return vec.astype("float32")

#     def score_intent(self, intent_name: str, email_vec: np.ndarray) -> float:
#         cen = self.centroids.get(intent_name)
#         if cen is None:
#             return 0.0
#         return float(np.dot(email_vec, cen))