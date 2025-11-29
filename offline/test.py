import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2", device="mps")
emb = model.encode(["test sentence"] * 100, batch_size=64, show_progress_bar=True)
print("SUCCESS — 100 sentences encoded on MPS in real time")
print("Shape:", emb.shape)