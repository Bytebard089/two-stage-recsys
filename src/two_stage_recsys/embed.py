"""Text embeddings for every game, from a small sentence model (all-MiniLM-L6-v2, 384 numbers each)."""

from __future__ import annotations

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def embed_texts(texts: list[str], batch_size: int = 128) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=dev)
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb, dtype=np.float32)
