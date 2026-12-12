"""Text encoders for dense retrieval.

SentenceTransformerEncoder is used in the experiments. HashingEncoder is a deterministic,
dependency-free stand-in used only by unit tests (it is NOT a semantic model).
"""
from __future__ import annotations

import hashlib

import numpy as np

from .textutil import tokenize


def l2_normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (x / norms).astype(np.float32)


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, query_prefix: str = "", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=self.batch_size, show_progress_bar=True,
                                convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode([self.query_prefix + t for t in texts], batch_size=self.batch_size,
                                convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)


class HashingEncoder:
    """Bag-of-words feature hashing. Test double only."""

    model_name = "hashing-test-encoder"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0
        return l2_normalise(out)

    encode_passages = _encode
    encode_queries = _encode
