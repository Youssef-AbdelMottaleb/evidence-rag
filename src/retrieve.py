"""Sparse (BM25), dense (embeddings + FAISS) and hybrid (reciprocal rank fusion) retrieval.

Build the dense index once:  python -m src.retrieve
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_config
from .ingest import Chunk, load_chunks
from .textutil import tokenize


@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int  # 1-based


class BM25Retriever:
    """Okapi BM25 (Robertson & Zaragoza, 2009) via rank_bm25."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.ids = [c.chunk_id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks], k1=k1, b=b)

    def search(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]  # ties -> corpus order
        return [Hit(self.ids[i], float(scores[i]), r + 1) for r, i in enumerate(order)]


class DenseRetriever:
    """Cosine similarity over L2-normalised embeddings (exact inner-product search)."""

    def __init__(self, chunks: list[Chunk], encoder, embeddings: np.ndarray | None = None):
        self.ids = [c.chunk_id for c in chunks]
        self.encoder = encoder
        if embeddings is None:
            embeddings = encoder.encode_passages([c.text for c in chunks])
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embedding count does not match chunk count; rebuild the index")
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        except ImportError:  # numpy fallback gives identical results
            self.index = None

    def search(self, query: str, k: int) -> list[Hit]:
        q = self.encoder.encode_queries([query]).astype(np.float32)
        if self.index is not None:
            scores, idx = self.index.search(q, k)
            pairs = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        else:
            sims = self.embeddings @ q[0]
            order = np.lexsort((np.arange(len(sims)), -sims))[:k]
            pairs = [(int(i), float(sims[i])) for i in order]
        return [Hit(self.ids[i], s, r + 1) for r, (i, s) in enumerate(pairs)]


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = 60, top_n: int | None = None) -> list[Hit]:
    """RRF(d) = sum_r 1 / (k + rank_r(d))  (Cormack, Clarke & Buettcher, 2009)."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for hit in ranking:
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + hit.rank)
            first_seen.setdefault(hit.chunk_id, len(first_seen))
    ordered = sorted(scores, key=lambda cid: (-scores[cid], first_seen[cid]))
    if top_n is not None:
        ordered = ordered[:top_n]
    return [Hit(cid, scores[cid], r + 1) for r, cid in enumerate(ordered)]


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, rrf_k: int = 60,
                 candidate_k: int = 50):
        self.dense, self.sparse = dense, sparse
        self.rrf_k, self.candidate_k = rrf_k, candidate_k

    def search(self, query: str, k: int) -> list[Hit]:
        d = self.dense.search(query, self.candidate_k)
        s = self.sparse.search(query, self.candidate_k)
        return reciprocal_rank_fusion([d, s], k=self.rrf_k, top_n=k)


class RetrievalSuite:
    """Holds the chunks and all three retrievers; times every search."""

    def __init__(self, chunks: list[Chunk], encoder, embeddings: np.ndarray | None,
                 rrf_k: int = 60, candidate_k: int = 50):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.sparse = BM25Retriever(chunks)
        self.dense = DenseRetriever(chunks, encoder, embeddings)
        self.hybrid = HybridRetriever(self.dense, self.sparse, rrf_k, candidate_k)

    def get(self, mode: str):
        return {"vector": self.dense, "bm25": self.sparse, "hybrid": self.hybrid}[mode]

    def search(self, mode: str, query: str, k: int) -> tuple[list[Hit], float]:
        t0 = time.perf_counter()
        hits = self.get(mode).search(query, k)
        return hits, time.perf_counter() - t0


# --------------------------------------------------------------- persistence

def build_dense_index(cfg: dict) -> None:
    from .encoders import SentenceTransformerEncoder

    index_dir = Path(cfg["paths"]["index_dir"])
    chunks = load_chunks(index_dir / "chunks.jsonl")
    rc = cfg["retrieval"]
    enc = SentenceTransformerEncoder(rc["embed_model"], rc["query_prefix"], rc["embed_batch_size"])
    emb = enc.encode_passages([c.text for c in chunks])
    np.save(index_dir / "dense.npy", emb)
    meta = {"embed_model": rc["embed_model"], "n_chunks": len(chunks), "dim": int(emb.shape[1]),
            "chunk_ids_head": [c.chunk_id for c in chunks[:3]]}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"embedded {len(chunks)} chunks with {rc['embed_model']} -> {index_dir/'dense.npy'}")


def load_suite(cfg: dict, encoder=None) -> RetrievalSuite:
    """Load chunks + saved embeddings. Pass `encoder` to override (tests use HashingEncoder)."""
    index_dir = Path(cfg["paths"]["index_dir"])
    chunks = load_chunks(index_dir / "chunks.jsonl")
    rc = cfg["retrieval"]
    embeddings = None
    if encoder is None:
        from .encoders import SentenceTransformerEncoder

        meta = json.loads((index_dir / "meta.json").read_text())
        if meta["n_chunks"] != len(chunks) or meta["embed_model"] != rc["embed_model"]:
            raise RuntimeError("dense index is stale: run `python -m src.retrieve` again")
        encoder = SentenceTransformerEncoder(rc["embed_model"], rc["query_prefix"], rc["embed_batch_size"])
        embeddings = np.load(index_dir / "dense.npy")
    return RetrievalSuite(chunks, encoder, embeddings, rc["rrf_k"], rc["candidate_k"])


if __name__ == "__main__":
    build_dense_index(load_config())
