"""Hybrid policy search: vectors + BM25 fused with Reciprocal Rank Fusion (Stage 6, step 5).

In-memory: the policy corpus is a few dozen sections, so a matrix product is
faster than a database round trip. `store.py` keeps the same chunks in pgvector
for the deployed retrieval-service and for analysis.
"""

from __future__ import annotations

import numpy as np

from services.retrieval import SearchResult
from services.retrieval.chunks import Bm25Index, PolicyChunk, to_result
from services.retrieval.embedding import Embedder

RRF_K = 60


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse ranked id lists: score = sum 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class VectorPolicySearch:
    def __init__(self, chunks: list[PolicyChunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.embed_documents([c.content for c in chunks])

    def ranked(self, query: str) -> list[tuple[int, float]]:
        sims = self.matrix @ self.embedder.embed_query(query)
        order = np.argsort(-sims)
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query: str, *, top_k: int = 5) -> SearchResult:
        return to_result(self.chunks, self.ranked(query), top_k)


class HybridPolicySearch:
    """`PolicySearch` used by the orchestrator when an embedding model is configured."""

    def __init__(self, chunks: list[PolicyChunk], embedder: Embedder, *, depth: int = 20) -> None:
        self.chunks = chunks
        self.vector = VectorPolicySearch(chunks, embedder)
        self.bm25 = Bm25Index(chunks)
        self.depth = depth

    def ranked(self, query: str) -> list[tuple[int, float]]:
        vec = [i for i, _ in self.vector.ranked(query)[: self.depth]]
        lex = [i for i, _ in self.bm25.ranked(query)[: self.depth]]
        return rrf([vec, lex])

    def search(self, query: str, *, top_k: int = 5) -> SearchResult:
        return to_result(self.chunks, self.ranked(query), top_k)
