"""Retrieval strategies. v0.1: plain cosine top-k over the vector store."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from local_docs_rag.store import SearchResult, VectorStore


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


def retrieve(
    question: str, store: VectorStore, embedder: QueryEmbedder, k: int
) -> list[SearchResult]:
    if not question.strip():
        raise ValueError("question must not be empty")
    return store.search(embedder.embed_query(question), k)
