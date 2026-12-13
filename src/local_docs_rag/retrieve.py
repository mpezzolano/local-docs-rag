"""Retrieval strategies. v0.1: plain cosine top-k over the vector store."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from local_docs_rag.store import SearchResult, VectorStore
from local_docs_rag.trace import Trace


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


def retrieve(
    question: str,
    store: VectorStore,
    embedder: QueryEmbedder,
    k: int,
    trace: Trace | None = None,
) -> list[SearchResult]:
    if not question.strip():
        raise ValueError("question must not be empty")
    if trace is None:
        return store.search(embedder.embed_query(question), k)
    with trace.stage("embed_query"):
        vector = embedder.embed_query(question)
    with trace.stage("search"):
        results = store.search(vector, k)
    trace.set_passages(results)
    return results
