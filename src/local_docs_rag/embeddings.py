"""Turn text into normalized embedding vectors using Ollama."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from local_docs_rag.llm import make_client, ollama_errors

# Some embedding models are trained with task prefixes and retrieve much better when queries
# and documents are marked as such. Maps model name (without tag) -> (query, document) prefix.
TASK_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
}


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length so a dot product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # leave all-zero vectors untouched instead of dividing by zero
    return vectors / norms


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        host: str,
        batch_size: int = 32,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.batch_size = batch_size
        self.client = client if client is not None else make_client(host)
        self.query_prefix, self.document_prefix = TASK_PREFIXES.get(
            model.split(":", 1)[0], ("", "")
        )

    def embed(
        self,
        texts: Sequence[str],
        on_batch: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """Embed `texts` in batches. Returns a float32 array of shape (len(texts), dim).

        `on_batch` is called with the number of texts embedded after each batch (for progress).
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            with ollama_errors(self.model, self.host):
                response = self.client.embed(model=self.model, input=batch)
            vectors.extend(response["embeddings"])
            if on_batch is not None:
                on_batch(len(batch))

        return normalize(np.asarray(vectors, dtype=np.float32))

    def embed_documents(
        self,
        texts: Sequence[str],
        on_batch: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        """Embed passages for the index, adding the model's document prefix if it has one."""
        return self.embed([self.document_prefix + t for t in texts], on_batch=on_batch)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query, adding the model's query prefix if it has one."""
        return self.embed([self.query_prefix + text])[0]
