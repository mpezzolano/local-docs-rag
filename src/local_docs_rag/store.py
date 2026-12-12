"""SQLite persistence for chunks and their embeddings, plus brute-force vector search.

Vectors are stored as float32 blobs and searched in memory with NumPy. That is plenty for
a few thousand chunks and keeps the index easy to inspect with any SQLite browser.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from local_docs_rag.chunking import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY,
    source       TEXT    NOT NULL,
    chunk_index  INTEGER NOT NULL,
    text         TEXT    NOT NULL,
    content_hash TEXT    NOT NULL,
    embedding    BLOB    NOT NULL,
    UNIQUE (source, chunk_index)
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class VectorStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.executescript(_SCHEMA)

    def __enter__(self) -> VectorStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    @property
    def embed_model(self) -> str | None:
        """The embedding model the index was built with, if any."""
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
        return row[0] if row else None

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunks")
            self._conn.execute("DELETE FROM meta")

    def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray, embed_model: str) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if self.embed_model not in (None, embed_model):
            raise ValueError(
                f"Index was built with '{self.embed_model}', not '{embed_model}'. Re-index first."
            )
        rows = [
            (c.source, c.index, c.text, c.content_hash, vec.astype(np.float32).tobytes())
            for c, vec in zip(chunks, embeddings, strict=True)
        ]
        with self._conn:
            self._conn.executemany(
                "INSERT INTO chunks (source, chunk_index, text, content_hash, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_model', ?)",
                (embed_model,),
            )

    def search(self, query: np.ndarray, k: int) -> list[SearchResult]:
        """Return the `k` chunks most similar to `query` (a unit-length vector)."""
        rows = self._conn.execute(
            "SELECT source, chunk_index, text, embedding FROM chunks ORDER BY id"
        ).fetchall()
        if not rows or k <= 0:
            return []

        matrix = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
        if matrix.shape[1] != query.shape[0]:
            raise ValueError(
                f"Query has dimension {query.shape[0]} but the index uses {matrix.shape[1]}. "
                "Was the index built with a different embedding model?"
            )

        scores = matrix @ query.astype(np.float32)
        top = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchResult(
                chunk=Chunk(source=rows[i][0], index=rows[i][1], text=rows[i][2]),
                score=float(scores[i]),
            )
            for i in top
        ]
