"""Split documents into overlapping chunks.

v0.1 uses fixed-size character chunks. Markdown-aware splitting arrives in v0.2.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from local_docs_rag.ingest import Document

# Preferred break points, from strongest to weakest.
_SEPARATORS = ("\n\n", "\n", " ")


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int  # position of the chunk within its source document
    text: str

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split `text` into pieces of at most `size` characters, overlapping by ~`overlap`.

    Cuts are moved back to the nearest paragraph, line or word boundary when one exists in
    the second half of the window, so chunks rarely end mid-word.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("chunk overlap must be >= 0 and smaller than chunk size")

    text = text.strip()
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for separator in _SEPARATORS:
                cut = window.rfind(separator)
                if cut > size // 2:
                    end = start + cut
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        # Always move forward, even if the overlap is larger than what we just consumed.
        start = max(end - overlap, start + 1)
    return pieces


def chunk_documents(documents: Iterable[Document], size: int, overlap: int) -> list[Chunk]:
    return [
        Chunk(source=doc.source, index=i, text=piece)
        for doc in documents
        for i, piece in enumerate(split_text(doc.text, size, overlap))
    ]
