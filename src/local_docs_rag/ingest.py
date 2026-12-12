"""Load documentation files from disk."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = frozenset({".md", ".mdx", ".markdown", ".txt"})


@dataclass(frozen=True)
class Document:
    source: str  # path relative to the docs root, POSIX style (stable across OSes)
    text: str


def load_documents(root: Path) -> list[Document]:
    """Recursively load every supported, non-empty text file under `root`.

    Hidden files and folders (e.g. `.git`) are skipped. Results are sorted by path so
    indexing is deterministic.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {root}")

    documents: list[Document] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            logger.debug("Skipping empty file %s", relative)
            continue
        documents.append(Document(source=relative.as_posix(), text=text))

    logger.info("Loaded %d documents from %s", len(documents), root)
    return documents
