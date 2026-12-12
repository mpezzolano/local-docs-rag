"""Settings loaded from environment variables, with sensible defaults."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2"
    docs_dir: Path = Path("data/docs")
    index_path: Path = Path("data/index.db")
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    ollama_host: str = "http://localhost:11434"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from `RAG_*` / `OLLAMA_HOST` variables, falling back to defaults."""
        env = os.environ if env is None else env
        defaults = cls()

        def get(name: str, default: object) -> str:
            # Allow inline comments in .env files, e.g. `RAG_CHUNK_SIZE=800  # characters`.
            return env.get(name, str(default)).split("#", 1)[0].strip()

        return cls(
            embed_model=get("RAG_EMBED_MODEL", defaults.embed_model),
            chat_model=get("RAG_CHAT_MODEL", defaults.chat_model),
            docs_dir=Path(get("RAG_DOCS_DIR", defaults.docs_dir)),
            index_path=Path(get("RAG_INDEX_PATH", defaults.index_path)),
            chunk_size=int(get("RAG_CHUNK_SIZE", defaults.chunk_size)),
            chunk_overlap=int(get("RAG_CHUNK_OVERLAP", defaults.chunk_overlap)),
            top_k=int(get("RAG_TOP_K", defaults.top_k)),
            ollama_host=get("OLLAMA_HOST", defaults.ollama_host),
        )
