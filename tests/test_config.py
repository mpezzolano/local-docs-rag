from pathlib import Path

from local_docs_rag.config import Settings


def test_defaults_when_env_is_empty():
    assert Settings.from_env({}) == Settings()


def test_reads_env_and_ignores_inline_comments():
    settings = Settings.from_env(
        {"RAG_CHUNK_SIZE": "500  # characters", "RAG_TOP_K": "8", "RAG_DOCS_DIR": "/tmp/docs"}
    )
    assert settings.chunk_size == 500
    assert settings.top_k == 8
    assert settings.docs_dir == Path("/tmp/docs")
