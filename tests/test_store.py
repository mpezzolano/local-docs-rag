import numpy as np
import pytest

from local_docs_rag.chunking import Chunk
from local_docs_rag.store import VectorStore


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(source=f"doc{i}.md", index=0, text=f"text {i}") for i in range(n)]


@pytest.fixture
def store(tmp_path):
    with VectorStore(tmp_path / "sub" / "index.db") as s:
        yield s


def test_search_ranks_by_cosine_similarity(store):
    vectors = np.array([[1, 0, 0], [0, 1, 0], [0.7071, 0.7071, 0]], dtype=np.float32)
    store.add(_chunks(3), vectors, "model")

    results = store.search(np.array([1, 0, 0], dtype=np.float32), k=2)

    assert [r.chunk.source for r in results] == ["doc0.md", "doc2.md"]
    assert results[0].score == pytest.approx(1.0)
    assert results[0].chunk.text == "text 0"


def test_count_clear_and_model_metadata(store):
    assert store.count() == 0 and store.embed_model is None
    store.add(_chunks(2), np.eye(2, dtype=np.float32), "model")
    assert store.count() == 2 and store.embed_model == "model"
    store.clear()
    assert store.count() == 0 and store.embed_model is None


def test_persists_across_connections(tmp_path):
    path = tmp_path / "index.db"
    with VectorStore(path) as s:
        s.add(_chunks(1), np.ones((1, 4), dtype=np.float32), "model")
    with VectorStore(path) as s:
        assert s.count() == 1


def test_rejects_mismatched_lengths_and_models(store):
    with pytest.raises(ValueError, match="2 chunks but 1"):
        store.add(_chunks(2), np.ones((1, 3), dtype=np.float32), "model")
    store.add(_chunks(1), np.ones((1, 3), dtype=np.float32), "model")
    with pytest.raises(ValueError, match="Re-index"):
        store.add(_chunks(1), np.ones((1, 3), dtype=np.float32), "other-model")


def test_rejects_query_with_wrong_dimension(store):
    store.add(_chunks(1), np.ones((1, 3), dtype=np.float32), "model")
    with pytest.raises(ValueError, match="dimension"):
        store.search(np.ones(5, dtype=np.float32), k=1)


def test_empty_store_returns_nothing(store):
    assert store.search(np.ones(3, dtype=np.float32), k=4) == []
