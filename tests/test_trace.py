import numpy as np

from local_docs_rag.chunking import Chunk
from local_docs_rag.retrieve import retrieve
from local_docs_rag.store import SearchResult, VectorStore
from local_docs_rag.trace import Trace


def _trace() -> Trace:
    return Trace("q", "embed-model", "chat-model", 2)


def test_stage_records_duration_in_milliseconds():
    trace = _trace()
    with trace.stage("work"):
        pass
    assert set(trace.timings_ms) == {"work"}
    assert trace.timings_ms["work"] >= 0
    assert trace.total_ms == trace.timings_ms["work"]


def test_passages_and_dict_export():
    trace = _trace()
    trace.set_passages([SearchResult(Chunk("a.md", 3, "text"), 0.81234)])
    data = trace.to_dict()
    assert data["passages"] == [{"n": 1, "source": "a.md", "chunk": 3, "score": 0.812}]
    assert data["embed_model"] == "embed-model" and data["top_k"] == 2
    assert "total_ms" in data


def test_format_text_lists_stages_and_passages():
    trace = _trace()
    trace.timings_ms = {"embed_query": 12.5, "search": 1.0}
    trace.set_passages([SearchResult(Chunk("a.md", 0, "t"), 0.5)])
    text = trace.format_text()
    assert "embed_query" in text and "search" in text
    assert "[1] a.md · chunk 0 · score 0.500" in text


class _Embedder:
    def embed_query(self, text):
        return np.array([1.0, 0.0], dtype=np.float32)


def test_retrieve_with_trace_times_both_stages(tmp_path):
    with VectorStore(tmp_path / "i.db") as store:
        store.add(
            [Chunk("a.md", 0, "text")],
            np.array([[1.0, 0.0]], dtype=np.float32),
            "embed-model",
        )
        trace = _trace()
        results = retrieve("question", store, _Embedder(), 1, trace=trace)
    assert results[0].chunk.source == "a.md"
    assert set(trace.timings_ms) == {"embed_query", "search"}
    assert trace.passages[0]["source"] == "a.md"
