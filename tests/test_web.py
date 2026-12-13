import json

import pytest
from fastapi.testclient import TestClient

from local_docs_rag import embeddings, generate
from local_docs_rag.chunking import chunk_documents
from local_docs_rag.config import Settings
from local_docs_rag.embeddings import OllamaEmbedder
from local_docs_rag.ingest import load_documents
from local_docs_rag.store import VectorStore
from local_docs_rag.web import create_app
from tests.fakes import FakeOllamaClient


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "tools.md").write_text("Tools let servers expose executable functions to clients.")
    (docs / "zebra.md").write_text("Zzzz quiz jazz buzz fizz.")

    client = FakeOllamaClient(answer="Tools are functions [1].")
    monkeypatch.setattr(embeddings, "make_client", lambda host: client)
    monkeypatch.setattr(generate, "make_client", lambda host: client)

    settings = Settings(docs_dir=docs, index_path=tmp_path / "index.db", top_k=1)
    chunks = chunk_documents(load_documents(docs), settings.chunk_size, settings.chunk_overlap)
    vectors = OllamaEmbedder(settings.embed_model, settings.ollama_host).embed_documents(
        [c.text for c in chunks]
    )
    with VectorStore(settings.index_path) as store:
        store.add(chunks, vectors, settings.embed_model)
    return settings


def _events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_serves_the_page(settings):
    response = TestClient(create_app(settings)).get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'id="question"' in response.text


def test_ask_streams_sources_then_tokens_then_done(settings):
    client = TestClient(create_app(settings))
    response = client.post("/api/ask", json={"question": "What do tools let servers expose?"})

    assert response.status_code == 200
    events = _events(response)
    assert events[0]["type"] == "sources"
    assert events[0]["sources"][0]["source"] == "tools.md"
    assert events[0]["sources"][0]["url"] == "/files/tools.md"
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert "Tools are functions [1]" in answer
    trace_event = next(e for e in events if e["type"] == "trace")
    assert {"embed_query", "search", "generate"} <= set(trace_event["trace"]["timings_ms"])
    assert trace_event["trace"]["passages"][0]["source"] == "tools.md"
    assert events[-2]["type"] == "trace"
    assert events[-1]["type"] == "done"


def test_ask_without_index_returns_an_error_event(settings):
    settings_without_index = Settings(
        docs_dir=settings.docs_dir, index_path=settings.index_path.with_name("missing.db")
    )
    response = TestClient(create_app(settings_without_index)).post(
        "/api/ask", json={"question": "anything"}
    )
    events = _events(response)
    assert events == [{"type": "error", "message": "No index yet. Run `rag index` first."}]


def test_empty_question_is_rejected(settings):
    response = TestClient(create_app(settings)).post("/api/ask", json={"question": ""})
    assert response.status_code == 422


def test_source_file_is_served(settings):
    response = TestClient(create_app(settings)).get("/files/tools.md")
    assert response.status_code == 200
    assert "Tools let servers expose" in response.text


def test_source_endpoint_blocks_paths_outside_docs(settings, tmp_path):
    (tmp_path / "secret.txt").write_text("not for the web")
    client = TestClient(create_app(settings))
    assert client.get("/files/..%2F..%2Fsecret.txt").status_code == 404
    assert client.get("/files/missing.md").status_code == 404
