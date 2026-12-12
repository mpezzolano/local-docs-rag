import numpy as np
import ollama
import pytest

from local_docs_rag.embeddings import OllamaEmbedder, normalize
from local_docs_rag.llm import OllamaError
from tests.fakes import FakeOllamaClient


def test_embeds_in_batches_and_normalizes():
    client = FakeOllamaClient()
    embedder = OllamaEmbedder("m", "h", batch_size=2, client=client)
    progress: list[int] = []

    vectors = embedder.embed(["abc", "hello", "world", "xyz", "q"], on_batch=progress.append)

    assert [len(call) for call in client.embed_calls] == [2, 2, 1]
    assert progress == [2, 2, 1]
    assert vectors.shape == (5, 26)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)


def test_empty_input_makes_no_calls():
    client = FakeOllamaClient()
    assert OllamaEmbedder("m", "h", client=client).embed([]).shape == (0, 0)
    assert client.embed_calls == []


def test_normalize_leaves_zero_vectors_alone():
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


class _FailingClient:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def embed(self, model, input):  # noqa: A002
        raise self.exc


def test_missing_model_error_suggests_pull():
    client = _FailingClient(ollama.ResponseError("model not found", status_code=404))
    with pytest.raises(OllamaError, match="ollama pull nomic"):
        OllamaEmbedder("nomic", "h", client=client).embed(["x"])


def test_connection_error_suggests_starting_ollama():
    client = _FailingClient(ConnectionError("refused"))
    with pytest.raises(OllamaError, match="ollama serve"):
        OllamaEmbedder("m", "http://localhost:11434", client=client).embed(["x"])


def test_nomic_gets_task_prefixes_including_tagged_names():
    client = FakeOllamaClient()
    embedder = OllamaEmbedder("nomic-embed-text:latest", "h", client=client)

    embedder.embed_documents(["passage"])
    embedder.embed_query("question")

    assert client.embed_calls == [["search_document: passage"], ["search_query: question"]]


def test_unknown_models_get_no_prefix():
    client = FakeOllamaClient()
    embedder = OllamaEmbedder("other-model", "h", client=client)

    embedder.embed_documents(["passage"])
    embedder.embed_query("question")

    assert client.embed_calls == [["passage"], ["question"]]
