from local_docs_rag.chunking import Chunk
from local_docs_rag.generate import (
    NO_CONTEXT_ANSWER,
    OllamaGenerator,
    build_messages,
    format_sources,
)
from local_docs_rag.store import SearchResult
from tests.fakes import FakeOllamaClient

RESULTS = [
    SearchResult(Chunk("tools.md", 2, "Servers expose tools."), 0.91),
    SearchResult(Chunk("prompts.md", 0, "Prompts are templates."), 0.55),
]


def test_messages_number_context_passages_with_sources():
    system, user = build_messages("What do servers expose?", RESULTS)

    assert system["role"] == "system" and "ONLY" in system["content"]
    assert "[1] (source: tools.md)\nServers expose tools." in user["content"]
    assert "[2] (source: prompts.md)" in user["content"]
    assert user["content"].endswith("Question: What do servers expose?")


def test_streams_answer_from_model():
    client = FakeOllamaClient(answer="They expose tools [1].")
    answer = "".join(OllamaGenerator("llama", "h", client=client).stream_answer("q", RESULTS))

    assert answer.strip() == "They expose tools [1]."
    assert client.chat_calls[0]["stream"] is True


def test_no_results_answers_without_calling_model():
    client = FakeOllamaClient()
    answer = "".join(OllamaGenerator("llama", "h", client=client).stream_answer("q", []))

    assert answer == NO_CONTEXT_ANSWER
    assert client.chat_calls == []


def test_format_sources():
    assert format_sources(RESULTS)[0] == "[1] tools.md (chunk 2, score 0.910)"
