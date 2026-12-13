"""End-to-end CLI test: index a tiny corpus and ask a question, with Ollama faked."""

import pytest
from typer.testing import CliRunner

from local_docs_rag import cli, embeddings, generate
from tests.fakes import FakeOllamaClient

runner = CliRunner()


@pytest.fixture
def env(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "tools.md").write_text("Tools let servers expose executable functions to clients.")
    (docs / "zebra.md").write_text("Zzzz quiz jazz buzz fizz.")

    client = FakeOllamaClient(answer="Tools are functions [1].")
    monkeypatch.setattr(embeddings, "make_client", lambda host: client)
    monkeypatch.setattr(generate, "make_client", lambda host: client)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.db"))
    monkeypatch.setenv("RAG_TOP_K", "1")
    return docs


def test_index_then_ask(env):
    result = runner.invoke(cli.app, ["index", str(env)])
    assert result.exit_code == 0, result.output
    assert "2 documents -> 2 chunks" in result.output

    result = runner.invoke(cli.app, ["ask", "What do tools let servers expose?"])
    assert result.exit_code == 0, result.output
    assert "Tools are functions [1]." in result.output
    assert "[1] tools.md (chunk 0" in result.output


def test_ask_without_index_fails_clearly(env):
    result = runner.invoke(cli.app, ["ask", "anything"])
    assert result.exit_code == 1
    assert "rag index" in result.output


def test_index_missing_dir_fails_clearly(env, tmp_path):
    result = runner.invoke(cli.app, ["index", str(tmp_path / "missing")])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_ask_with_trace_prints_stages_and_passages(env):
    assert runner.invoke(cli.app, ["index", str(env)]).exit_code == 0
    result = runner.invoke(cli.app, ["ask", "What do tools let servers expose?", "--trace"])
    assert result.exit_code == 0, result.output
    assert "Trace (total" in result.output
    assert "embed_query" in result.output and "generate" in result.output
    assert "[1] tools.md" in result.output.split("Trace (total")[1]
