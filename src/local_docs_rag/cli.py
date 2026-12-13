"""Command-line interface: `rag index`, `rag ask`, `rag chat`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from local_docs_rag.chunking import chunk_documents
from local_docs_rag.config import Settings
from local_docs_rag.embeddings import OllamaEmbedder
from local_docs_rag.generate import OllamaGenerator, format_sources
from local_docs_rag.ingest import load_documents
from local_docs_rag.llm import OllamaError
from local_docs_rag.retrieve import retrieve
from local_docs_rag.store import VectorStore
from local_docs_rag.trace import Trace
from local_docs_rag.web import create_app

app = typer.Typer(
    help="Ask questions about your local docs, answered by a local model with citations.",
    no_args_is_help=True,
)


def _settings() -> Settings:
    load_dotenv()
    return Settings.from_env()


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=1)


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def index(
    docs_dir: Annotated[Path | None, typer.Argument(help="Folder with Markdown/text docs.")] = None,
) -> None:
    """Build the index from scratch: load, chunk, embed and store every document."""
    settings = _settings()
    docs_dir = docs_dir or settings.docs_dir
    try:
        documents = load_documents(docs_dir)
    except FileNotFoundError as exc:
        raise _fail(str(exc)) from exc
    if not documents:
        raise _fail(f"No .md/.mdx/.txt files found in {docs_dir}")

    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
    typer.echo(f"{len(documents)} documents -> {len(chunks)} chunks")

    embedder = OllamaEmbedder(settings.embed_model, settings.ollama_host)
    try:
        with typer.progressbar(length=len(chunks), label="Embedding") as bar:
            vectors = embedder.embed_documents([c.text for c in chunks], on_batch=bar.update)
    except OllamaError as exc:
        raise _fail(str(exc)) from exc

    with VectorStore(settings.index_path) as store:
        store.clear()
        store.add(chunks, vectors, settings.embed_model)
    typer.secho(f"Indexed {len(chunks)} chunks into {settings.index_path}", fg=typer.colors.GREEN)


def _answer(
    question: str, store: VectorStore, settings: Settings, k: int, show_trace: bool = False
) -> None:
    embedder = OllamaEmbedder(settings.embed_model, settings.ollama_host)
    generator = OllamaGenerator(settings.chat_model, settings.ollama_host)
    trace = Trace(question, settings.embed_model, settings.chat_model, k)
    try:
        results = retrieve(question, store, embedder, k, trace=trace)
        with trace.stage("generate"):
            for piece in generator.stream_answer(question, results):
                typer.echo(piece, nl=False)
    except (OllamaError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    typer.echo()
    if results:
        typer.secho("\nSources:", bold=True)
        for line in format_sources(results):
            typer.echo(f"  {line}")
    if show_trace:
        typer.echo()
        typer.secho(trace.format_text(), fg=typer.colors.BLUE)


def _open_index(settings: Settings) -> VectorStore:
    if not settings.index_path.exists():
        raise _fail(f"No index at {settings.index_path}. Run `rag index` first.")
    store = VectorStore(settings.index_path)
    if store.count() == 0:
        store.close()
        raise _fail("The index is empty. Run `rag index` first.")
    if store.embed_model != settings.embed_model:
        model = store.embed_model
        store.close()
        raise _fail(
            f"Index was built with '{model}' but RAG_EMBED_MODEL is "
            f"'{settings.embed_model}'. Re-run `rag index`."
        )
    return store


TopK = Annotated[int | None, typer.Option("--top-k", "-k", help="Chunks to retrieve.")]


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Your question.")],
    top_k: TopK = None,
    trace: Annotated[bool, typer.Option("--trace", help="Show timings and scores.")] = False,
) -> None:
    """Answer a single question, citing the sources used."""
    settings = _settings()
    with _open_index(settings) as store:
        _answer(question, store, settings, top_k or settings.top_k, show_trace=trace)


@app.command()
def chat(top_k: TopK = None) -> None:
    """Interactive mode: ask questions until you type 'exit' or press Ctrl-D."""
    settings = _settings()
    with _open_index(settings) as store:
        typer.echo("Ask about your docs. Type 'exit' to quit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                typer.echo()
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                _answer(question, store, settings, top_k or settings.top_k)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port for the web interface.")] = 8000,
) -> None:
    """Start the web interface: ask questions in the browser and open the sources."""
    import uvicorn

    settings = _settings()
    typer.echo(f"Web interface at http://{host}:{port}  (Ctrl-C to stop)")
    uvicorn.run(create_app(settings), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
