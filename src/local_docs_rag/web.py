"""Local web interface: a page to ask questions and read streamed answers with clickable sources.

The server exposes three routes:
- `GET /`            the single-page UI (static/index.html)
- `POST /api/ask`    streams the answer as newline-delimited JSON events
- `GET /files/{p}`   the indexed source file, so citations can be opened
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from local_docs_rag.config import Settings
from local_docs_rag.embeddings import OllamaEmbedder
from local_docs_rag.generate import OllamaGenerator
from local_docs_rag.llm import OllamaError
from local_docs_rag.retrieve import retrieve
from local_docs_rag.store import VectorStore
from local_docs_rag.trace import Trace

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def _event(**payload: object) -> str:
    """One NDJSON line. The client reads them in order: sources, tokens, done (or error)."""
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _answer_events(request: AskRequest, settings: Settings) -> Iterator[str]:
    if not settings.index_path.exists():
        yield _event(type="error", message="No index yet. Run `rag index` first.")
        return

    embedder = OllamaEmbedder(settings.embed_model, settings.ollama_host)
    generator = OllamaGenerator(settings.chat_model, settings.ollama_host)
    try:
        with VectorStore(settings.index_path) as store:
            if store.count() == 0:
                yield _event(type="error", message="The index is empty. Run `rag index` first.")
                return
            if store.embed_model != settings.embed_model:
                yield _event(
                    type="error",
                    message=f"Index was built with '{store.embed_model}'. Re-run `rag index`.",
                )
                return
            k = request.top_k or settings.top_k
            trace = Trace(request.question, settings.embed_model, settings.chat_model, k)
            results = retrieve(request.question, store, embedder, k, trace=trace)

        yield _event(
            type="sources",
            sources=[
                {
                    "n": n,
                    "source": r.chunk.source,
                    "chunk": r.chunk.index,
                    "score": round(r.score, 3),
                    "url": "/files/" + quote(r.chunk.source),
                }
                for n, r in enumerate(results, 1)
            ],
        )
        with trace.stage("generate"):
            for piece in generator.stream_answer(request.question, results):
                yield _event(type="token", text=piece)
        yield _event(type="trace", trace=trace.to_dict())
        yield _event(type="done")
    except (OllamaError, ValueError) as exc:
        yield _event(type="error", message=str(exc))


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="local-docs-rag", docs_url=None, redoc_url=None, openapi_url=None)
    docs_root = settings.docs_dir.resolve()

    @app.get("/")
    def index_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/ask")
    def ask(request: AskRequest) -> StreamingResponse:
        return StreamingResponse(
            _answer_events(request, settings), media_type="application/x-ndjson"
        )

    @app.get("/files/{path:path}")
    def open_source(path: str) -> FileResponse:
        target = (docs_root / path).resolve()
        # Only files inside the docs folder may be served; this blocks `../` escapes.
        if docs_root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(target, media_type="text/plain; charset=utf-8")

    return app
