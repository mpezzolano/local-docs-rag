"""Build the prompt from retrieved chunks and stream the model's cited answer."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from local_docs_rag.llm import make_client, ollama_errors
from local_docs_rag.store import SearchResult

SYSTEM_PROMPT = """\
You answer questions about technical documentation using ONLY the numbered context passages.
Rules:
- Cite every claim with the number of the passage it comes from, e.g. [1] or [2][3].
- If the context does not contain the answer, reply exactly:
  "I don't know based on the provided documents."
- Do not use outside knowledge and do not invent citations.
- Be concise and precise."""

NO_CONTEXT_ANSWER = (
    "I don't know based on the provided documents. (The index returned no passages.)"
)


def format_context(results: Sequence[SearchResult]) -> str:
    return "\n\n".join(
        f"[{n}] (source: {r.chunk.source})\n{r.chunk.text}" for n, r in enumerate(results, 1)
    )


def build_messages(question: str, results: Sequence[SearchResult]) -> list[dict[str, str]]:
    user = f"Context:\n\n{format_context(results)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def format_sources(results: Sequence[SearchResult]) -> list[str]:
    return [
        f"[{n}] {r.chunk.source} (chunk {r.chunk.index}, score {r.score:.3f})"
        for n, r in enumerate(results, 1)
    ]


class OllamaGenerator:
    def __init__(self, model: str, host: str, client: Any | None = None) -> None:
        self.model = model
        self.host = host
        self.client = client if client is not None else make_client(host)

    def stream_answer(self, question: str, results: Sequence[SearchResult]) -> Iterator[str]:
        """Yield the answer piece by piece as the model produces it."""
        if not results:
            yield NO_CONTEXT_ANSWER
            return
        messages = build_messages(question, results)
        with ollama_errors(self.model, self.host):
            for part in self.client.chat(model=self.model, messages=messages, stream=True):
                yield part["message"]["content"]
