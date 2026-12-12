"""Fake Ollama clients so unit tests never touch the network."""

from __future__ import annotations

import string
from typing import Any


def letter_vector(text: str) -> list[float]:
    """A crude but deterministic 'embedding': letter frequencies (26 dims)."""
    lowered = text.lower()
    return [float(lowered.count(c)) for c in string.ascii_lowercase]


class FakeOllamaClient:
    def __init__(self, answer: str = "MCP servers expose tools [1].") -> None:
        self.answer = answer
        self.embed_calls: list[list[str]] = []
        self.chat_calls: list[dict[str, Any]] = []

    def embed(self, model: str, input: list[str]) -> dict[str, Any]:  # noqa: A002 (mirrors API)
        self.embed_calls.append(list(input))
        return {"embeddings": [letter_vector(t) for t in input]}

    def chat(self, model: str, messages: list[dict[str, str]], stream: bool) -> Any:
        self.chat_calls.append({"model": model, "messages": messages, "stream": stream})
        for word in self.answer.split(" "):
            yield {"message": {"content": word + " "}}
