"""Shared helpers for talking to Ollama, mainly turning its errors into clear messages."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import ollama


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or a model is unavailable."""


def make_client(host: str) -> ollama.Client:
    return ollama.Client(host=host)


@contextmanager
def ollama_errors(model: str, host: str) -> Iterator[None]:
    """Translate low-level Ollama failures into actionable `OllamaError`s."""
    try:
        yield
    except ollama.ResponseError as exc:
        if exc.status_code == 404:
            raise OllamaError(
                f"Model '{model}' is not available in Ollama. Run: ollama pull {model}"
            ) from exc
        raise OllamaError(f"Ollama returned an error: {exc.error}") from exc
    except ConnectionError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {host}. Is it running? Start it with: ollama serve"
        ) from exc
