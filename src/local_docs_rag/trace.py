"""Per-query traces: how long each stage took and which passages were used.

A trace is filled in while a question is answered, then shown in the CLI (`--trace`) or sent to
the web UI as a `trace` event. It never changes what the pipeline does.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

from local_docs_rag.store import SearchResult


@dataclass
class Trace:
    question: str
    embed_model: str
    chat_model: str
    top_k: int
    timings_ms: dict[str, float] = field(default_factory=dict)
    passages: list[dict[str, Any]] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time the enclosed block and store the duration in milliseconds under `name`."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings_ms[name] = round((time.perf_counter() - start) * 1000, 1)

    def set_passages(self, results: Sequence[SearchResult]) -> None:
        self.passages = [
            {
                "n": n,
                "source": r.chunk.source,
                "chunk": r.chunk.index,
                "score": round(r.score, 3),
            }
            for n, r in enumerate(results, 1)
        ]

    @property
    def total_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 1)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "total_ms": self.total_ms}

    def format_text(self) -> str:
        """Plain-text summary for the terminal."""
        lines = [f"Trace (total {self.total_ms:.0f} ms)", "  Stages"]
        for name, ms in self.timings_ms.items():
            lines.append(f"    {name:<14}{ms:>10.1f} ms")
        lines.append("  Retrieved passages")
        for p in self.passages:
            lines.append(
                f"    [{p['n']}] {p['source']} · chunk {p['chunk']} · score {p['score']:.3f}"
            )
        return "\n".join(lines)
