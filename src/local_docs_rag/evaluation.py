"""Retrieval metrics for the eval set: hit rate@k, MRR and latency percentiles."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANSWERABLE = "answerable"
NEAR_MISS = "near_miss"  # MCP-adjacent, but the documents do not answer it
OFF_TOPIC = "off_topic"  # unrelated to the corpus


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    expected_sources: tuple[str, ...]  # empty when the documents do not answer
    reference_answer: str
    answerable: bool = True
    kind: str = ANSWERABLE  # ANSWERABLE, NEAR_MISS or OFF_TOPIC

    @property
    def in_scope(self) -> bool:
        """Kept for older callers: same meaning as `answerable`."""
        return self.answerable


def load_questions(path: Path) -> list[EvalQuestion]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            expected = tuple(row["expected_sources"])
            # Rows without the label keep the old meaning: answerable iff they name a source.
            answerable = bool(row.get("answerable", bool(expected)))
            if answerable and not expected:
                raise ValueError("answerable question needs expected_sources")
            kind = row.get("kind", ANSWERABLE if answerable else OFF_TOPIC)
            questions.append(
                EvalQuestion(
                    question=row["question"],
                    expected_sources=expected,
                    reference_answer=row.get("reference_answer", ""),
                    answerable=answerable,
                    kind=kind,
                )
            )
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid eval row ({exc})") from exc
    return questions


def first_hit_rank(retrieved: Sequence[str], expected: Sequence[str]) -> int | None:
    """1-based rank of the first retrieved source that is expected, or None if absent."""
    expected_set = set(expected)
    for rank, source in enumerate(retrieved, 1):
        if source in expected_set:
            return rank
    return None


def hit_rate(ranks: Sequence[int | None], k: int) -> float:
    """Fraction of questions whose first correct source is within the top `k`."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def percentile_ms(seconds: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(seconds) * 1000, q)) if seconds else 0.0


def score_summary(scores: Sequence[float]) -> dict[str, float] | None:
    """min / median / max of top-passage scores, or None when there are none."""
    if not scores:
        return None
    arr = np.asarray(scores, dtype=float)
    return {"min": float(arr.min()), "median": float(np.median(arr)), "max": float(arr.max())}


def count_above(scores: Sequence[float], threshold: float) -> int:
    return sum(1 for s in scores if s > threshold)
