"""Measure retrieval (and optionally answer) quality on evals/questions.jsonl.

Usage:
    uv run python evals/run_eval.py               # retrieval metrics and score distributions
    uv run python evals/run_eval.py --answers     # also generate answers and measure abstention

Question kinds:
    answerable  the documents contain the answer; retrieval metrics are computed on these only
    near_miss   sounds like an MCP question but the documents do not answer it
    off_topic   unrelated to the corpus
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from local_docs_rag.config import Settings
from local_docs_rag.embeddings import OllamaEmbedder
from local_docs_rag.evaluation import (
    ANSWERABLE,
    NEAR_MISS,
    OFF_TOPIC,
    count_above,
    first_hit_rank,
    hit_rate,
    load_questions,
    mean_reciprocal_rank,
    percentile_ms,
    score_summary,
)
from local_docs_rag.generate import OllamaGenerator
from local_docs_rag.retrieve import retrieve
from local_docs_rag.store import VectorStore

QUESTIONS = Path(__file__).parent / "questions.jsonl"
MAX_RANK = 10  # depth used for MRR and for reporting misses
REFUSAL = "i don't know"


def main(
    answers: Annotated[bool, typer.Option(help="Also generate answers (slow).")] = False,
    questions_file: Annotated[Path, typer.Option("--questions")] = QUESTIONS,
) -> None:
    load_dotenv()
    settings = Settings.from_env()
    questions = load_questions(questions_file)
    embedder = OllamaEmbedder(settings.embed_model, settings.ollama_host)
    generator = OllamaGenerator(settings.chat_model, settings.ollama_host)

    ranks: list[int | None] = []  # answerable questions only
    retrieve_times: list[float] = []
    generate_times: list[float] = []
    top_scores: dict[str, list[float]] = {ANSWERABLE: [], NEAR_MISS: [], OFF_TOPIC: []}
    refused: dict[str, int] = {ANSWERABLE: 0, NEAR_MISS: 0, OFF_TOPIC: 0}
    misses: list[str] = []

    with VectorStore(settings.index_path) as store:
        if store.count() == 0:
            raise typer.BadParameter("The index is empty. Run `rag index` first.")
        for q in questions:
            start = time.perf_counter()
            results = retrieve(q.question, store, embedder, MAX_RANK)
            retrieve_times.append(time.perf_counter() - start)
            top_scores[q.kind].append(results[0].score if results else 0.0)

            if q.answerable:
                rank = first_hit_rank([r.chunk.source for r in results], q.expected_sources)
                ranks.append(rank)
                if rank is None or rank > settings.top_k:
                    misses.append(f"  rank {rank or f'>{MAX_RANK}':>4}  {q.question}")

            if answers:
                start = time.perf_counter()
                text = "".join(generator.stream_answer(q.question, results[: settings.top_k]))
                generate_times.append(time.perf_counter() - start)
                if REFUSAL in text.lower():
                    refused[q.kind] += 1

    counts = {kind: len(top_scores[kind]) for kind in top_scores}
    k = settings.top_k
    typer.echo(
        f"\nEmbed model: {settings.embed_model}   chunks: {settings.chunk_size}"
        f"/{settings.chunk_overlap}   questions: {counts[ANSWERABLE]} answerable, "
        f"{counts[NEAR_MISS]} near-miss, {counts[OFF_TOPIC]} off-topic\n"
    )

    typer.echo("### Retrieval (answerable questions)\n")
    typer.echo("| Metric | Value |\n|---|---|")
    typer.echo(f"| Hit rate@1 | {hit_rate(ranks, 1):.2f} |")
    typer.echo(f"| Hit rate@{k} | {hit_rate(ranks, k):.2f} |")
    typer.echo(f"| Hit rate@{MAX_RANK} | {hit_rate(ranks, MAX_RANK):.2f} |")
    typer.echo(f"| MRR@{MAX_RANK} | {mean_reciprocal_rank(ranks):.3f} |")
    typer.echo(
        f"| Retrieve p50 / p95 | {percentile_ms(retrieve_times, 50):.0f} / "
        f"{percentile_ms(retrieve_times, 95):.0f} ms |"
    )

    typer.echo("\n### Top-passage score by question kind\n")
    typer.echo("| Kind | n | min | median | max |\n|---|---|---|---|---|")
    for kind in (ANSWERABLE, NEAR_MISS, OFF_TOPIC):
        summary = score_summary(top_scores[kind])
        if summary:
            typer.echo(
                f"| {kind} | {counts[kind]} | {summary['min']:.3f} | "
                f"{summary['median']:.3f} | {summary['max']:.3f} |"
            )

    answerable_summary = score_summary(top_scores[ANSWERABLE])
    if answerable_summary:
        median = answerable_summary["median"]
        typer.echo(
            f"\nNear-miss scores above the answerable median ({median:.3f}): "
            f"{count_above(top_scores[NEAR_MISS], median)}/{counts[NEAR_MISS]}"
        )
        typer.echo(
            f"Off-topic scores above the answerable median: "
            f"{count_above(top_scores[OFF_TOPIC], median)}/{counts[OFF_TOPIC]}"
        )

    if answers:
        typer.echo("\n### Answers (abstention)\n")
        typer.echo("| Metric | Value |\n|---|---|")
        typer.echo(
            f"| Generate p50 / p95 | {percentile_ms(generate_times, 50):.0f} / "
            f"{percentile_ms(generate_times, 95):.0f} ms |"
        )
        typer.echo(f"| Near-miss abstained (correct) | {refused[NEAR_MISS]}/{counts[NEAR_MISS]} |")
        typer.echo(f"| Off-topic refused | {refused[OFF_TOPIC]}/{counts[OFF_TOPIC]} |")
        typer.echo(
            f"| Answerable refused (false refusals) | {refused[ANSWERABLE]}/{counts[ANSWERABLE]} |"
        )

    if misses:
        typer.echo(f"\nAnswerable questions without a correct source in the top {k}:")
        typer.echo("\n".join(misses))


if __name__ == "__main__":
    typer.run(main)
