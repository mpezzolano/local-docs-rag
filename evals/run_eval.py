"""Measure retrieval (and optionally answer) quality on evals/questions.jsonl.

Usage:
    uv run python evals/run_eval.py               # retrieval metrics only (~seconds)
    uv run python evals/run_eval.py --answers     # also generate answers (~20 s each)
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
    first_hit_rank,
    hit_rate,
    load_questions,
    mean_reciprocal_rank,
    percentile_ms,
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

    ranks: list[int | None] = []
    retrieve_times: list[float] = []
    generate_times: list[float] = []
    refused_out_of_scope = 0
    misses: list[str] = []

    with VectorStore(settings.index_path) as store:
        if store.count() == 0:
            raise typer.BadParameter("The index is empty. Run `rag index` first.")
        for q in questions:
            start = time.perf_counter()
            results = retrieve(q.question, store, embedder, MAX_RANK)
            retrieve_times.append(time.perf_counter() - start)

            if q.in_scope:
                rank = first_hit_rank([r.chunk.source for r in results], q.expected_sources)
                ranks.append(rank)
                if rank is None or rank > settings.top_k:
                    misses.append(f"  rank {rank or f'>{MAX_RANK}':>4}  {q.question}")

            if answers:
                start = time.perf_counter()
                text = "".join(generator.stream_answer(q.question, results[: settings.top_k]))
                generate_times.append(time.perf_counter() - start)
                if not q.in_scope and REFUSAL in text.lower():
                    refused_out_of_scope += 1

    k = settings.top_k
    typer.echo(
        f"\nEmbed model: {settings.embed_model}   chunks: {settings.chunk_size}"
        f"/{settings.chunk_overlap}   questions: {len(ranks)} in scope\n"
    )
    typer.echo("| Metric | Value |\n|---|---|")
    typer.echo(f"| Hit rate@1 | {hit_rate(ranks, 1):.2f} |")
    typer.echo(f"| Hit rate@{k} | {hit_rate(ranks, k):.2f} |")
    typer.echo(f"| Hit rate@{MAX_RANK} | {hit_rate(ranks, MAX_RANK):.2f} |")
    typer.echo(f"| MRR@{MAX_RANK} | {mean_reciprocal_rank(ranks):.3f} |")
    typer.echo(
        f"| Retrieve p50 / p95 | {percentile_ms(retrieve_times, 50):.0f} / "
        f"{percentile_ms(retrieve_times, 95):.0f} ms |"
    )
    if answers:
        out_of_scope = sum(1 for q in questions if not q.in_scope)
        typer.echo(
            f"| Generate p50 / p95 | {percentile_ms(generate_times, 50):.0f} / "
            f"{percentile_ms(generate_times, 95):.0f} ms |"
        )
        typer.echo(f"| Out-of-scope refused | {refused_out_of_scope}/{out_of_scope} |")
    if misses:
        typer.echo(f"\nQuestions without a correct source in the top {k}:")
        typer.echo("\n".join(misses))


if __name__ == "__main__":
    typer.run(main)
