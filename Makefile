.PHONY: install test lint format index eval

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

index:
	uv run rag index

eval:
	uv run python evals/run_eval.py
