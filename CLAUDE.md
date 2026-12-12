# CLAUDE.md — local-docs-rag

Guidance for Claude (and humans) working in this repository.

## What this project is

A **fully local Retrieval-Augmented Generation (RAG) system** that answers questions
about a folder of Markdown/text documentation, citing its sources.

- **Demo corpus:** the official Model Context Protocol (MCP) documentation and specification.
- **Runs 100% locally** with [Ollama]: no paid APIs, no data leaves the machine.
- **Built to be measured:** every retrieval or prompt change is checked against an evaluation set.
- **End goal:** expose the RAG as an **MCP server**, so any MCP-compatible agent
  (Claude Desktop, Claude Code, Cursor…) can query the docs as a tool.

This is a portfolio project. Code quality, clarity and honest metrics matter more than
feature count.

## Principles

1. **Local first.** Only local models through Ollama. Do not add OpenAI/Anthropic/other cloud
   API dependencies unless the task explicitly asks for an optional provider.
2. **Measure before and after.** Any change to chunking, embeddings, retrieval or prompts must
   be run against the eval set (`make eval`). Report the numbers in the PR/commit message.
3. **Always cite sources.** Answers must reference the chunks they used (file + section).
   If the context is insufficient, the system says so instead of guessing.
4. **Small, reviewable steps.** One feature per change, with tests. Keep modules small.
5. **Readable over clever.** This code is meant to be read by recruiters and engineers.

## Tech stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.11+ | Type hints everywhere |
| Packaging | `uv` + `pyproject.toml` | `uv sync`, `uv run …` |
| LLM runtime | Ollama | `ollama` Python client |
| Embeddings | `nomic-embed-text` | Configurable |
| Chat model | `llama3.2` (3B) | Configurable; try `qwen2.5`/`llama3.1:8b` for quality |
| Vector store | SQLite + NumPy (v0.1) → `sqlite-vec` (later) | Keep it inspectable |
| CLI | `typer` | |
| Tests | `pytest` | Mock Ollama in unit tests |
| Lint/format | `ruff` | `ruff check` + `ruff format` |
| MCP server | official `mcp` Python SDK | Phase 5 |

## Architecture

```
docs/ (Markdown)
   │
   ▼
[1] ingest  ──► load files, keep path + heading hierarchy as metadata
   │
   ▼
[2] chunk   ──► Markdown-aware splitting (by headings, then size), with overlap
   │
   ▼
[3] embed   ──► Ollama embeddings, batched, normalized
   │
   ▼
[4] store   ──► SQLite: chunks table (text, source, heading, hash) + vectors
   │
   ▼
[5] retrieve ─► cosine top-k  (later: hybrid BM25 + vector, re-ranking)
   │
   ▼
[6] generate ─► prompt with numbered context, streamed answer, [n] citations
```

Re-indexing is **incremental**: a file is re-embedded only if its content hash changed.

## Repository layout

```
local-docs-rag/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── Makefile
├── .env.example            # model names, paths, top_k…
├── data/
│   ├── docs/               # corpus (gitignored; fetched by script)
│   └── index.db            # SQLite index (gitignored)
├── scripts/
│   └── fetch_mcp_docs.sh   # downloads the demo corpus
├── src/local_docs_rag/
│   ├── __init__.py
│   ├── config.py           # settings from env / defaults
│   ├── ingest.py           # load documents
│   ├── chunking.py         # Markdown-aware chunker
│   ├── embeddings.py       # Ollama embedding client
│   ├── store.py            # SQLite persistence + vector search
│   ├── retrieve.py         # retrieval strategies
│   ├── generate.py         # prompt building + answer streaming
│   ├── cli.py              # `rag index`, `rag ask`, `rag chat`
│   └── mcp_server.py       # Phase 5
├── evals/
│   ├── questions.jsonl     # {"question", "expected_sources", "reference_answer"}
│   └── run_eval.py
└── tests/
```

## Commands

```bash
uv sync                                  # install deps
ollama pull nomic-embed-text llama3.2    # local models
./scripts/fetch_mcp_docs.sh              # get demo corpus into data/docs
uv run rag index data/docs               # build / update the index
uv run rag ask "How does tool discovery work in MCP?"
uv run rag chat                          # interactive mode
make test                                # pytest
make lint                                # ruff
make eval                                # retrieval + answer metrics
```

## Configuration (env vars, with defaults)

```
RAG_EMBED_MODEL=nomic-embed-text
RAG_CHAT_MODEL=llama3.2
RAG_DOCS_DIR=data/docs
RAG_INDEX_PATH=data/index.db
RAG_CHUNK_SIZE=800          # characters
RAG_CHUNK_OVERLAP=150
RAG_TOP_K=4
OLLAMA_HOST=http://localhost:11434
```

## Evaluation

`evals/questions.jsonl` holds 20–40 hand-written questions about the corpus, each with the
file(s) where the answer lives and a short reference answer.

Metrics reported by `make eval`:
- **Hit rate @k:** expected source appears in the top-k retrieved chunks.
- **MRR:** mean reciprocal rank of the first correct source.
- **Answer faithfulness (later):** LLM-as-judge checks the answer is supported by the context.
- **Latency:** p50 / p95 for retrieve and generate.

Keep a results table in `README.md` showing how each phase moved the numbers.

## Roadmap

- [x] **v0.1 Baseline:** ingest Markdown, fixed-size chunking, embeddings, SQLite store,
      cosine top-k, cited answers, CLI (`index`, `ask`, `chat`). Unit tests.
- [ ] **v0.2 Better chunks:** Markdown-aware chunking by headings; heading path stored as
      metadata and shown in citations; incremental re-indexing by content hash.
- [x] **v0.3 Evals:** question set + `make eval` (hit rate, MRR, latency). Record baseline.
- [ ] **v0.4 Better retrieval:** hybrid search (BM25 + vector), optional re-ranking;
      compare against baseline.
- [ ] **v0.5 MCP server:** expose `search_docs(query, k)` and `ask_docs(question)` tools via
      the MCP Python SDK; document how to plug it into Claude Desktop / Claude Code.
- [ ] **v0.6 Polish:** README with architecture diagram, demo GIF, results table.

## Coding conventions

- Type hints on all public functions; small pure functions where possible.
- No network calls in unit tests: mock the Ollama client.
- Log with `logging`, not `print` (except CLI output).
- Errors: clear messages when Ollama is not running or a model is missing.
- Docstrings in English; keep comments for the *why*, not the *what*.

## Definition of done (for every change)

1. `make lint` and `make test` pass.
2. If retrieval/prompting changed: `make eval` run and numbers noted.
3. README updated if behaviour or commands changed.
4. Roadmap checkbox ticked when a phase is complete.
