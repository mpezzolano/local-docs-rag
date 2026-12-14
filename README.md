# local-docs-rag

A fully local Retrieval-Augmented Generation (RAG) system that answers questions about a
folder of Markdown documentation **and cites its sources**. It runs entirely on your machine
with [Ollama](https://ollama.com): no paid APIs, no data leaves your computer.

The demo corpus is the official [Model Context Protocol](https://modelcontextprotocol.io)
documentation and specification.

> Status: **v0.1 baseline + v0.3 evals**, plus a web interface and per-query traces
> (fixed-size chunks, cosine top-k, cited answers, `make eval`). See the roadmap in
> [CLAUDE.md](CLAUDE.md).

## How it works

```
docs/ ─► ingest ─► chunk ─► embed (Ollama) ─► SQLite ─► cosine top-k ─► LLM answer with [n] citations
```

## Quickstart

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
uv sync                                   # install dependencies
ollama pull nomic-embed-text              # embedding model
ollama pull llama3.2                      # chat model
./scripts/fetch_mcp_docs.sh               # download the MCP docs into data/docs/mcp
uv run rag index                          # build the index (data/index.db)
uv run rag ask "How does tool discovery work in MCP?"
uv run rag ask "What are MCP resources?" --trace   # also show timings and scores
uv run rag chat                           # interactive mode
uv run rag serve                          # web interface at http://localhost:8000
```

Ollama must be running for `ask`, `chat` and `serve`. If it is not, start it with
`brew services start ollama`.

Example output shape:

```
Clients discover tools by sending a tools/list request [1] ...

Sources:
  [1] mcp/specification/server/tools.mdx (chunk 3, score 0.812)
```

## Web interface

`uv run rag serve` opens a page at http://localhost:8000 (use `--port` to change it):

- Type a question and the answer streams in as it is generated.
- Each answer lists its sources. Click a source to open the original file.
- A **Details** panel under each answer shows the time spent in each stage (embedding the
  question, searching the index, generating the answer) and the retrieved passages with their
  scores.

The same information is available in the terminal with `--trace`:

```
Trace (total 17014 ms)
  Stages
    embed_query        117.4 ms
    search              96.1 ms
    generate         16800.3 ms
  Retrieved passages
    [1] mcp/specification/server/resources.mdx · chunk 0 · score 0.757
```

## Configuration

Copy `.env.example` to `.env` to change models, paths, chunk size or `top_k`.

## Development

```bash
make test     # pytest (Ollama is mocked, no network needed)
make lint     # ruff check + format check
make eval     # retrieval metrics on the eval set (needs Ollama and an index)
```

## Results

Measured with `make eval` on 32 in-scope questions from [evals/questions.jsonl](evals/questions.jsonl)
(plus 3 out-of-scope questions the system should refuse). A hit means a chunk from one of the
expected source files was retrieved. MacBook, `nomic-embed-text` + `llama3.2` (3B).

| Version | Change | Hit@1 | Hit@4 | Hit@10 | MRR@10 | Out-of-scope refused |
|---|---|---|---|---|---|---|
| v0.1 | Baseline: 800/150 char chunks, cosine top-4 | 0.56 | 0.88 | 0.97 | 0.704 | 2/3 |
| v0.3 | nomic task prefixes (`search_query:` / `search_document:`) | **0.69** | 0.88 | 0.97 | **0.788** | 2/3 |

Latency (v0.3): retrieve p50 36 ms; generate p50 ~3.3 s, p95 ~9 s.

### Near-miss questions (abstention baseline)

The eval set also has 14 **near-miss** questions: they sound like MCP questions (pricing, SDK
benchmarks, method names that do not exist, roadmap dates) but the documents do not answer them.
Each one was checked against the corpus before it was added. Every answerable question keeps its
source; near-miss and off-topic questions are labelled `answerable: false`.

Top-passage similarity by question kind (retrieval only, no answers generated):

| Kind | n | min | median | max |
|---|---|---|---|---|
| answerable | 32 | 0.707 | 0.782 | 0.853 |
| near-miss | 14 | 0.667 | 0.716 | 0.787 |
| off-topic | 3 | 0.560 | 0.574 | 0.787 |

Only 2 of 14 near-miss questions score above the answerable median, so the scores separate the
groups better than a single off-topic example suggested, but they still overlap at the top.

Abstention with `llama3.2` (3B), measured with `--answers`:

| Metric | Result |
|---|---|
| Near-miss questions answered with "I don't know" | 14/14 |
| Off-topic questions refused | 2/3 |
| Answerable questions refused (false refusals) | 1/32 to 2/32 across two runs |

The false-refusal count moves between runs because the chat model samples its answers. The
refusal check looks for the phrase "I don't know" in the answer.

Run `uv run python evals/run_eval.py` for retrieval and score distributions, and add `--answers`
for abstention. Answer generation makes each run much slower, and retrieval latency rises during it
because Ollama swaps models in memory; use the retrieval-only run for latency numbers.
