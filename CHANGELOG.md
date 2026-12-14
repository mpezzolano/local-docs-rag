# Changelog

All notable changes to this project are listed here, newest first.

## Unreleased

### Added
- **Per-query traces.** Each answer records the time spent in embedding, search and generation,
  plus the retrieved passages with their scores. Shown with `rag ask --trace`, in a Details panel in
  the web interface, and as a `trace` event in `/api/ask`.
- **Near-miss evaluation.** 14 questions that sound like MCP questions but are not answered by the
  documents, each checked against the corpus. Questions are labelled `answerable`, and the runner
  reports score distributions by kind and abstention rates (`--answers`).
- **Web interface** (`rag serve`): streamed answers, clickable sources and a page per question.
- **MIT license.**

### Changed
- The web page and its title are named **LocalCite**. The package and repository keep the name
  `local-docs-rag`.
- The web interface text is in English.
- `nomic-embed-text` task prefixes are applied when indexing documents and embedding queries.

### Fixed
- The MCP fetch script keeps only the latest protocol version, so near-duplicate passages no
  longer fill the top results.

## 0.1.0

- Baseline: Markdown ingestion, fixed-size chunks, Ollama embeddings, SQLite store, cosine top-k,
  cited answers and the `rag index`, `rag ask` and `rag chat` commands.
