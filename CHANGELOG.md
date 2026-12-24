# Changelog

## Unreleased

### Changed

- BM25 drops the query terms that occur in no chunk and retries, so a single
  unknown word no longer empties the result set. Relaxation is skipped for
  explicit boolean queries, for queries with fewer than three terms, and when
  half or more of the terms would be dropped; queries whose terms all exist are
  ranked exactly as before.
- Added `benchmarks/quality.py`, which measures Recall@10, MRR, and nDCG@10
  against a generated corpus with known ground truth.

### Fixed

- `AND`, `OR`, and `NOT` were removed as stopwords before the boolean check ran,
  so an explicit `OR` query was silently treated as `AND`.

## 0.2.0

### Added

- Document-path filters (`--doc-prefix`, `--exclude-doc`) and inclusive
  `--min-score` for BM25 and dense search.
- Per-query document filters in `queries.jsonl` (`doc_prefix`, `exclude_docs`).
- `local-hybrid-rrf eval` command with text and JSON output.
- `--format json`, `--snippets`, and `--version` options.
- `index --recreate` and `rebuild --embeddings` (with `--prune`).
- FTS5 snippets with `[term]` highlights.
- `SPEC.md`, `CONTRIBUTING.md`, `SECURITY.md`, CI workflow, and a benchmark script.
- Porter stemming, stopword removal, and AND-default BM25 queries.
- Automatic FTS5 rebuild and stale chunk/embedding cleanup.

### Changed

- `DenseIndex` auto-detects the embedder stored in index metadata.
- Mixed-model and dimension mismatches are filtered during dense search.

### Fixed

- `k_dense` is now used for hybrid retrieval depth.
- `index_documents` normalizes document paths to POSIX separators.
- `resolve_embedder` raises a clear error when a non-hashing model is requested
  without `sentence-transformers`.

## 0.1.0

Initial release with BM25, dense embeddings, RRF fusion, incremental indexing,
evaluation, CLI, and the demo.