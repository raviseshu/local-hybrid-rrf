# Specification: Local Hybrid Search Engine (BM25 + Dense Vector RRF)

Version: 0.2.0  
Status: Implemented  
Scope: Local Python package for indexing and searching a corpus of Markdown, text,
and PDF files with lexical, dense, and fused retrieval.

## 1. Purpose and scope

This specification defines the behavior, data model, APIs, command-line interface,
evaluation protocol, and quality requirements for `local-hybrid-rrf`.

Non-goals:

- No remote services, hosted vector databases, or network dependency at query time.
- No distributed execution or multi-process locking.
- No model training or fine-tuning.
- No query-time cross-encoder reranking (the fused ranking is the final ranking).

## 2. Definitions

- **Document**: a single supported source file relative to the indexed docs root.
- **Chunk**: a contiguous, overlapping slice of a document, stored as one row.
- **Retriever**: BM25 or dense cosine similarity over chunks.
- **Fusion**: Reciprocal Rank Fusion (RRF) over per-retriever rankings.
- **Relevant set**: the set of chunk IDs or document paths associated with a query.

## 3. Functional requirements

### 3.1 Ingestion (FR-INGEST)

FR-INGEST-1: Supported formats are `.md`, `.markdown`, `.txt`, `.text`, and `.pdf`.  
FR-INGEST-2: PDF text is extracted lazily with `pypdf`; missing `pypdf` raises a
clear `RuntimeError` only when a PDF is encountered.  
FR-INGEST-3: Documents are split into overlapping chunks with configurable
`chunk_size` (default 1200 characters) and `overlap` (default 200 characters).  
FR-INGEST-4: Chunking prefers paragraph boundaries, then sentence boundaries,
and hard-splits any window that remains too long.  
FR-INGEST-5: Each document is tracked by SHA-256 content hash, mtime, and size.
Unchanged files are skipped.  
FR-INGEST-6: Modified files are re-chunked and re-embedded atomically:
old chunks, FTS rows, embeddings, and file metadata are replaced in one
transaction.  
FR-INGEST-7: Removed files are deleted from all tables, including embeddings.  
FR-INGEST-8: Document paths are stored with POSIX separators.  
FR-INGEST-9: A `recreate` option drops and rebuilds all tables before indexing.  
FR-INGEST-10: Per-file failures are collected and reported without aborting the run.  
FR-INGEST-11: The ALL-CAPS identifiers in text are protected from being glued to
adjacent tokens (for example a Markdown heading).

### 3.2 BM25 retrieval (FR-BM25)

FR-BM25-1: BM25 is implemented with SQLite FTS5 and the `bm25()` ranking
function.  
FR-BM25-2: The FTS5 tokenizer is `porter unicode61 remove_diacritics 2`.  
FR-BM25-3: Queries remove English stopwords before matching, except for the
boolean operators `AND`, `OR`, and `NOT`.  
FR-BM25-4: Ordinary terms are combined with implicit AND.  
FR-BM25-5: Explicit `AND`, `OR`, and `NOT` operators are preserved.  
FR-BM25-6: ALL-CAPS identifiers (for example `ERR_CONN_RESET`) are quoted as
phrase tokens.  
FR-BM25-7: When an AND query returns no rows, the terms that occur in no chunk
are dropped and the query is retried, so one unknown word cannot empty the
result set. Relaxation is skipped for explicit boolean queries, for queries with
fewer than three terms, and when half or more of the terms would be dropped.
Strict matches are unaffected.  
FR-BM25-8: Search supports document-path prefix filters, exclusion filters, and
an inclusive minimum score.  
FR-BM25-9: `rebuild` reconstructs the FTS5 table from `chunks`.  
FR-BM25-10: The FTS5 table is rebuilt automatically when its row count differs
from `chunks`.

### 3.3 Dense retrieval (FR-DENSE)

FR-DENSE-1: Dense embeddings are L2-normalized and stored as float32 BLOBs.  
FR-DENSE-2: The default embedder is `all-MiniLM-L6-v2`; a deterministic hashing
embedder is available as `hashing`.  
FR-DENSE-3: Embedder selection is persisted in the `meta` table under
`embedder_model`.  
FR-DENSE-4: `DenseIndex` auto-detects the stored embedder when no model is
provided.  
FR-DENSE-5: Cosine similarity is used for scoring.  
FR-DENSE-6: Search filters by embedder model and vector dimension to avoid
mixing incompatible embeddings.  
FR-DENSE-7: Search supports document-path prefix filters, exclusion filters, and
an inclusive minimum score.  
FR-DENSE-8: `rebuild_embeddings` re-embeds every chunk for a selected model and
updates metadata.  
FR-DENSE-9: If `sentence-transformers` is unavailable, an explicit non-hashing
model raises a clear `RuntimeError`.

### 3.4 Fusion (FR-FUSION)

FR-FUSION-1: RRF score is `sum(1 / (k + rank))` with default `k = 60`.  
FR-FUSION-2: Weights can scale each retriever's contribution.  
FR-FUSION-3: Tie-breaking is by descending RRF score, then descending best
single-retriever contribution, then chunk ID.  
FR-FUSION-4: The fused result is deterministic for identical inputs.  
FR-FUSION-5: Each fused item reports `chunk_id`, `rrf_score`, `ranks`,
`scores`, and `source`.

### 3.5 Evaluation (FR-EVAL)

FR-EVAL-1: Metrics are Recall@k, MRR, and nDCG@10.  
FR-EVAL-2: Relevant items may be chunk IDs or document paths.  
FR-EVAL-3: Document paths are resolved to chunk IDs using exact and prefix
matching.  
FR-EVAL-4: Queries may carry per-query document filters.  
FR-EVAL-5: Modes are `bm25`, `dense`, `hybrid`, and `all`.  
FR-EVAL-6: Hybrid retrieval fetches `k_dense` candidates from each retriever
(default `top_k * 3`) and fuses to `top_k`.  
FR-EVAL-7: Output is a text table by default and JSON on request.

### 3.6 Command-line interface (FR-CLI)

FR-CLI-1: Commands: `index`, `search`, `stats`, `rebuild`, `eval`.  
FR-CLI-2: `index` supports `--docs`, `--db`, `--chunk-size`, `--chunk-overlap`,
`--model`, `--recreate`.  
FR-CLI-3: `search` supports `--db`, `--mode`, `--top-k`, `--rrf-k`, `--model`,
`--show-scores`, `--doc-prefix`, `--exclude-doc`, `--min-score`, `--format`,
`--snippets`.  
FR-CLI-4: `stats` supports `--db`, `--model`, `--format`.  
FR-CLI-5: `rebuild` supports `--db`, `--embeddings`, `--model`, `--batch-size`,
`--prune`.  
FR-CLI-6: `eval` supports `--db`, `--queries`, `--mode`, `--top-k`,
`--retrieval-k`, `--rrf-k`, `--dense-weight`, `--model`, `--format`.  
FR-CLI-7: Global `--version` reports the package version.  
FR-CLI-8: Text output uses exit code 0 on success, 2 on usage/runtime errors,
and 1 when indexing reports file errors.  
FR-CLI-9: JSON output is machine-parseable and deterministic in key order.  
FR-CLI-10: Snippets use FTS5 highlights (`[term]`).

### 3.7 Packaging and quality (FR-PKG)

FR-PKG-1: The package is installable with `pip install -e .`.  
FR-PKG-2: Optional extras `dense`, `pdf`, `all`, and `dev` are defined.  
FR-PKG-3: A console script `local-hybrid-rrf` is provided.  
FR-PKG-4: The package version is tracked in `pyproject.toml` and `src/__init__.py`.  
FR-PKG-5: All changes must keep `pytest` green.

## 4. Data model

### 4.1 Tables

- `files(path TEXT PRIMARY KEY, sha256 TEXT, mtime REAL, size INTEGER)`
- `chunks(chunk_id INTEGER PRIMARY KEY, doc_path TEXT, doc_sha256 TEXT,
  chunk_index INTEGER, text TEXT, token_count INTEGER, char_start INTEGER,
  UNIQUE(doc_path, chunk_index))`
- `chunks_fts USING fts5(text, text_u UNINDEXED, tokenize = "porter unicode61 remove_diacritics 2")`
- `embeddings(chunk_id INTEGER PRIMARY KEY, model TEXT, embedder_version TEXT,
  dim INTEGER, vector BLOB)`
- `meta(key TEXT PRIMARY KEY, value TEXT)`

### 4.2 Invariants

- `chunks_fts` row IDs equal `chunks.chunk_id`.
- `chunks_fts` row count equals `chunks` row count.
- Each embedding row references an existing chunk.
- `meta.embedder_model` names the model used by the current dense index.

## 5. Non-functional requirements

- NFR-1: No network access is required for hashing, BM25, or evaluation.
- NFR-2: Indexing and search are deterministic for identical inputs.
- NFR-3: The package runs on Python 3.10 or newer.
- NFR-4: SQLite FTS5 must be available.
- NFR-5: Tests must not download models; use the hashing embedder.
- NFR-6: A full test run completes in under 60 seconds on a modern laptop.
- NFR-7: Search results are returned without loading the full embedding matrix
  beyond the current index size (the full matrix is loaded once per search).
- NFR-8: Paths are handled in a cross-platform manner.

## 6. Acceptance criteria

- AC-1: `pytest` passes with zero failures.
- AC-2: `python demo.py` prints BM25, Dense, and Hybrid metrics of 1.0000 on
  the bundled corpus.
- AC-3: Modified and removed documents do not leave stale BM25 results.
- AC-4: Exact identifiers such as `ERR_CONN_RESET` retrieve the correct document.
- AC-5: A paraphrase query retrieves the correct document through dense search.
- AC-6: `local-hybrid-rrf --version` reports the package version.
- AC-7: `local-hybrid-rrf eval --format json` emits parseable JSON.
- AC-8: `local-hybrid-rrf index --recreate` removes documents absent from the
  current corpus.
- AC-9: `local-hybrid-rrf rebuild --embeddings` refreshes all vectors and
  metadata.
- AC-10: Document filters restrict search results correctly.

## 7. Test map

- `tests/test_engine.py` covers chunking, incremental indexing, stale removal,
  identifiers, paraphrase retrieval, unknown-term relaxation, RRF, evaluation,
  filters, rebuild, recreate, CLI JSON, and version consistency.
- Benchmarks are optional: `benchmarks/benchmark.py` for latency and
  `benchmarks/quality.py` for Recall@10, MRR, and nDCG@10 on a generated corpus.

## 8. Limitations

- Only one embedding vector is stored per chunk. Switching embedders replaces
  the vectors for the selected model.
- PDF extraction quality depends on `pypdf`.
- The hashing embedder is lexical only and is not semantically strong.
- FTS5 is required; some custom SQLite builds may disable it.

## Additional Features (v0.2.1)

- Query expansion via built-in synonym map (--expand).
- In-memory query-embedding cache in DenseIndex.
- Dense/BM25 offset pagination and --group-by-doc.
- --explain output with rank/score breakdown.
- Output formats: text, JSON, JSONL; --output file support.


## Edge Cases

- Empty corpus: search returns no results; stats show zero chunks.
- Empty query: BM25 returns no hits; dense returns all-zero scores filtered by min_score.
- Zero-vector embeddings: cosine similarity treated as 0, not NaN.
- Missing optional deps: clear RuntimeError with install hint.
- Corrupt DB: schema ensured on open; missing meta falls back to default model.
- Large files: --max-file-size skips oversized files.
- Duplicate content: SHA-256 incremental skip.
- Model mismatch: dense search filters by model when possible.
