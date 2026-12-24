# Local Hybrid Search Engine

**BM25 + dense vectors, fused with RRF — in a single SQLite file, on your machine.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/storage-SQLite%20FTS5-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![No cloud](https://img.shields.io/badge/cloud-none-lightgrey)

A local-first hybrid search engine in Python. It runs lexical **BM25** (SQLite
FTS5) and semantic **dense embeddings** side by side, then fuses both rankings
with **Reciprocal Rank Fusion**. Everything is CPU-only and offline: no Docker,
no vector database, no API keys.

```text
                    ┌──────────────────────┐
  query ───────────►│  BM25  (SQLite FTS5) │──┐
                    └──────────────────────┘  │    ┌─────┐
                                              ├───►│ RRF │───► ranked chunks
                    ┌──────────────────────┐  │    └─────┘
  query ───────────►│  dense embeddings    │──┘
                    └──────────────────────┘
```

Full behavior and acceptance criteria live in [SPEC.md](SPEC.md).

---

## Contents

- [Why hybrid search?](#why-hybrid-search)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command reference](#command-reference)
- [Python API](#python-api)
- [How it works](#how-it-works)
- [Evaluating quality](#evaluating-quality)
- [Benchmarking](#benchmarking)
- [Project layout](#project-layout)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---

## Why hybrid search?

Each retriever is good at exactly what the other one misses.

| Retriever | Strong at | Weak at |
| --- | --- | --- |
| **BM25** (lexical) | Exact identifiers, error codes, function names, acronyms, rare terms | Paraphrases, synonyms, conceptual queries |
| **Dense** (semantic) | Meaning, synonyms, questions phrased differently from the text | Rare keywords, codes, and exact strings |
| **RRF** (fusion) | Combining both *without* fragile score normalization | — |

RRF scores a document by its **rank** in each list, so a BM25 score of `-8.5`
and a cosine similarity of `0.86` can be combined without rescaling:

```text
RRF(d) = Σ  1 / (k + rank_r(d))
        r
```

`k` (default `60`) is a smoothing constant that stops one outlier rank from
dominating the result. Ties break deterministically, so output is reproducible.

## Features

- **Incremental ingestion** of Markdown, plain text, and PDF. SHA-256 content
  hashes mean unchanged files are skipped, and deleted files are dropped from
  the index along with their vectors.
- **One file of storage.** Document metadata, chunks, the FTS5 index, and
  `float32` embeddings all live in a single SQLite database — copy it, back it
  up, or delete it.
- **BM25** with Porter stemming, stopword removal, and quoted ALL-CAPS
  identifiers (for example `ERR_CONN_RESET`), so exact codes stay intact.
  Queries whose words are unknown are relaxed instead of returning nothing.
- **Dense retrieval** with `sentence-transformers` (default
  `all-MiniLM-L6-v2`) or a dependency-free **hashing embedder** for offline runs
  and CI.
- **Deterministic RRF fusion** with a configurable `k` and stable tie-breaking.
- **Built-in evaluation** reporting Recall@10, MRR, and nDCG@10 for BM25-only,
  dense-only, and hybrid retrieval, so a change can be measured instead of
  assumed.
- **Filters, JSON output, and snippets** for scripting the CLI.
- Optional PDF support via `pypdf`. No other services required.

## Requirements

| Requirement | Notes |
| --- | --- |
| Python 3.10+ | |
| SQLite with FTS5 | Included in standard CPython builds. Check with `python -c "import sqlite3; print(sqlite3.sqlite_version)"` |
| NumPy | Installed as a core dependency |
| `sentence-transformers` | Optional — needed for real dense models |
| `pypdf` | Optional — needed for PDF input |

Commands below are shown for Windows PowerShell. On macOS and Linux the same
commands work with the usual path and activation differences (`rm -f` instead of
`Remove-Item`, `.venv/bin/activate` instead of `.\.venv\Scripts\Activate.ps1`).

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[all]"
```

`[all]` pulls in the dense model runtime and PDF support. Pick a smaller set if
you only need part of it:

| Install | What you get |
| --- | --- |
| `pip install -e .` | BM25 + hashing embedder only |
| `pip install -e ".[dense]"` | Adds `sentence-transformers` |
| `pip install -e ".[pdf]"` | Adds `pypdf` |
| `pip install -e ".[all]"` | Both of the above |
| `pip install -e ".[dev]"` | Adds `pytest` |

You can also run the modules without installing anything:

```powershell
python -m src.cli --help
python demo.py
```

## Quick start

**1. Put your documents in `docs/`** (`.md`, `.txt`, or `.pdf`). The repository
ships with a small sample corpus, so you can skip this step to try it out.

**2. Build the index.** The default embedder is MiniLM, which downloads on first
use. For a fast offline run, use the hashing embedder instead:

```powershell
python -m src.cli index --docs docs --db data/index.sqlite --model hashing
```

**3. Search.** Hybrid is the default mode:

```powershell
python -m src.cli search "why does KV cache memory spike with long context" --db data/index.sqlite
```

```text
1. [0.0328] kv_cache.md (chunk 0)
   # KV Cache  During autoregressive inference the KV cache stores keys and values for every previous token. With long context the KV cache memory grows linearly, so GPU memory usage spikes and prefill latency increases. Paged attention and KV cache eviction reduce memory pressure.

2. [0.0161] network_errors.md (chunk 0)
   # Network Errors  ERR_CONN_RESET indicates the remote host reset the connection...
```

Add `--show-scores` to see the raw per-retriever numbers behind each fused rank:

```text
1. [0.0328] kv_cache.md (chunk 0)
   scores: bm25=-8.5679  dense=0.8568
```

**4. Compare retrievers.** Switch with `--mode bm25`, `--mode dense`, or
`--mode hybrid`, and add `--show-scores` to see the raw numbers:

```powershell
python -m src.cli search "ERR_CONN_RESET" --db data/index.sqlite --mode bm25 --show-scores
```

**5. Inspect the index:**

```powershell
python -m src.cli stats --db data/index.sqlite
```

**6. Measure quality** against a labeled query set:

```powershell
python -m src.eval --db data/index.sqlite --queries data/queries.jsonl
```

### Run the demo

`demo.py` writes a sample corpus and query set, indexes it with the hashing
embedder, prints fused results, and runs the three-way evaluation. Start from a
clean database so the numbers are reproducible:

```powershell
Remove-Item data/index.sqlite -ErrorAction SilentlyContinue
python demo.py
```

It ends with a comparison of all three modes:

```text
Mode         | Recall@10 |    MRR |  nDCG@10
--------------------------------------------
BM25 Only    |    1.0000 | 1.0000 |   1.0000
Dense Only   |    1.0000 | 1.0000 |   1.0000
Hybrid RRF   |    1.0000 | 1.0000 |   1.0000
```

That set is small and intentionally easy — it is a smoke test, not a quality
measurement. See [Evaluating quality](#evaluating-quality) for the harder one.

---
## Command reference

All commands are available as `python -m src.cli <command>` or, after
`pip install -e .`, as `local-hybrid-rrf <command>`.

```text
local-hybrid-rrf {index,search,stats,rebuild,eval}
```

### `index` — build or update the index

```powershell
python -m src.cli index --docs docs --db data/index.sqlite
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--docs` | `./docs` | Folder to scan |
| `--db` | `./data/index.sqlite` | Database to write |
| `--chunk-size` | `1200` | Target chunk length in characters |
| `--chunk-overlap` | `200` | Characters shared by consecutive chunks |
| `--model` | `all-MiniLM-L6-v2` | Embedder; use `hashing` for an offline fallback |
| `--recreate` | off | Drop all chunks, embeddings, and file records first |
| `--include` | — | Glob include pattern (repeatable) |
| `--exclude` | — | Glob exclude pattern (repeatable) |
| `--max-file-size` | `0` | Skip files larger than this many bytes (`0` = no limit) |
| `--batch-size` | `32` | Embedding batch size |
| `--dry-run` | off | Report what would change without writing |

Re-indexing is incremental: files whose SHA-256 hash has not changed are
skipped, changed files are re-chunked atomically, and files that disappeared
from disk are removed from the index.

Chunking prefers paragraph and sentence boundaries, and hard-splits overly long
lines so no content is silently dropped.

### `search` — query the index

```powershell
python -m src.cli search "ERR_CONN_RESET" --db data/index.sqlite --mode bm25 --show-scores
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `query` | — | Search query (positional) |
| `--db` | `./data/index.sqlite` | Database to search |
| `--mode` | `hybrid` | `bm25`, `dense`, or `hybrid` |
| `--top-k` | `5` | Results to return |
| `--rrf-k` | `60` | RRF smoothing constant |
| `--model` | from index | Override the stored embedder |
| `--show-scores` | off | Print per-retriever scores |
| `--doc-prefix` | — | Restrict to a document path prefix (repeatable) |
| `--exclude-doc` | — | Exclude a document or directory prefix (repeatable) |
| `--min-score` | — | Keep results at or above this score (inclusive) |
| `--format` | `text` | `text`, `json`, or `jsonl` |
| `--output` | — | Write results to a file instead of stdout |
| `--offset` | `0` | Skip the first N results (paging) |
| `--group-by-doc` | off | At most one chunk per document |
| `--snippets` | off | Print FTS5 snippets with `[term]` highlights |
| `--highlight` | off | Wrap query terms in brackets in the output |
| `--explain` | off | Show ranks, scores, and the RRF contribution |
| `--expand` | off | Expand the query with local synonyms |

BM25 scores are **negative**, so higher (less negative) is better. `--min-score`
compares against the score the active mode produces: the BM25 score in `bm25`
mode, cosine similarity in `dense` mode.

**Filtering and JSON output:**

```powershell
python -m src.cli search "chunking" --db data/index.sqlite --mode bm25 `
  --doc-prefix guides --exclude-doc notes --min-score -10 `
  --format json --snippets
```

Each JSON item contains `chunk_id`, `doc_path`, `chunk_index`, `text`, `score`,
`rrf_score`, `ranks`, `scores`, `source`, and `snippet`.

### `stats` — inspect the index

```powershell
python -m src.cli stats --db data/index.sqlite
```

Reports the document count, chunk count, FTS5 row count, embedding count, the
stored embedder name, and a per-document chunk breakdown. Supports
`--format json` and `--output`.

### `rebuild` — repair or re-embed

```powershell
python -m src.cli rebuild --db data/index.sqlite
python -m src.cli rebuild --db data/index.sqlite --embeddings --model all-MiniLM-L6-v2 --prune
```

| Flag | Purpose |
| --- | --- |
| `--embeddings` | Also re-embed every chunk (otherwise FTS5 only) |
| `--model` | Embedder to use; requires `--embeddings` |
| `--batch-size` | Embedding batch size (default `64`) |
| `--prune` | Delete vectors belonging to other models; requires `--embeddings` |

### `eval` — measure retrieval quality

```powershell
python -m src.cli eval --db data/index.sqlite --queries data/queries.jsonl
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--db` | required | Index to evaluate |
| `--queries` | required | JSONL query set |
| `--mode` | `all` | `all`, `bm25`, `dense`, or `hybrid` |
| `--top-k` | `10` | Cutoff for the metrics |
| `--retrieval-k` | `top-k * 3` | Candidates per retriever before fusion |
| `--rrf-k` | `60` | RRF smoothing constant |
| `--dense-weight` | `1.0` | Weight applied to the dense contribution |
| `--format` | `text` | `text` or `json` |
| `--output` | — | Write the table to a file |

## Python API

```python
from src.bm25_index import BM25Index
from src.dense_index import DenseIndex
from src.rrf import reciprocal_rank_fusion

bm25 = BM25Index("data/index.sqlite")
dense = DenseIndex("data/index.sqlite")  # auto-detects the stored embedder

bm_hits = bm25.search("ERR_CONN_RESET", top_k=20)
de_hits = dense.search("ERR_CONN_RESET", top_k=20)

fused = reciprocal_rank_fusion(
    [
        [{"chunk_id": hit.chunk_id, "score": hit.score} for hit in bm_hits],
        [{"chunk_id": hit.chunk_id, "score": hit.score} for hit in de_hits],
    ],
    k=60,
    top_k=5,
)

for item in fused:
    print(item["chunk_id"], item["rrf_score"], item["source"])
```

Each fused item contains `chunk_id`, `rrf_score`, `ranks`, `scores`, and
`source`. `DenseIndex` reads the embedder name from database metadata, so
opening a hashing index does not trigger a MiniLM download.

Both index classes accept `doc_prefix`, `exclude_docs`, and `min_score`
arguments on `search()` for the same filtering the CLI exposes.

## How it works

| Stage | What happens |
| --- | --- |
| **Ingestion** | Supported files are read (PDF text via `pypdf`), split into overlapping chunks, and embedded. Each file is processed in one transaction, so its old chunks, FTS entries, and vectors are replaced atomically. |
| **BM25** | Chunks live in an FTS5 table with a Porter tokenizer. Queries drop stopwords and combine terms with AND; explicit `OR`/`AND`/`NOT` are preserved. ALL-CAPS tokens are quoted so identifiers are neither split nor stemmed. If an AND query matches nothing, the terms that occur in no chunk are dropped and the query is retried. |
| **Dense** | Embeddings are L2-normalized `float32` BLOBs. Search uses cosine similarity and filters by model and dimension, so vectors from two embedders are never mixed. |
| **RRF** | Each retriever contributes `1 / (k + rank)`; the final score is the sum. Ties break by the best single-retriever contribution and then chunk ID, which keeps output deterministic. |
| **Evaluation** | The harness runs each mode over the query set and averages Recall@10, MRR, and nDCG@10. |

## Evaluating quality

A query set is JSONL, one object per line:

```json
{"query": "why does KV cache memory spike with long context", "relevant": ["kv_cache.md"]}
```

`relevant` holds document paths relative to the indexed docs root (for example
`kv_cache.md` or `subdir/note.md`) or chunk IDs; `relevant_docs` is accepted as
an alias. Per-query `doc_prefix` and `exclude_docs` keys apply document filters
for that query only.

Documents with no relevant chunks score `0` for that query, so keep the
judgments aligned with how the corpus is chunked.

| Metric | Meaning |
| --- | --- |
| **Recall@k** | Fraction of relevant chunks retrieved in the top k |
| **MRR** | Reciprocal rank of the first relevant chunk |
| **nDCG@10** | Ranked DCG normalized by the ideal DCG (binary relevance) |

The bundled `data/queries.jsonl` is a four-document acceptance set and is
saturated at `1.0000` for every mode — useful as a smoke test, useless for
telling one retrieval change from another.

For that, `benchmarks/quality.py` generates a deterministic corpus with topical
sibling documents that share vocabulary, plus queries with known ground truth:

```powershell
python benchmarks/quality.py
python benchmarks/quality.py --docs-per-topic 10 --seed 7 --format json
```

It reports Recall@10, MRR, and nDCG@10 per mode, along with the share of queries
that return no BM25 results at all.

## Benchmarking

```powershell
python benchmarks/benchmark.py --documents 200 --repeats 5
```

This builds a temporary corpus, indexes it with the hashing embedder by default,
and reports indexing throughput plus BM25, dense, and hybrid search latency. Use
`--model` to benchmark a real embedder; the hashing embedder is the right choice
for CI and quick comparisons.

## Project layout

```text
local-hybrid-rrf/
├── data/
│   ├── index.sqlite          # generated: chunks, FTS5, metadata, embeddings
│   └── queries.jsonl         # sample evaluation set (regenerated by demo.py)
├── docs/                     # sample Markdown corpus
├── src/
│   ├── doc_filters.py        # shared document path filters
│   ├── ingest.py             # chunking, PDF/text extraction, SHA-256 sync
│   ├── bm25_index.py         # FTS5 schema, query sanitization, BM25 search
│   ├── dense_index.py        # embedder loading, cosine search, model metadata
│   ├── query_expansion.py    # local synonym expansion for --expand
│   ├── rrf.py                # reciprocal rank fusion
│   ├── eval.py               # Recall@k, MRR, nDCG@10 and CLI
│   └── cli.py                # index/search/stats/rebuild/eval commands
├── tests/test_engine.py      # end-to-end regression tests
├── benchmarks/benchmark.py   # latency and throughput measurement
├── benchmarks/quality.py     # retrieval-quality measurement
├── demo.py                   # end-to-end demo
├── SPEC.md                   # specification and acceptance criteria
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
├── pyproject.toml
└── README.md
```

`data/index.sqlite` is generated and gitignored. Rebuild it with `index` after
changing chunk settings or embedders.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `sentence-transformers` is missing | Install the `dense` extra, or use `--model hashing` for a dependency-free fallback |
| PDF extraction fails | Install the `pdf` extra (`pypdf`) |
| Dense results empty after switching models | Embeddings are stored per model. Reindex with the desired embedder; `rebuild` alone refreshes FTS5 only |
| FTS results look stale | Run `rebuild`, or reindex the affected files. A chunk/FTS row-count mismatch is detected and repaired automatically when the index is opened |
| No results for a natural-language query | BM25 is lexical and uses AND. Words absent from the whole corpus are dropped automatically, but the remaining terms must still occur in the same chunk — try the exact terms, an explicit `OR` query, or hybrid/dense mode |
| Query returns nothing in `dense` mode | The index has no embeddings for the active model. Reindex, or check `stats` for the stored embedder |

## Contributing

Development setup, test commands, and review expectations are in
[CONTRIBUTING.md](CONTRIBUTING.md). Security policy: [SECURITY.md](SECURITY.md).
Release history: [CHANGELOG.md](CHANGELOG.md).

```powershell
pip install -e ".[all,dev]"
pytest
```

## License

MIT. See [LICENSE](LICENSE).
