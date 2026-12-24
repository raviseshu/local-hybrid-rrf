# Local Hybrid Search Engine (BM25 + Dense Vector RRF)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![SQLite](https://img.shields.io/badge/Storage-SQLite%20FTS5-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A lightweight, **local-first hybrid search engine** built in Python. It combines exact lexical matching (**BM25** via SQLite FTS5) with semantic similarity (**dense embeddings**) and fuses both rankings using **Reciprocal Rank Fusion (RRF)**—no Docker, no cloud vector databases, and no paid APIs required.

## Why Hybrid Search?

* **BM25 (Lexical)** excels at exact identifiers, error codes, function names, acronyms, and rare terms—but misses paraphrases and conceptual matches.
* **Dense Vectors (Semantic)** capture meaning and synonyms—but can miss exact part numbers or rare keywords.
* **Reciprocal Rank Fusion (RRF)** combines the *ranks* of both retrievers without needing brittle score normalization:

$$\text{RRF}(d) = \sum_{r \in \{\text{bm25}, \text{dense}\}} \frac{1}{k + \text{rank}_r(d)}$$

Where $k$ (typically $60$) is a smoothing constant that prevents a single outlier rank from dominating the final ordering.

## Features

* **Incremental Ingestion:** Parses local Markdown, text, and PDF documents into overlapping chunks and tracks SHA-256 content hashes so unchanged files are skipped on re-index.
* **Single-File Storage:** Stores document metadata, chunks, FTS5 full-text indexes, and `float32` embedding vectors inside a single local SQLite database.
* **Deterministic RRF Fusion:** Merges BM25 and cosine-similarity rankings cleanly with configurable $k$ and tie-breaking rules.
* **Built-In Evaluation Harness:** Benchmark BM25-only, Dense-only, and Hybrid RRF retrieval side-by-side using **Recall@10**, **MRR**, and **nDCG@10**.
* **Hardware-Friendly:** Runs completely offline on CPU using lightweight local embedding models (e.g., `sentence-transformers` or ONNX Runtime).

## Project Structure

```text
local-hybrid-rrf/
├── data/
│   ├── index.sqlite          # Chunks, FTS5 index, metadata, and embeddings
│   └── queries.jsonl         # Optional evaluation dataset
├── docs/                     # Your local Markdown / PDF / text corpus
├── src/
│   ├── ingest.py             # Chunking + incremental SHA-256 sync
│   ├── bm25_index.py         # SQLite FTS5 / BM25 query wrapper
│   ├── dense_index.py        # Local embedder + cosine/dot-product search
│   ├── rrf.py                # Reciprocal Rank Fusion + tie-breaking
│   ├── eval.py               # Recall@k, MRR, and nDCG@10 benchmark script
│   └── cli.py                # Command-line interface
├── pyproject.toml
└── README.md
```

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/your-username/local-hybrid-rrf.git
   cd local-hybrid-rrf
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -e .
   ```

## Usage

### 1. Index a Local Folder

Place your `.md`, `.txt`, or `.pdf` files in `./docs` and run:

```bash
python -m src.cli index --docs ./docs --db ./data/index.sqlite
```

### 2. Run a Hybrid Search Query

```bash
python -m src.cli search "why does KV cache memory spike with long context?" \
  --db ./data/index.sqlite \
  --top-k 5 \
  --rrf-k 60
```

You can also compare modes directly using `--mode bm25`, `--mode dense`, or `--mode hybrid` (default).

### 3. Python API Example

```python
from src.bm25_index import BM25Index
from src.dense_index import DenseIndex
from src.rrf import reciprocal_rank_fusion

bm25_results = BM25Index("./data/index.sqlite").search("ERR_CONN_RESET", top_k=20)
dense_results = DenseIndex("./data/index.sqlite").search("ERR_CONN_RESET", top_k=20)

fused = reciprocal_rank_fusion([bm25_results, dense_results], k=60, top_k=5)

for rank, item in enumerate(fused, start=1):
    print(f"{rank}. [{item['rrf_score']:.4f}] {item['source']} (chunk {item['chunk_id']})")
```

### 4. Evaluate Retrieval Quality

Run the benchmark script against a labeled `queries.jsonl` file:

```bash
python -m src.eval --db ./data/index.sqlite --queries ./data/queries.jsonl
```

Sample output:

```text
Mode        | Recall@10 | MRR    | nDCG@10
------------|-----------|--------|--------
BM25 Only   | 0.72      | 0.54   | 0.59
Dense Only  | 0.78      | 0.61   | 0.65
Hybrid RRF  | 0.89      | 0.74   | 0.77
```

## Configuration

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--chunk-size` | `512` | Target token/character length per chunk |
| `--chunk-overlap` | `64` | Overlap between consecutive chunks |
| `--rrf-k` | `60` | Smoothing constant $k$ for Reciprocal Rank Fusion |
| `--model` | `all-MiniLM-L6-v2` | Local embedding model name |

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.