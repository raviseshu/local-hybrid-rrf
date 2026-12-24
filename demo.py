import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.bm25_index import BM25Index
from src.dense_index import DenseIndex
from src.ingest import index_documents
from src.rrf import reciprocal_rank_fusion

sys.stdout.reconfigure(line_buffering=True)


def main() -> int:
    docs = ROOT / "docs"
    db = ROOT / "data" / "index.sqlite"
    if not docs.is_dir():
        docs.mkdir(parents=True, exist_ok=True)
        (docs / "kv_cache.md").write_text(
            "# KV Cache\n\n"
            "During autoregressive inference the KV cache stores keys and values for every "
            "previous token. With long context the KV cache memory grows linearly, so GPU "
            "memory usage spikes and prefill latency increases. Paged attention and KV cache "
            "eviction reduce memory pressure.\n",
            encoding="utf-8",
        )
        (docs / "network_errors.md").write_text(
            "# Network Errors\n\n"
            "ERR_CONN_RESET indicates the remote host reset the connection. Retries with "
            "exponential backoff help when the error is transient. Check DNS and TLS "
            "certificates when the connection fails immediately.\n",
            encoding="utf-8",
        )
        (docs / "retrieval.md").write_text(
            "# Retrieval\n\n"
            "Hybrid search combines lexical BM25 retrieval with dense semantic vectors. "
            "Reciprocal rank fusion merges both rankings without normalizing scores. "
            "Chunking with overlap keeps context across sentence boundaries.\n",
            encoding="utf-8",
        )

    guide = docs / "guides" / "chunking.md"
    if not guide.exists():
        guide.parent.mkdir(parents=True, exist_ok=True)
        guide.write_text(
            "# Chunking\n\n"
            "Chunking with overlap keeps context across sentence boundaries. Chunk size and "
            "overlap control retrieval granularity.\n",
            encoding="utf-8",
        )

    print("Indexing corpus (CPU hashing embedder)...")
    index_documents(db, docs, model="hashing")
    print()

    query = "why does KV cache memory spike with long context"
    bm25 = BM25Index(db)
    dense = DenseIndex(db, model="hashing")
    bm_hits = bm25.search(query, top_k=10)
    de_hits = dense.search(query, top_k=10)
    fused = reciprocal_rank_fusion(
        [
            [{"chunk_id": h.chunk_id, "score": h.score} for h in bm_hits],
            [{"chunk_id": h.chunk_id, "score": h.score} for h in de_hits],
        ],
        k=60,
        top_k=5,
    )

    with sqlite3.connect(db) as con:
        rows = {
            row[0]: (row[1], row[2], row[3])
            for row in con.execute("SELECT chunk_id, doc_path, chunk_index, text FROM chunks")
        }

    print(f"Query: {query}\n")
    print(f"{'rank':<5}{'score':<10}{'doc':<24}{'chunk':<7}source")
    print("-" * 78)
    for rank, item in enumerate(fused, start=1):
        doc, index, text = rows.get(item["chunk_id"], ("?", 0, ""))
        sources = [name for name, value in item["scores"].items() if value]
        print(f"{rank:<5}{item['rrf_score']:<10.4f}{doc:<24}{index:<7}{','.join(sources)}")
        snippet = text.replace("\n", " ")[:110]
        print(f"      {snippet}...")

    print("\nBM25-only top 3:")
    for rank, hit in enumerate(bm_hits[:3], start=1):
        print(f"  {rank}. {hit.doc_path} (chunk {hit.chunk_index}) score={hit.score:.4f}")

    print("\nDense-only top 3:")
    for rank, hit in enumerate(de_hits[:3], start=1):
        print(f"  {rank}. chunk {hit.chunk_id} score={hit.score:.4f}")

    (ROOT / "data" / "queries.jsonl").write_text(
        json.dumps(
            {
                "query": "why does KV cache memory spike with long context",
                "relevant": ["kv_cache.md"],
            }
        )
        + "\n"
        + json.dumps(
            {
                "query": "what does ERR_CONN_RESET indicate",
                "relevant": ["network_errors.md"],
            }
        )
        + "\n"
        + json.dumps(
            {
                "query": "how does reciprocal rank fusion merge rankings",
                "relevant": ["retrieval.md"],
            }
        )
        + "\n"
        + json.dumps(
            {
                "query": "how does reciprocal rank fusion merge both rankings",
                "relevant": ["retrieval.md"],
            }
        )
        + "\n"
        + json.dumps(
            {
                "query": "chunking overlap sentence boundaries",
                "relevant": ["guides/chunking.md"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print("\nEvaluation:")
    subprocess.run(
        [sys.executable, "-m", "src.eval", "--db", str(db), "--queries", str(ROOT / "data" / "queries.jsonl")],
        cwd=ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())