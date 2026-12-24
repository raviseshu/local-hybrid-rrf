"""Performance benchmark for indexing and retrieval.

Runs against a temporary synthetic corpus by default. Results are useful for
comparing changes, not for absolute performance claims.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

from src.bm25_index import BM25Index
from src.dense_index import DenseIndex
from src.ingest import index_documents
from src.rrf import reciprocal_rank_fusion

VOCABULARY = [
    "cache",
    "memory",
    "retrieval",
    "fusion",
    "chunk",
    "token",
    "vector",
    "search",
    "index",
    "query",
    "document",
    "model",
    "latency",
    "error",
    "network",
    "context",
    "attention",
    "gradient",
    "loss",
    "batch",
]


def make_corpus(root: Path, documents: int, seed: int) -> tuple[Path, Path]:
    rng = random.Random(seed)
    docs = root / "docs"
    docs.mkdir()
    for index in range(documents):
        words = [rng.choice(VOCABULARY) for _ in range(80 + rng.randrange(40))]
        if index % 5 == 0:
            words.extend(["ERR_CONN_RESET", "retry", "backoff"])
        (docs / f"doc_{index:05d}.md").write_text(
            "# Document\n\n" + " ".join(words) + "\n", encoding="utf-8"
        )
    queries = root / "queries.jsonl"
    query_terms = ["cache memory", "retrieval fusion", "ERR_CONN_RESET", "vector search", "chunk token"]
    queries.write_text(
        "\n".join(json.dumps({"query": term, "relevant": [f"doc_{i:05d}.md"]}) for i, term in enumerate(query_terms))
        + "\n",
        encoding="utf-8",
    )
    return docs, queries


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local hybrid search")
    parser.add_argument("--documents", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", default="hashing")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary corpus")
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="local-hybrid-bench-"))
    docs, queries = make_corpus(root, args.documents, 42)
    db = root / "index.sqlite"

    started = time.perf_counter()
    from src.ingest import index_documents

    result = index_documents(db, docs, model=args.model)
    index_seconds = time.perf_counter() - started

    queries_text = [json.loads(line)["query"] for line in queries.read_text().splitlines() if line.strip()]
    bm25 = BM25Index(db)
    dense = DenseIndex(db, model=args.model)

    timings = {"bm25": [], "dense": [], "hybrid": []}
    for _ in range(args.repeats):
        for mode in ("bm25", "dense", "hybrid"):
            started = time.perf_counter()
            for query in queries_text:
                if mode == "bm25":
                    bm25.search(query, top_k=args.top_k)
                elif mode == "dense":
                    dense.search(query, top_k=args.top_k)
                else:
                    bm_hits = bm25.search(query, top_k=args.top_k * 3)
                    de_hits = dense.search(query, top_k=args.top_k * 3)
                    reciprocal_rank_fusion(
                        [[{"chunk_id": h.chunk_id, "score": h.score} for h in bm_hits],
                         [{"chunk_id": h.chunk_id, "score": h.score} for h in de_hits]],
                        k=60,
                        top_k=args.top_k,
                    )
            timings[mode].append(time.perf_counter() - started)

    report = {
        "documents": result.indexed,
        "chunks": bm25.count(),
        "index_seconds": round(index_seconds, 4),
        "documents_per_second": round(result.indexed / index_seconds, 2) if index_seconds else 0,
        "search_seconds_median": {mode: round(median(values), 5) for mode, values in timings.items()},
        "search_seconds_p95": {
            mode: round(sorted(values)[max(0, int(len(values) * 0.95) - 1)], 5) for mode, values in timings.items()
        },
        "model": args.model,
    }

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(f"documents: {report['documents']}")
        print(f"chunks: {report['chunks']}")
        print(f"index: {report['index_seconds']} s ({report['documents_per_second']} docs/s)")
        for mode in ("bm25", "dense", "hybrid"):
            print(
                f"{mode}: median {report['search_seconds_median'][mode]} s, "
                f"p95 {report['search_seconds_p95'][mode]} s"
            )
    if not args.keep:
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())