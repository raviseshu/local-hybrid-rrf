"""Retrieval-quality benchmark on a deterministic synthetic corpus.

``benchmarks/benchmark.py`` measures latency. This script measures *ranking
quality* against known ground truth, so a change to the retrieval model can be
compared before and after instead of being asserted.

The corpus is generated locally and deterministically: no downloads, no network.
Each topic has several sibling documents that share vocabulary, so a retriever
must find the one document a query is really about. A share of the queries adds
one word that appears nowhere in the corpus, which is what ordinary natural
language looks like ("why does ... actually ... happen").

    python benchmarks/quality.py
    python benchmarks/quality.py --docs-per-topic 8 --format json
    python benchmarks/quality.py --model all-MiniLM-L6-v2   # needs the dense extra
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import Query, evaluate, format_table  # noqa: E402
from src.ingest import index_documents  # noqa: E402

# Topic label -> vocabulary. Topics deliberately share words ("chunk",
# "certificate", "index") so sibling documents are genuine distractors.
TOPICS: dict[str, list[str]] = {
    "kv cache": ["kv", "cache", "memory", "context", "prefill", "attention", "eviction"],
    "network errors": ["connection", "reset", "retry", "backoff", "dns", "certificate", "socket"],
    "retrieval": ["hybrid", "bm25", "dense", "fusion", "ranking", "lexical", "semantic"],
    "chunking": ["chunk", "overlap", "boundary", "sentence", "window", "granularity", "split"],
    "serving": ["latency", "throughput", "batch", "queue", "worker", "scheduler", "tokens"],
    "training": ["gradient", "loss", "epoch", "learning", "optimizer", "checkpoint", "shard"],
    "storage": ["sqlite", "table", "index", "transaction", "blob", "vector", "row"],
    "security": ["token", "secret", "encryption", "certificate", "audit", "permission", "hash"],
}

# Words a person types that do not appear anywhere in the corpus.
OOV_WORDS = ["actually", "explain", "happen", "generally", "somehow", "supposedly"]

SENTENCE = (
    "The {a} path controls {b} behaviour and the {c} step is measured per {d}."
)

SEED = 42
DOCS_PER_TOPIC = 5
# Every Nth query carries one out-of-vocabulary word, the way natural language
# does. Not every query, so the benchmark is not rigged towards the fix.
OOV_EVERY = 3
TOP_K = 10


def build_corpus(root: Path, docs_per_topic: int, seed: int) -> tuple[Path, Path, list[Query]]:
    """Write a corpus and its query set; return (docs_dir, db_path, queries)."""
    rng = random.Random(seed)
    docs = root / "docs"
    docs.mkdir(parents=True)
    queries: list[Query] = []

    for topic, vocabulary in TOPICS.items():
        slug = topic.replace(" ", "_")
        for index in range(docs_per_topic):
            terms = list(vocabulary)
            body = " ".join(
                SENTENCE.format(
                    a=terms[i % len(terms)],
                    b=terms[(i + 1) % len(terms)],
                    c=terms[(i + 2) % len(terms)],
                    d=terms[(i + 3) % len(terms)],
                )
                for i in range(len(terms) - 3)
            )
            # The case id is the only term that identifies this document among
            # its topical siblings.
            rel_path = f"{slug}/case_{index:02d}.md"
            (docs / slug).mkdir(exist_ok=True)
            (docs / rel_path).write_text(
                f"# {topic} case {index}\n\n{body}\n", encoding="utf-8"
            )

            spoken = rng.sample(vocabulary, 3)
            words = [f"how does", spoken[0], spoken[1], spoken[2], f"case {index}"]
            if (len(queries) + 1) % OOV_EVERY == 0:
                words.insert(1, rng.choice(OOV_WORDS))
            queries.append(
                Query(text=" ".join(words), relevant_docs={rel_path})
            )

    db = root / "index.sqlite"
    return docs, db, queries


def empty_result_rate(db: Path, queries: list[Query]) -> float:
    """Share of queries where BM25 returns nothing at all."""
    from src.bm25_index import BM25Index

    bm25 = BM25Index(db)
    empty = sum(1 for query in queries if not bm25.search(query.text, top_k=1))
    return empty / len(queries) if queries else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval-quality benchmark")
    parser.add_argument("--docs-per-topic", type=int, default=DOCS_PER_TOPIC)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--model", default="hashing", help="Embedder for the dense side")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--keep", action="store_true", help="Keep the temporary corpus")
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="local-hybrid-quality-"))
    docs, db, queries = build_corpus(root, args.docs_per_topic, args.seed)
    result = index_documents(db, docs, model=args.model)

    results = {
        mode: evaluate(db, queries, mode=mode, top_k=args.top_k, model=args.model)
        for mode in ("bm25", "dense", "hybrid")
    }
    empty = empty_result_rate(db, queries)

    if args.format == "json":
        payload = {
            "model": args.model,
            "documents": result.indexed,
            "queries": len(queries),
            "empty_result_rate": round(empty, 4),
            "modes": {
                mode: {
                    "recall@k": round(metrics["recall@k"], 4),
                    "mrr": round(metrics["mrr"], 4),
                    "ndcg@10": round(metrics["ndcg@10"], 4),
                }
                for mode, metrics in results.items()
            },
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"model: {args.model}   documents: {result.indexed}   queries: {len(queries)}")
        print(f"queries with no BM25 results at all: {empty:.1%}")
        print()
        print(format_table(results))

    if not args.keep:
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
