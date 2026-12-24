"""Evaluation harness: Recall@k, MRR and nDCG@10 for BM25, dense and hybrid RRF.

Each line of ``queries.jsonl`` looks like::

    {"query": "why does KV cache memory spike", "relevant": ["docs/attention.md"]}

``relevant`` may contain file paths relative to the index root or chunk ids.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .rrf import reciprocal_rank_fusion


@dataclass
class Query:
    text: str
    relevant: set[int] = field(default_factory=set)
    relevant_docs: set[str] = field(default_factory=set)
    doc_prefixes: set[str] = field(default_factory=set)
    exclude_docs: set[str] = field(default_factory=set)


def _string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def load_queries(path: str | Path) -> list[Query]:
    queries: list[Query] = []
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            text = payload.get("query") or payload.get("q")
            if not text:
                raise ValueError(f"{path}:{lineno}: missing 'query' field")
            relevant = set()
            relevant_docs = set()
            for item in payload.get("relevant") or payload.get("relevant_docs") or []:
                if isinstance(item, int):
                    relevant.add(item)
                elif isinstance(item, str):
                    if item.lstrip("-").isdigit():
                        relevant.add(int(item))
                    else:
                        relevant_docs.add(item.replace("\\", "/"))
            queries.append(
                Query(
                    text=text,
                    relevant=relevant,
                    relevant_docs=relevant_docs,
                    doc_prefixes=set(_string_list(payload.get("doc_prefix") or payload.get("doc_prefixes"))),
                    exclude_docs=set(_string_list(payload.get("exclude_docs") or payload.get("exclude_doc"))),
                )
            )
    return queries


def recall_at_k(ranked: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr(ranked: Sequence[int], relevant: set[int]) -> float:
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    return sum(
        (rel / math.log2(position + 1))
        for position, rel in enumerate(relevances[:k], start=1)
        if rel > 0
    )


def ndcg_at_k(
    ranked: Sequence[int],
    relevance_map: dict[int, float],
    k: int,
) -> float:
    ideal = sorted(relevance_map.values(), reverse=True)[:k]
    if not ideal or sum(ideal) == 0:
        return 0.0
    gains = [relevance_map.get(chunk_id, 0.0) for chunk_id in ranked[:k]]
    return dcg_at_k(gains, k) / dcg_at_k(ideal, k)


def _doc_to_ids(db_path: str | Path, docs: Iterable[str]) -> set[int]:
    with sqlite3.connect(db_path) as con:
        ids: set[int] = set()
        for doc in docs:
            rows = con.execute(
                "SELECT chunk_id FROM chunks WHERE doc_path = ? OR doc_path LIKE ?",
                (doc, doc + "/%"),
            ).fetchall()
            ids.update(int(row[0]) for row in rows)
        return ids


def evaluate(
    db_path: str | Path,
    queries: Sequence[Query],
    mode: str = "hybrid",
    top_k: int = 10,
    rrf_k: float = 60.0,
    retrieval_k: int | None = None,
    weights: tuple[float, float] = (1.0, 1.0),
    model: str | None = None,
) -> dict:
    """Run all queries in one mode and return aggregate metrics.

    ``retrieval_k`` controls how many candidates each retriever fetches for
    hybrid fusion (defaults to ``top_k * 3``). Per-query document filters are
    applied to both retrievers.
    """
    db_path = str(db_path)
    bm25 = BM25Index(db_path)
    dense = (
        DenseIndex(db_path, model=model) if model else DenseIndex(db_path)
        if mode in {"dense", "hybrid"}
        else None
    )
    retrieval_k = retrieval_k or top_k * 3

    per_query: list[dict] = []
    for query in queries:
        filters = {
            "doc_prefix": query.doc_prefixes or None,
            "exclude_docs": query.exclude_docs or None,
        }
        if mode == "bm25":
            hits = bm25.search(query.text, top_k=top_k, **filters)
            ranked = [hit.chunk_id for hit in hits]
        elif mode == "dense":
            hits = dense.search(query.text, top_k=top_k, **filters)
            ranked = [hit.chunk_id for hit in hits]
        elif mode == "hybrid":
            bm_hits = bm25.search(query.text, top_k=retrieval_k, **filters)
            de_hits = dense.search(query.text, top_k=retrieval_k, **filters)
            fused = reciprocal_rank_fusion(
                [[{"chunk_id": h.chunk_id, "score": h.score} for h in bm_hits],
                 [{"chunk_id": h.chunk_id, "score": h.score} for h in de_hits]],
                k=rrf_k,
                top_k=top_k,
                weights=list(weights),
            )
            ranked = [item["chunk_id"] for item in fused]
        else:
            raise ValueError(f"unknown mode: {mode}")

        relevant_ids = set(query.relevant)
        if not relevant_ids:
            relevant_ids = _doc_to_ids(db_path, query.relevant_docs) if query.relevant_docs else set()

        per_query.append(
            {
                "query": query.text,
                "recall@k": recall_at_k(ranked, relevant_ids, top_k),
                "mrr": mrr(ranked, relevant_ids),
                "ndcg@10": ndcg_at_k(ranked, {cid: 1.0 for cid in ranked if cid in relevant_ids}, 10),
                "ranked": ranked[:10],
            }
        )

    def mean(key: str) -> float:
        return sum(row[key] for row in per_query) / len(per_query) if per_query else 0.0

    return {
        "mode": mode,
        "num_queries": len(per_query),
        "recall@k": mean("recall@k"),
        "mrr": mean("mrr"),
        "ndcg@10": mean("ndcg@10"),
        "per_query": per_query,
    }


def run_evaluation(
    db_path: str | Path,
    queries: Sequence[Query],
    modes: Sequence[str] = ("bm25", "dense", "hybrid"),
    top_k: int = 10,
    rrf_k: float = 60.0,
    dense_weight: float = 1.0,
    model: str | None = None,
    retrieval_k: int | None = None,
) -> dict[str, dict]:
    """Evaluate several modes and return a mapping of mode name to metrics."""
    return {
        mode: evaluate(
            db_path,
            queries,
            mode=mode,
            top_k=top_k,
            rrf_k=rrf_k,
            retrieval_k=retrieval_k,
            weights=(1.0, dense_weight),
            model=model,
        )
        for mode in modes
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def format_table(results: dict[str, dict]) -> str:
    header = f"{'Mode':<12} | {'Recall@10':>9} | {'MRR':>6} | {'nDCG@10':>8}"
    lines = [header, "-" * len(header)]
    for name, result in results.items():
        label = {"bm25": "BM25 Only", "dense": "Dense Only", "hybrid": "Hybrid RRF"}.get(name, name)
        lines.append(
            f"{label:<12} | {_fmt(result['recall@k']):>9} | {_fmt(result['mrr']):>6} | {_fmt(result['ndcg@10']):>8}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate hybrid search retrieval quality")
    parser.add_argument("--db", required=True, help="Path to index.sqlite")
    parser.add_argument("--queries", required=True, help="Path to queries.jsonl")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid", "all"], default="all")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieval-k", type=int, default=0, help="Candidates per retriever for hybrid fusion (default: top-k * 3)")
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--model", default=None, help="Embedding model (defaults to the model stored in the index)")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args(argv)

    queries = load_queries(args.queries)
    if not queries:
        print("No queries found", file=sys.stderr)
        return 2

    modes = ["bm25", "dense", "hybrid"] if args.mode == "all" else [args.mode]
    results = run_evaluation(
        args.db,
        queries,
        modes=modes,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        dense_weight=args.dense_weight,
        model=args.model,
        retrieval_k=args.retrieval_k or None,
    )

    if args.format == "json":
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(format_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())