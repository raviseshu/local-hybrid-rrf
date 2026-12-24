"""
Reciprocal Rank Fusion with deterministic tie-breaking.

RRF combines rankings from multiple retrievers without score normalization:

    RRF(d) = sum_over_retrievers 1 / (k + rank_retriever(d))
"""

from __future__ import annotations

from typing import Mapping, Sequence

DEFAULT_K = 60.0
TIE_BREAK = "score"  # "score" or "chunk_id"


def _key(item: Mapping) -> int:
    return int(item.get("chunk_id", item.get("id", 0)))


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Mapping]],
    k: float = DEFAULT_K,
    top_k: int | None = None,
    tie_break: str = TIE_BREAK,
    weights: Sequence[float] | None = None,
) -> list[dict]:
    """Fuse several ranked lists (each an ordered sequence of result mappings).

    ``k`` is the RRF smoothing constant (default 60). ``weights`` optionally
    scales each retriever's contribution. Ties are broken by descending fused
    score, then by the highest single-retriever RRF contribution, then by chunk id.
    """
    if not ranked_lists:
        return []

    weights = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match the number of ranked lists")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")
    if k <= 0:
        raise ValueError("k must be positive")

    accum: dict[int, dict] = {}
    for retriever_rank, (results, weight) in enumerate(zip(ranked_lists, weights), start=1):
        retriever_name = f"retriever{retriever_rank}"
        for position, item in enumerate(results, start=1):
            chunk_id = _key(item)
            if chunk_id not in accum:
                accum[chunk_id] = {
                    "chunk_id": chunk_id,
                    "rrf_score": 0.0,
                    "ranks": {},
                    "scores": {},
                    "source": "hybrid",
                }
            accum[chunk_id]["ranks"][retriever_name] = position
            accum[chunk_id]["scores"][retriever_name] = float(
                item.get("score", item.get("rrf_score", 0.0)) or 0.0
            )
            accum[chunk_id]["rrf_score"] += weight / (k + position)

    weight_by_name = {
        f"retriever{position}": weight
        for position, weight in enumerate(weights, start=1)
    }

    def sort_key(item: dict) -> tuple:
        if tie_break == "chunk_id":
            return (-item["rrf_score"], item["chunk_id"])
        best_component = max(
            weight_by_name[name] / (k + position)
            for name, position in item["ranks"].items()
        )
        return (-item["rrf_score"], -best_component, item["chunk_id"])

    ordered = sorted(accum.values(), key=sort_key)
    if top_k is not None:
        ordered = ordered[:top_k]
    return ordered