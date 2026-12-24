"""Simple local query expansion for the hybrid search engine."""

from __future__ import annotations

_SYNONYMS = {
    "cache": "caching memory buffer store",
    "kv": "key value",
    "retrieval": "search recall ranking fetch",
    "embedding": "vector dense semantic representation",
    "chunk": "segment passage block",
    "error": "failure exception fault",
    "network": "connection socket transport",
    "index": "database store collection",
    "query": "search request question",
    "model": "encoder transformer",
}


def expand_query(query: str) -> str:
    terms = query.split()
    expanded = list(terms)
    for term in terms:
        lowered = term.lower().strip(".,!?")
        if lowered in _SYNONYMS:
            expanded.extend(_SYNONYMS[lowered].split())
    return " ".join(dict.fromkeys(expanded))