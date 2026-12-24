"""Document-path filters shared by lexical and dense retrieval.

Paths are normalized to POSIX style so the same filters work on Windows, macOS,
and Linux. A prefix matches the document itself and everything below it
(``guides`` matches ``guides/chunking.md`` but not ``guides.md``).
"""

from __future__ import annotations

from typing import Iterable


def normalize_doc_path(path: str) -> str:
    """Return a normalized, slash-separated document path without leading/trailing slashes."""
    return path.replace("\\", "/").strip("/")


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def doc_sql_predicate(values: Iterable[str], *, include: bool) -> tuple[str, list[str]]:
    """Build a ``doc_path`` SQL predicate and its parameters.

    With ``include=True`` the predicate matches the given paths/prefixes; with
    ``include=False`` it negates that match. Empty input yields ``1=1``.
    """
    clauses: list[str] = []
    params: list[str] = []
    for raw in values:
        value = normalize_doc_path(raw)
        if not value:
            continue
        clauses.append("(doc_path = ? OR doc_path LIKE ? ESCAPE '\\')")
        params.extend((value, _escape_like(value) + "/%"))
    if not clauses:
        return "1=1", []
    predicate = "(" + " OR ".join(clauses) + ")"
    return (predicate if include else f"NOT {predicate}"), params


def doc_matches(
    doc_path: str,
    prefixes: Iterable[str] | None,
    excludes: Iterable[str] | None,
) -> bool:
    """Python equivalent of :func:`doc_sql_predicate` for in-memory row filtering."""
    path = normalize_doc_path(doc_path)
    excluded = [normalize_doc_path(value) for value in (excludes or ()) if normalize_doc_path(value)]
    if any(path == value or path.startswith(value + "/") for value in excluded):
        return False
    if prefixes:
        allowed = [normalize_doc_path(value) for value in prefixes if normalize_doc_path(value)]
        if not any(path == value or path.startswith(value + "/") for value in allowed):
            return False
    return True