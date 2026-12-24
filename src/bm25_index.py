"""
SQLite FTS5 (BM25) lexical search over document chunks.

FTS5's external-content sync is finicky across SQLite builds, so the index keeps
a shadow copy of the chunk text (unindexed column) and rebuilds/triggers it on
every ingest. Search uses the bm25() ranking function and snippets() for
highlighting.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .doc_filters import doc_sql_predicate

SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    text_u UNINDEXED,
    tokenize = "porter unicode61 remove_diacritics 2"
);
"""

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because been before being below between both but by
    can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't
    have haven't having he her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's
    its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own
    same shan't she she's should shouldn't so some such than that that's the their theirs them themselves then there there's
    these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've
    were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you you'd
    you'll you're you've your yours yourself yourselves
    """
    .split()
)

BOOLEAN_OPERATORS = frozenset({"AND", "OR", "NOT"})


def _rebuild_fts(con: sqlite3.Connection) -> None:
    con.execute("DELETE FROM chunks_fts")
    con.execute(
        "INSERT INTO chunks_fts(rowid, text, text_u) "
        "SELECT chunk_id, text, text FROM chunks"
    )

CREATE_CHUNKS = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY,
    doc_path TEXT,
    doc_sha256 TEXT,
    chunk_index INTEGER,
    text TEXT,
    token_count INTEGER,
    char_start INTEGER,
    UNIQUE(doc_path, chunk_index)
)
"""

INSERT_CHUNK = """
INSERT INTO chunks(chunk_id, doc_path, doc_sha256, chunk_index, text, token_count, char_start)
VALUES (NULL, ?, ?, ?, ?, ?, ?)
"""

REBUILD_FTS = "INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')"


@dataclass
class SearchHit:
    chunk_id: int
    doc_path: str
    chunk_index: int
    text: str
    score: float
    rank: int
    snippet: str = ""


class BM25Index:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        self.ensure_schema()

    def ensure_schema(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS chunks ("
                "chunk_id INTEGER PRIMARY KEY, doc_path TEXT, doc_sha256 TEXT, "
                "chunk_index INTEGER, text TEXT, token_count INTEGER, char_start INTEGER, "
                "UNIQUE(doc_path, chunk_index))"
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_path)")
            con.execute("CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT, mtime REAL, size INTEGER)")
            con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute(SCHEMA)
            row = con.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
            ).fetchone()
            if row and row[0] and "porter" not in row[0].lower():
                con.execute("DROP TABLE chunks_fts")
                con.execute(SCHEMA)
            if con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] != con.execute(
                "SELECT COUNT(*) FROM chunks_fts"
            ).fetchone()[0]:
                _rebuild_fts(con)

    def reindex(self, insert_only: bool = False) -> None:
        with sqlite3.connect(self.db_path) as con:
            if insert_only:
                missing = con.execute(
                    "SELECT c.chunk_id, c.text FROM chunks c "
                    "LEFT JOIN chunks_fts f ON f.rowid = c.chunk_id "
                    "WHERE f.rowid IS NULL"
                ).fetchall()
                for chunk_id, text in missing:
                    con.execute(
                        "INSERT INTO chunks_fts(rowid, text, text_u) VALUES (?, ?, ?)",
                        (chunk_id, text, text),
                    )
            else:
                _rebuild_fts(con)

    def _query_tokens(self, query: str) -> list[str]:
        """Split a query into terms, dropping stopwords and stray quotes.

        Boolean operators are kept even though their words are stopwords, so an
        explicit ``OR`` query still loosens the match as documented.
        """
        return [
            token
            for token in query.replace('"', " ").split()
            if token
            and (token.upper() in BOOLEAN_OPERATORS or token.lower() not in STOPWORDS)
        ]

    def _build_match(self, tokens: Sequence[str], default_operator: str = "AND") -> str:
        """Render tokens as an FTS5 MATCH expression."""
        if not tokens:
            return ""
        has_operator = any(token.upper() in BOOLEAN_OPERATORS for token in tokens)
        parts = []
        for token in tokens:
            if token.upper() in BOOLEAN_OPERATORS:
                parts.append(token.upper())
            elif len(token) > 2 and any(ch.isupper() for ch in token) and not any(ch.islower() for ch in token):
                # ALL-CAPS identifiers are indexed as a single token; quote them
                # so they match exactly instead of being split by the tokenizer.
                parts.append(f'"{token}"')
            else:
                parts.append(token)
        if has_operator:
            # Preserve explicit boolean operators supplied by the user.
            return " ".join(parts)
        # Default to AND so ordinary queries stay precise. Users who prefer
        # looser matching can pass an explicit OR query.
        return f" {default_operator} ".join(parts)

    def _sanitize_query(self, query: str, default_operator: str = "AND") -> str:
        return self._build_match(self._query_tokens(query), default_operator)

    def _term_frequencies(self, tokens: Sequence[str]) -> dict[str, int]:
        """Number of chunks containing each term, using the index tokenizer."""
        select = ", ".join(
            f"(SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH ?) AS t{position}"
            for position in range(len(tokens))
        )
        with self._connect() as con:
            row = con.execute(
                f"SELECT {select}", [f'"{token}"' for token in tokens]
            ).fetchone()
        return {token: int(count) for token, count in zip(tokens, row)}

    def _relaxed_match(self, tokens: Sequence[str]) -> str | None:
        """Drop terms that occur in no chunk so one unknown word cannot empty the results.

        A term with no postings can never contribute to a match, so removing it
        only recovers results the rest of the query still justifies. Relaxation is
        skipped for explicit boolean queries, for queries with fewer than three
        terms, and whenever half or more of the terms would be dropped.
        """
        if len(tokens) < 3 or any(token.upper() in BOOLEAN_OPERATORS for token in tokens):
            return None
        frequencies = self._term_frequencies(tokens)
        kept = [token for token in tokens if frequencies[token] > 0]
        if len(kept) == len(tokens) or len(kept) * 2 <= len(tokens):
            return None
        return self._build_match(kept, "AND")

    def _fetch(
        self,
        match: str,
        include_predicate: str,
        include_params: Sequence[object],
        exclude_predicate: str,
        exclude_params: Sequence[object],
        limit: int,
    ) -> list:
        where = ["chunks_fts MATCH ?", include_predicate]
        params: list[object] = [match, *include_params]
        if exclude_predicate != "1=1":
            where.append(exclude_predicate)
            params.extend(exclude_params)
        sql = f"""
            SELECT c.chunk_id, c.doc_path, c.chunk_index, c.text,
                   bm25(chunks_fts, 10.0) AS bm25_score,
                   snippet(chunks_fts, 0, '[', ']', '...', 20) AS snippet
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.rowid
            WHERE {' AND '.join(where)}
            ORDER BY bm25(chunks_fts, 10.0)
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as con:
            return con.execute(sql, params).fetchall()

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        doc_prefix: Iterable[str] | str | None = None,
        exclude_docs: Iterable[str] | str | None = None,
        min_score: float | None = None,
        offset: int = 0,
        relax: bool = True,
    ) -> list[SearchHit]:
        """Return BM25-ranked hits using the SQLite FTS5 bm25() ordering.

        ``doc_prefix`` and ``exclude_docs`` accept a path or an iterable of paths
        and prefixes. ``min_score`` keeps scores greater than or equal to the
        threshold; BM25 scores are negative, so higher (less negative) is better.

        With ``relax=True`` a query that under-fills is retried without the terms
        that match no chunk, so a single unknown word does not empty the result
        set. Strict matches always rank ahead of the relaxed ones.
        """
        if top_k <= 0:
            return []
        tokens = self._query_tokens(query)
        match = self._build_match(tokens, "AND")
        if not match:
            return []

        include_predicate, include_params = doc_sql_predicate(
            (doc_prefix,) if isinstance(doc_prefix, str) else (doc_prefix or ()),
            include=True,
        )
        exclude_predicate, exclude_params = doc_sql_predicate(
            (exclude_docs,) if isinstance(exclude_docs, str) else (exclude_docs or ()),
            include=False,
        )

        offset = max(0, int(offset))
        wanted = top_k + offset
        fetch_limit = wanted * 3 if min_score is not None else wanted
        rows = self._fetch(
            match,
            include_predicate,
            include_params,
            exclude_predicate,
            exclude_params,
            fetch_limit,
        )

        if relax and not rows:
            # Any strict hit proves every term occurs somewhere in the index, so
            # relaxation can only help a query that matched nothing at all.
            relaxed_match = self._relaxed_match(tokens)
            if relaxed_match and relaxed_match != match:
                seen = {int(row["chunk_id"]) for row in rows}
                rows.extend(
                    row
                    for row in self._fetch(
                        relaxed_match,
                        include_predicate,
                        include_params,
                        exclude_predicate,
                        exclude_params,
                        fetch_limit,
                    )
                    if int(row["chunk_id"]) not in seen
                )

        if min_score is not None:
            rows = [row for row in rows if float(row["bm25_score"]) >= min_score]
        rows = rows[offset : offset + top_k]

        return [
            SearchHit(
                chunk_id=row["chunk_id"],
                doc_path=row["doc_path"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                score=float(row["bm25_score"]),
                rank=position,
                snippet=row["snippet"] or "",
            )
            for position, row in enumerate(rows, start=1)
        ]
    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def source_counts(self) -> dict[str, int]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT doc_path, COUNT(*) AS n FROM chunks GROUP BY doc_path ORDER BY doc_path"
            ).fetchall()
        return {row["doc_path"]: int(row["n"]) for row in rows}