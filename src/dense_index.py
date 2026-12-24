"""
Local dense embeddings + cosine search using numpy only.

Embedder sources:
  * sentence-transformers models such as ``all-MiniLM-L6-v2`` (default)
  * an explicit ``hashing`` fallback for dependency-free/offline smoke tests.

Vectors are stored as float32 BLOB (little-endian) next to the chunks.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from .doc_filters import doc_matches

DEFAULT_MODEL = "all-MiniLM-L6-v2"
EMBEDDER_VERSION = "1"
HASHING_MODEL_NAMES = {"hash", "hashing", "hashing-embedder"}
_MODEL_CACHE: dict[str, object] = {}


class Embedder(Protocol):
    dimension: int
    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        self.dimension = int(
            model.get_embedding_dimension()
            if hasattr(model, "get_embedding_dimension")
            else model.get_sentence_embedding_dimension()
        )
        self._model = model

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Dependency-free fallback: hashed token features + L2 normalization.

    It is weak semantically (character/word hashing) but deterministic and
    useful offline for smoke tests without downloading a model.
    """

    dimension = 256

    def __init__(self, buckets: int = 256, ngram: int = 3) -> None:
        self.buckets = buckets
        self.ngram = ngram

    def _features(self, text: str) -> np.ndarray:
        vector = np.zeros(self.buckets, dtype=np.float32)
        lowered = text.lower()
        tokens = lowered.split()
        for token in tokens:
            digest = hashlib.blake2b(("w:" + token).encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.buckets] += 1.0
        for i in range(len(tokens) - 1):
            digest = hashlib.blake2b(("bg:" + tokens[i] + " " + tokens[i + 1]).encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.buckets] += 0.5
        for token in tokens:
            for size in range(1, min(self.ngram, len(token)) + 1):
                for i in range(len(token) - size + 1):
                    gram = token[i : i + size]
                    digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                    index = int.from_bytes(digest, "big") % self.buckets
                    vector[index] += 1.0 / size
        if not vector.any():
            digest = hashlib.blake2b(lowered.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "big") % self.buckets] = 1.0
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return np.vstack([self._features(text) for text in texts]).astype(np.float32)


def resolve_embedder(model: str | None = DEFAULT_MODEL) -> Embedder:
    model = model or DEFAULT_MODEL
    if model.lower() in {"hash", "hashing", "hashing-embedder"}:
        return HashingEmbedder()
    if model in _MODEL_CACHE:
        return _MODEL_CACHE[model]
    try:
        embedder = SentenceTransformerEmbedder(model)
    except ImportError as exc:
        raise RuntimeError(
            f"Embedding model '{model}' requires sentence-transformers. "
            "Install it with: pip install sentence-transformers "
            "(or use --model hashing for a dependency-free fallback)."
        ) from exc
    _MODEL_CACHE[model] = embedder
    return embedder


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and a matrix of vectors.

    Inputs are expected to be L2-normalized (as produced by the default embedder),
    but the function re-normalizes defensively so any embedder works.
    """
    query = np.asarray(query, dtype=np.float32).reshape(-1)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    query_norm = np.linalg.norm(query)
    matrix_norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix_norm = np.where(matrix_norm == 0, 1.0, matrix_norm)
    query_norm = query_norm if query_norm else 1.0
    return (matrix @ query) / (matrix_norm * query_norm).ravel()


@dataclass
class DenseHit:
    chunk_id: int
    score: float
    rank: int


class DenseIndex:
    def __init__(
        self,
        db_path: str | Path,
        model: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()
        if model is None:
            model = self._meta_model() or DEFAULT_MODEL
        self.model = model
        self.embedder = embedder or resolve_embedder(self.model)
        self._query_cache: dict[str, "np.ndarray"] = {}

    def _ensure_schema(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (chunk_id INTEGER PRIMARY KEY, "
                "model TEXT, embedder_version TEXT, dim INTEGER, vector BLOB)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _meta_model(self) -> str | None:
        with sqlite3.connect(self.db_path) as con:
            row = con.execute("SELECT value FROM meta WHERE key = 'embedder_model'").fetchone()
        return str(row[0]) if row else None

    def _embed(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        vectors = self.embedder.encode(texts, batch_size=batch_size)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Embed texts with the configured model (used by ingest)."""
        if not texts:
            return np.zeros((0, getattr(self.embedder, "dimension", 0)), dtype=np.float32)
        return self._embed(texts, batch_size=batch_size)

    def rebuild_embeddings(
        self,
        model: str | None = None,
        batch_size: int = 64,
        prune: bool = False,
    ) -> int:
        """Re-embed every chunk and replace embeddings for the target model.

        With ``prune=False``, only rows for ``model`` are replaced and vectors
        for other models are kept. With ``prune=True``, all embeddings are
        removed first. Returns the number of chunks embedded.
        """
        target_model = model or self.model
        if target_model.lower() in HASHING_MODEL_NAMES:
            embedder: Embedder = HashingEmbedder()
        else:
            embedder = resolve_embedder(target_model)
        self.model = target_model
        self.embedder = embedder

        with sqlite3.connect(self.db_path) as con:
            chunks = con.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id").fetchall()

        if not chunks:
            with sqlite3.connect(self.db_path) as con:
                if prune:
                    con.execute("DELETE FROM embeddings")
                con.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder_model', ?)",
                    (target_model,),
                )
                con.commit()
            return 0

        batch_size = max(1, int(batch_size))
        with sqlite3.connect(self.db_path) as con:
            con.execute("BEGIN")
            if prune:
                con.execute("DELETE FROM embeddings")
            else:
                con.execute("DELETE FROM embeddings WHERE model = ?", (target_model,))
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                vectors = np.asarray(
                    embedder.encode([text for _, text in batch]), dtype=np.float32
                )
                if vectors.ndim == 1:
                    vectors = vectors.reshape(1, -1)
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                vectors = vectors / norms
                con.executemany(
                    "INSERT OR REPLACE INTO embeddings(chunk_id, model, embedder_version, dim, vector) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            int(chunk_id),
                            target_model,
                            EMBEDDER_VERSION,
                            int(vector.shape[0]),
                            vector.astype(np.float32).tobytes(),
                        )
                        for (chunk_id, _), vector in zip(batch, vectors)
                    ],
                )
            con.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder_model', ?)",
                (target_model,),
            )
            con.commit()
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 10,
        min_score: float | None = None,
        model_filter: bool = True,
        *,
        doc_prefix: Iterable[str] | str | None = None,
        exclude_docs: Iterable[str] | str | None = None,
        offset: int = 0,
    ) -> list[DenseHit]:
        """Return dense-cosine hits, optionally filtered by document path."""
        if top_k <= 0:
            return []
        if not query.strip():
            return []
        if query not in self._query_cache:
            vec = self.embedder.encode([query])[0]
            vec = np.asarray(vec, dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(vec)
            if norm:
                vec = vec / norm
            self._query_cache[query] = vec
        query_vector = self._query_cache[query]

        with self._connect() as con:
            rows = con.execute(
                "SELECT e.chunk_id, e.vector, e.dim, e.model, c.doc_path FROM embeddings e "
                "JOIN chunks c ON c.chunk_id = e.chunk_id"
            ).fetchall()

        if not rows:
            return []

        prefixes = (doc_prefix,) if isinstance(doc_prefix, str) else (doc_prefix or ())
        excludes = (exclude_docs,) if isinstance(exclude_docs, str) else (exclude_docs or ())
        rows = [
            row for row in rows
            if doc_matches(row["doc_path"], prefixes, excludes)
        ]

        query_dim = query_vector.shape[0]
        rows = [row for row in rows if int(row["dim"]) == query_dim]
        if model_filter and any(row["model"] for row in rows):
            models = {str(row["model"]) for row in rows if row["model"]}
            if models:
                if self.model.lower() in HASHING_MODEL_NAMES:
                    rows = [
                        row
                        for row in rows
                        if not row["model"] or "hashing" in str(row["model"]).lower()
                    ]
                else:
                    rows = [
                        row
                        for row in rows
                        if not row["model"] or str(row["model"]) == self.model
                    ]

        if not rows:
            return []

        matrix = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
        scores = cosine_similarity(query_vector, matrix)

        offset = max(0, int(offset))
        retrieval_limit = (top_k + offset) * 3 if min_score is not None else top_k + offset
        candidates = np.argsort(-scores)[:retrieval_limit]
        collected: list[DenseHit] = []
        for index in candidates:
            score = float(scores[index])
            if min_score is not None and score < min_score:
                continue
            collected.append(DenseHit(chunk_id=int(rows[index]["chunk_id"]), score=score, rank=0))
            if len(collected) == top_k + offset:
                break
        sliced = collected[offset : offset + top_k]
        for position, hit in enumerate(sliced, start=1):
            hit.rank = position
        return sliced

    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])