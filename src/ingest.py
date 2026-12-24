"""
Chunking + incremental SHA-256 synchronization for a local text corpus.

Supported formats: .md, .markdown, .txt, .text, .pdf (PDF extraction via pypdf,
imported lazily so PDF support stays optional).
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".text", ".pdf"}

CHUNK_CHARACTERS = 1200  # ~300-400 tokens for MiniLM-class models
CHUNK_OVERLAP = 200

WINDOW_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    text: str
    token_count: int
    char_start: int


@dataclass
class IngestResult:
    indexed: int = 0
    skipped: int = 0
    removed: int = 0
    errors: list[tuple[str, str]] = field(default_factory=list)


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "PDF ingestion requires pypdf. Install it with: pip install pypdf"
            ) from exc
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protect_identifiers(text: str) -> str:
    """Insert spaces around ALL-CAPS identifiers so FTS5 indexes them as tokens.

    The regex intentionally does not use a lookbehind/lookahead pair; it
    consumes a single leading alphanumeric character and replaces it with that
    character followed by a space. The identifier text itself is untouched so
    queries can still match the original spelling.
    """
    return re.sub(
        r"(?<=[A-Za-z0-9])(?<![A-Z0-9_])(?=[A-Z][A-Z0-9_]*_[A-Z0-9_]*)",
        " ",
        text,
    )


def _split_paragraphs(text: str) -> list[tuple[int, str]]:
    pieces: list[tuple[int, str]] = []
    pos = 0
    for match in re.finditer(r"\n\s*\n", text):
        block = text[pos : match.start()]
        if block.strip():
            pieces.append((pos, block + "\n\n"))
        pos = match.end()
    if pos < len(text):
        pieces.append((pos, text[pos:]))
    return pieces or [(0, text)]


def _split_sentences(paragraph: str) -> list[tuple[int, str]]:
    pieces: list[tuple[int, str]] = []
    pos = 0
    for match in re.finditer(r"\s+(?=[A-Z0-9\"'(\[])", paragraph):
        if match.end() - pos >= 40 or match.end() == len(paragraph):
            pieces.append((pos, paragraph[pos : match.end()]))
            pos = match.end()
    if pos < len(paragraph):
        pieces.append((pos, paragraph[pos:]))
    return pieces or [(0, paragraph)]


def _merge_window(
    window: list[str], window_start: int, piece: str, piece_start: int, max_chars: int
) -> tuple[list[str], int, int, int]:
    candidate = "".join(window) + piece
    if len(window) > 1 and len(candidate) > max_chars:
        return window, window_start, piece, piece_start
    return window + [piece], window_start, "", piece_start


def _trim_overlap(
    window: list[str], max_chars: int, min_chars: int
) -> list[str]:
    while window and len("".join(window)) - len(window[0]) > max_chars - min_chars:
        window.pop(0)
    return window


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_CHARACTERS,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split text into overlapping character-bounded chunks.

    Prefers paragraph and sentence boundaries; hard-splits any window that is
    still longer than ``chunk_size`` so long code/URL lines are never dropped.
    """
    if not text or not text.strip():
        return []
    chunk_size = max(64, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))

    pieces: list[tuple[int, str]] = []
    for para_start, paragraph in _split_paragraphs(text):
        pieces.extend(_split_sentences(paragraph))
        if len(paragraph) > chunk_size * 2:
            # Fall back to hard slicing for extremely long single lines.
            offset = 0
            while offset < len(paragraph):
                end = min(len(paragraph), offset + chunk_size * 2)
                pieces.append((para_start + offset, paragraph[offset:end]))
                offset = end

    chunks: list[Chunk] = []
    window: list[str] = []
    window_start = 0
    cursor = 0
    for piece_start, piece in pieces:
        window, window_start, piece, piece_start = _merge_window(
            window, window_start, piece, piece_start, chunk_size * 2
        )
        if piece:
            window.append(piece)
            window_start = piece_start
            cursor += len(piece)
        text_window = "".join(window)
        if len(text_window) >= chunk_size:
            cut = min(len(text_window), chunk_size)
            head = text_window[:cut].rstrip(" \t\n\r.,;:-")
            if not head:
                cut = len(text_window)
                head = text_window[:cut]
            head = head.strip()
            chunks.append(
                Chunk(
                    doc_id="",
                    chunk_index=len(chunks),
                    text=head,
                    token_count=max(1, len(head) // 4),
                    char_start=window_start,
                )
            )
            if overlap:
                tail_chars = min(overlap, max(0, len(text_window) - len(head)))
                window = [text_window[len(text_window) - tail_chars :]]
                window_start = max(0, window_start + len(text_window) - tail_chars)
            else:
                window = []
                window_start = window_start + cut

    if window:
        tail = "".join(window).strip()
        if tail:
            chunks.append(
                Chunk(
                    doc_id="",
                    chunk_index=len(chunks),
                    text=tail,
                    token_count=max(1, len(tail) // 4),
                    char_start=window_start,
                )
            )

    for index, chunk in enumerate(chunks):
        chunk.chunk_index = index
    return chunks


def index_documents(
    db_path: str | Path,
    docs_dir: str | Path,
    chunk_size: int = CHUNK_CHARACTERS,
    overlap: int = CHUNK_OVERLAP,
    model: str = "all-MiniLM-L6-v2",
    embedder: object | None = None,
    recreate: bool = False,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    max_file_size: int | None = None,
    batch_size: int = 64,
    dry_run: bool = False,
) -> IngestResult:
    """Index every supported file under ``docs_dir`` incrementally.

    ``include`` and ``exclude`` are glob patterns matched against the POSIX
    path of each file relative to ``docs_dir``. ``max_file_size`` skips files
    larger than the given byte count. ``dry_run`` reports what would change
    without writing to the database.
    """
    from .bm25_index import BM25Index, INSERT_CHUNK
    from .dense_index import DenseIndex, EMBEDDER_VERSION

    docs_root = Path(docs_dir).resolve()
    if not docs_root.is_dir():
        raise NotADirectoryError(f"Docs directory not found: {docs_root}")

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if recreate:
        with sqlite3.connect(db_path) as con:
            con.execute("DROP TABLE IF EXISTS chunks_fts")
            con.execute("DROP TABLE IF EXISTS chunks")
            con.execute("DROP TABLE IF EXISTS embeddings")
            con.execute("DROP TABLE IF EXISTS files")
            con.execute("DROP TABLE IF EXISTS meta")

    files = sorted(
        p for p in docs_root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    filtered_files = []
    for path in files:
        rel = path.relative_to(docs_root).as_posix()
        if include and not any(fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in include):
            continue
        if exclude and any(fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in exclude):
            continue
        filtered_files.append(path)
    files = filtered_files

    if dry_run:
        bm25 = BM25Index(db_path)
        bm25.ensure_schema()
        result = IngestResult()
        current_paths: set[str] = set()
        for path in files:
            rel = path.relative_to(docs_root).as_posix()
            current_paths.add(rel)
            try:
                stat = path.stat()
                if max_file_size is not None and stat.st_size > max_file_size:
                    result.skipped += 1
                    continue
                digest = sha256_file(path)
                with sqlite3.connect(db_path) as con:
                    known = con.execute("SELECT sha256 FROM files WHERE path = ?", (rel,)).fetchone()
                if known and known[0] == digest:
                    result.skipped += 1
                else:
                    result.indexed += 1
            except OSError as exc:
                result.errors.append((rel, str(exc)))
        with sqlite3.connect(db_path) as con:
            stale = [row[0] for row in con.execute("SELECT path FROM files").fetchall() if row[0] not in current_paths]
        result.removed = len(stale)
        return result

    dense = DenseIndex(db_path, model=model) if embedder is None else DenseIndex(db_path, embedder=embedder)
    bm25 = BM25Index(db_path)
    bm25.ensure_schema()

    dense = DenseIndex(db_path, model=model) if embedder is None else DenseIndex(db_path, embedder=embedder)
    bm25 = BM25Index(db_path)
    bm25.ensure_schema()

    result = IngestResult()
    current_paths: set[str] = set()

    for path in files:
        rel = path.relative_to(docs_root).as_posix()
        current_paths.add(rel)
        try:
            stat = path.stat()
            if max_file_size is not None and stat.st_size > max_file_size:
                result.skipped += 1
                continue
            digest = sha256_file(path)
            with sqlite3.connect(db_path) as con:
                row = con.execute(
                    "SELECT sha256 FROM files WHERE path = ? LIMIT 1",
                    (rel,),
                ).fetchone()
                known = con.execute(
                    "SELECT sha256 FROM files WHERE path = ?", (rel,)
                ).fetchone()
            if known and known[0] == digest:
                result.skipped += 1
                continue
        except OSError as exc:
            result.errors.append((rel, str(exc)))
            continue

        try:
            text = extract_text(path)
            # Protect ALL-CAPS identifiers from being glued to a preceding
            # token (e.g. a markdown heading) so the FTS5 tokenizer splits them.
            text = _protect_identifiers(text)
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
            if rel.endswith(".md") or rel.endswith(".markdown"):
                for chunk in chunks:
                    chunk.text = _protect_identifiers(chunk.text)
            if not chunks:
                result.errors.append((rel, "no extractable text"))
                continue
            embeddings = dense.embed([chunk.text for chunk in chunks], batch_size=batch_size)
            chunk_ids = []
            with sqlite3.connect(db_path) as con:
                con.execute("BEGIN")
                old_ids = [
                    row[0]
                    for row in con.execute(
                        "SELECT chunk_id FROM chunks WHERE doc_path = ?", (rel,)
                    )
                ]
                if old_ids:
                    con.executemany(
                        "DELETE FROM embeddings WHERE chunk_id = ?",
                        [(chunk_id,) for chunk_id in old_ids],
                    )
                con.execute(
                    "DELETE FROM chunks_fts WHERE rowid IN "
                    "(SELECT chunk_id FROM chunks WHERE doc_path = ?)",
                    (rel,),
                )
                con.execute("DELETE FROM chunks WHERE doc_path = ?", (rel,))
                con.execute(
                    "INSERT INTO files(path, sha256, mtime, size) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET sha256=excluded.sha256, mtime=excluded.mtime, size=excluded.size",
                    (rel, digest, stat.st_mtime, stat.st_size),
                )
                for chunk, vector in zip(chunks, embeddings):
                    cursor = con.execute(
                        "INSERT INTO chunks(chunk_id, doc_path, doc_sha256, chunk_index, text, token_count, char_start) "
                        "VALUES (NULL, ?, ?, ?, ?, ?, ?)",
                        (rel, digest, chunk.chunk_index, chunk.text, chunk.token_count, chunk.char_start),
                    )
                    chunk_ids.append(cursor.lastrowid)
                    con.execute(
                        "INSERT INTO chunks_fts(rowid, text, text_u) VALUES (?, ?, ?)",
                        (cursor.lastrowid, chunk.text, chunk.text),
                    )
                for chunk_id, vector in zip(chunk_ids, embeddings):
                    con.execute(
                        "INSERT OR REPLACE INTO embeddings(chunk_id, model, embedder_version, dim, vector) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            chunk_id,
                            dense.model,
                            EMBEDDER_VERSION,
                            int(vector.shape[0]),
                            vector.astype(np.float32).tobytes(),
                        ),
                    )
                con.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedder_model', ?)",
                    (dense.model,),
                )
                con.commit()
            result.indexed += 1
        except Exception as exc:  # keep going, report per-file failures
            result.errors.append((rel, f"{type(exc).__name__}: {exc}"))

    stale: list[str] = []
    with sqlite3.connect(db_path) as con:
        stale = [
            row[0]
            for row in con.execute("SELECT path FROM files").fetchall()
            if row[0] not in current_paths
        ]
        if stale:
            placeholders = ",".join("?" for _ in stale)
            old_ids = [
                row[0]
                for row in con.execute(
                    f"SELECT chunk_id FROM chunks WHERE doc_path IN ({placeholders})",
                    stale,
                )
            ]
            if old_ids:
                con.executemany(
                    "DELETE FROM embeddings WHERE chunk_id = ?",
                    [(chunk_id,) for chunk_id in old_ids],
                )
            con.execute(
                f"DELETE FROM chunks_fts WHERE rowid IN "
                f"(SELECT chunk_id FROM chunks WHERE doc_path IN ({placeholders}))",
                stale,
            )
            con.execute(
                f"DELETE FROM chunks WHERE doc_path IN ({placeholders})", stale
            )
            con.execute(f"DELETE FROM files WHERE path IN ({placeholders})", stale)
            con.commit()
    result.removed = len(stale)

    bm25.reindex()
    return result