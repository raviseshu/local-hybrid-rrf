"""
Command line interface for the local hybrid search engine.

Examples:
    python -m src.cli index --docs ./docs --db ./data/index.sqlite
    python -m src.cli search "why does KV cache spike" --db ./data/index.sqlite
    python -m src.cli search "ERR_CONN_RESET" --mode bm25 --db ./data/index.sqlite
    python -m src.cli stats --db ./data/index.sqlite
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sqlite3
import sys
from pathlib import Path

from . import __version__
from .bm25_index import BM25Index
from .dense_index import DenseIndex
from .eval import format_table, load_queries, run_evaluation
from .ingest import index_documents
from .query_expansion import expand_query
from .rrf import reciprocal_rank_fusion

DEFAULT_DB = "./data/index.sqlite"
DEFAULT_DOCS = "./docs"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def _print_results(results, show_scores: bool = True, snippets: bool = False, explain: bool = False, highlight: bool = False, query: str = "", file=None) -> None:
    if file is None:
        file = sys.stdout
    if not results:
        print("No results found.", file=file)
        return
    for position, item in enumerate(results, start=1):
        header = f"{position}. [{item['rrf_score']:.4f}] {item['doc_path']} (chunk {item['chunk_index']})" if "rrf_score" in item else f"{position}. {item.get('doc_path')} (chunk {item.get('chunk_index')})"
        print(header, file=file)
        text = item.get("snippet") if snippets else None
        text = (text or item.get("text", "")).replace("\n", " ")
        if highlight and query:
            for term in query.split():
                text = re.sub(re.escape(term), lambda m: f"[{m.group(0)}]", text, flags=re.IGNORECASE)
        if len(text) > 400:
            text = text[:400].rstrip() + "..."
        print(f"   {text}", file=file)
        if show_scores and "scores" in item:
            print(
                "   scores: "
                + "  ".join(f"{name}={value:.4f}" for name, value in item["scores"].items()),
                file=file,
            )
        if explain:
            print(
                f"   explain: ranks={item.get('ranks')} scores={item.get('scores')} rrf={item.get('rrf_score')}",
                file=file,
            )
        print(file=file)


def _prepare_db(db_path: str) -> None:
    db = Path(db_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    if not db.exists():
        BM25Index(db)


def cmd_index(args: argparse.Namespace) -> int:
    _prepare_db(args.db)
    try:
        result = index_documents(
            args.db,
            args.docs,
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
            model=args.model,
            recreate=args.recreate,
            include=args.include or None,
            exclude=args.exclude or None,
            max_file_size=args.max_file_size or None,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
    except (NotADirectoryError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"indexed: {result.indexed}  skipped: {result.skipped}  removed: {result.removed}")
    if result.errors:
        print(f"errors: {len(result.errors)}", file=sys.stderr)
        for path, message in result.errors[:20]:
            print(f"  {path}: {message}", file=sys.stderr)
        if len(result.errors) > 20:
            print(f"  ... and {len(result.errors) - 20} more", file=sys.stderr)
    if args.dry_run:
        print("dry run: no changes were written")
    return 0 if not result.errors else 1


def cmd_search(args: argparse.Namespace) -> int:
    _prepare_db(args.db)
    if getattr(args, "expand", False):
        args.query = expand_query(args.query)
    filters = {
        "doc_prefix": args.doc_prefix or None,
        "exclude_docs": args.exclude_doc or None,
        "min_score": args.min_score,
    }
    candidate_count = args.top_k + args.offset
    if args.group_by_doc:
        candidate_count = max(candidate_count, args.top_k * 5)

    bm25 = BM25Index(args.db)
    if args.mode == "bm25":
        hits = bm25.search(args.query, top_k=candidate_count, offset=0, **filters)
        results = [
            {
                "chunk_id": hit.chunk_id,
                "doc_path": hit.doc_path,
                "chunk_index": hit.chunk_index,
                "text": hit.text,
                "score": hit.score,
                "rrf_score": hit.score,
                "ranks": {"bm25": hit.rank},
                "scores": {"bm25": hit.score},
                "source": "bm25",
                "snippet": hit.snippet,
            }
            for hit in hits
        ]
    elif args.mode == "dense":
        try:
            dense = DenseIndex(args.db, model=args.model)
            hits = dense.search(args.query, top_k=candidate_count, offset=0, **filters)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        with sqlite3.connect(args.db) as con:
            chunks = {
                row[0]: (row[1], row[2])
                for row in con.execute("SELECT chunk_id, doc_path, chunk_index FROM chunks")
            }
        results = [
            {
                "chunk_id": hit.chunk_id,
                "doc_path": chunks.get(hit.chunk_id, ("?", 0))[0],
                "chunk_index": chunks.get(hit.chunk_id, ("?", 0))[1],
                "text": _load_text(args.db, hit.chunk_id),
                "score": hit.score,
                "rrf_score": hit.score,
                "ranks": {"dense": hit.rank},
                "scores": {"dense": hit.score},
                "source": "dense",
                "snippet": "",
            }
            for hit in hits
        ]
    else:
        bm_hits = bm25.search(args.query, top_k=candidate_count * 3, offset=0, **filters)
        try:
            dense = DenseIndex(args.db, model=args.model)
            de_hits = dense.search(args.query, top_k=candidate_count * 3, offset=0, **filters)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        fused = reciprocal_rank_fusion(
            [
                [{"chunk_id": hit.chunk_id, "score": hit.score} for hit in bm_hits],
                [{"chunk_id": hit.chunk_id, "score": hit.score} for hit in de_hits],
            ],
            k=args.rrf_k,
            top_k=candidate_count,
        )
        with sqlite3.connect(args.db) as con:
            rows = {
                row[0]: (row[1], row[2], row[3])
                for row in con.execute("SELECT chunk_id, doc_path, chunk_index, text FROM chunks")
            }
        results = []
        for item in fused:
            chunk_id = item["chunk_id"]
            bm = next((h for h in bm_hits if h.chunk_id == chunk_id), None)
            doc_path, chunk_index, text = rows.get(chunk_id, ("?", 0, ""))
            scores = {}
            if bm is not None:
                scores["bm25"] = bm.score
            de = next((h for h in de_hits if h.chunk_id == chunk_id), None)
            if de is not None:
                scores["dense"] = de.score
            results.append(
                {
                    "chunk_id": chunk_id,
                    "doc_path": doc_path,
                    "chunk_index": chunk_index,
                    "text": text,
                    "rrf_score": item["rrf_score"],
                    "ranks": item["ranks"],
                    "scores": scores,
                    "source": "hybrid",
                    "snippet": bm.snippet if bm is not None else "",
                }
            )

    if args.group_by_doc:
        seen: set[str] = set()
        grouped = []
        for item in results:
            if item["doc_path"] in seen:
                continue
            seen.add(item["doc_path"])
            grouped.append(item)
        results = grouped
    results = results[args.offset : args.offset + args.top_k]

    if args.format == "json":
        payload = json.dumps(results, indent=2, ensure_ascii=False)
    elif args.format == "jsonl":
        payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in results)
        if payload:
            payload += "\n"
    else:
        buffer = io.StringIO()
        _print_results(results, show_scores=args.show_scores, snippets=args.snippets, explain=args.explain, highlight=args.highlight, query=args.query, file=buffer)
        payload = buffer.getvalue()
        if not results:
            payload = "No results found.\n"
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(f"Wrote {len(results)} result(s) to {args.output}")
        return 0
    print(payload, end="")
    return 0
    _print_results(results, show_scores=args.show_scores, snippets=args.snippets)
    return 0


def _load_text(db_path: str, chunk_id: int) -> str:
    with sqlite3.connect(db_path) as con:
        row = con.execute("SELECT text FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
    return row[0] if row else ""


def cmd_stats(args: argparse.Namespace) -> int:
    _prepare_db(args.db)
    bm25 = BM25Index(args.db)
    try:
        dense = DenseIndex(args.db, model=args.model)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with sqlite3.connect(args.db) as con:
        docs = con.execute("SELECT COUNT(DISTINCT doc_path) FROM chunks").fetchone()[0]
        chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        model_row = con.execute(
            "SELECT value FROM meta WHERE key = 'embedder_model'"
        ).fetchone()
    per_document = bm25.source_counts()
    stats = {
        "db": str(Path(args.db).resolve()),
        "documents": docs,
        "chunks": chunks,
        "bm25_chunks": bm25.count(),
        "dense_chunks": dense.count(),
        "embedder": model_row[0] if model_row else args.model,
        "per_document": per_document,
    }
    if args.format == "json":
        payload = json.dumps(stats, indent=2, ensure_ascii=False)
    else:
        lines = [
            f"db:           {stats['db']}",
            f"documents:    {stats['documents']}",
            f"chunks:       {stats['chunks']}",
            f"bm25 chunks:  {stats['bm25_chunks']}",
            f"dense chunks: {stats['dense_chunks']}",
            f"embedder:     {stats['embedder']}",
        ]
        if per_document:
            lines.append("per-document chunks:")
            lines.extend(f"  {count:5d}  {doc}" for doc, count in per_document.items())
        payload = "\n".join(lines) + "\n"
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
        print(f"Wrote stats to {args.output}")
        return 0
    print(payload, end="")
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    _prepare_db(args.db)
    if args.prune and not args.embeddings:
        print("error: --prune requires --embeddings", file=sys.stderr)
        return 2
    if args.model and not args.embeddings:
        print("error: --model requires --embeddings", file=sys.stderr)
        return 2
    bm25 = BM25Index(args.db)
    bm25.reindex()
    if not args.embeddings:
        print("FTS5 index rebuilt.")
        return 0
    try:
        dense = DenseIndex(args.db, model=args.model)
        count = dense.rebuild_embeddings(
            model=args.model,
            batch_size=args.batch_size,
            prune=args.prune,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"embeddings rebuilt: {count} chunks with model "
        f"{args.model or dense.model}"
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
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
        payload = json.dumps(results, indent=2, ensure_ascii=False)
    else:
        payload = format_table(results)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote evaluation to {args.output}")
        return 0
    print(payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-hybrid-rrf", description="Local hybrid search engine (BM25 + dense + RRF)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="Index or incrementally re-index a documents folder")
    index.add_argument("--docs", default=DEFAULT_DOCS)
    index.add_argument("--db", default=DEFAULT_DB)
    index.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    index.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    index.add_argument("--model", default=DEFAULT_MODEL)
    index.add_argument("--recreate", action="store_true", help="Drop all chunks/embeddings and re-index from scratch")
    index.add_argument("--include", action="append", default=[], help="Glob include pattern (repeatable)")
    index.add_argument("--exclude", action="append", default=[], help="Glob exclude pattern (repeatable)")
    index.add_argument("--max-file-size", type=int, default=0, help="Maximum file size in bytes (0 = no limit)")
    index.add_argument("--batch-size", type=int, default=32, help="Dense embedding batch size")
    index.add_argument("--dry-run", action="store_true", help="Report changes without writing them")
    index.set_defaults(func=cmd_index)

    search = sub.add_parser("search", help="Run a hybrid search query")
    search.add_argument("query")
    search.add_argument("--db", default=DEFAULT_DB)
    search.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument("--rrf-k", type=float, default=60.0)
    search.add_argument("--model", default=None)
    search.add_argument("--show-scores", action="store_true")
    search.add_argument("--doc-prefix", action="append", default=[], metavar="PATH", help="Only search documents under this path (repeatable)")
    search.add_argument("--exclude-doc", action="append", default=[], metavar="PATH", help="Exclude a document or directory prefix (repeatable)")
    search.add_argument("--min-score", type=float, default=None, help="Minimum inclusive score; BM25 scores are negative")
    search.add_argument("--format", choices=["text", "json", "jsonl"], default="text")
    search.add_argument("--output", default="", help="Write output to file")
    search.add_argument("--offset", type=int, default=0)
    search.add_argument("--group-by-doc", action="store_true")
    search.add_argument("--explain", action="store_true")
    search.add_argument("--highlight", action="store_true")
    search.add_argument("--expand", action="store_true", help="Expand query with local synonyms")
    search.add_argument("--snippets", action="store_true", help="Print FTS5 snippets with highlights instead of full text")
    search.set_defaults(func=cmd_search)

    stats = sub.add_parser("stats", help="Show index statistics")
    stats.add_argument("--db", default=DEFAULT_DB)
    stats.add_argument("--model", default=None)
    stats.add_argument("--format", choices=["text", "json"], default="text")
    stats.add_argument("--output", default="", help="Write output to file")
    stats.set_defaults(func=cmd_stats)

    rebuild = sub.add_parser("rebuild", help="Rebuild the FTS5 index from chunks")
    rebuild.add_argument("--db", default=DEFAULT_DB)
    rebuild.add_argument("--embeddings", action="store_true", help="Also re-embed every chunk")
    rebuild.add_argument("--model", default=None, help="Embedder for --embeddings (defaults to the index model)")
    rebuild.add_argument("--batch-size", type=int, default=64, help="Embedding batch size for --embeddings")
    rebuild.add_argument("--prune", action="store_true", help="With --embeddings, delete embeddings for other models")
    rebuild.set_defaults(func=cmd_rebuild)

    eval_parser = sub.add_parser("eval", help="Evaluate retrieval modes against a JSONL query set")
    eval_parser.add_argument("--db", required=True)
    eval_parser.add_argument("--queries", required=True)
    eval_parser.add_argument("--mode", choices=["bm25", "dense", "hybrid", "all"], default="all")
    eval_parser.add_argument("--top-k", type=int, default=10)
    eval_parser.add_argument("--retrieval-k", type=int, default=0, help="Candidates per retriever for hybrid fusion (default: top-k * 3)")
    eval_parser.add_argument("--rrf-k", type=float, default=60.0)
    eval_parser.add_argument("--dense-weight", type=float, default=1.0)
    eval_parser.add_argument("--model", default=None)
    eval_parser.add_argument("--format", choices=["text", "json"], default="text")
    eval_parser.add_argument("--output", default="", help="Write output to file")
    eval_parser.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())