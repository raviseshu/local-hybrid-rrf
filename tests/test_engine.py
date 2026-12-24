import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bm25_index import BM25Index
from src.dense_index import DenseIndex, HashingEmbedder
from src.eval import evaluate, load_queries
from src.ingest import chunk_text, index_documents
from src.rrf import reciprocal_rank_fusion


SAMPLE_DOCS = {
    "kv_cache.md": (
        "# KV Cache\n\nDuring autoregressive inference the KV cache stores keys and values "
        "for every previous token. With long context the KV cache memory grows linearly, "
        "so GPU memory usage spikes and prefill latency increases. Paged attention and "
        "KV cache eviction reduce memory pressure."
    ),
    "network_errors.md": (
        "# Network Errors\n\nERR_CONN_RESET indicates the remote host reset the connection. "
        "Retries with exponential backoff help when the error is transient. Check DNS and "
        "TLS certificates when the connection fails immediately."
    ),
    "retrieval.md": (
        "# Retrieval\n\nHybrid search combines lexical BM25 retrieval with dense semantic "
        "vectors. Reciprocal rank fusion merges both rankings without normalizing scores. "
        "Chunking with overlap keeps context across sentence boundaries."
    ),
}


@pytest.fixture()
def corpus(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name, text in SAMPLE_DOCS.items():
        (docs / name).write_text(text, encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")
    return db, docs


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def _doc_paths(db_path: Path, chunk_ids: list[int]) -> dict[int, str]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    with sqlite3.connect(db_path) as con:
        rows = con.execute(
            f"SELECT chunk_id, doc_path FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
    return {int(chunk_id): doc_path for chunk_id, doc_path in rows}


def test_chunking_respects_overlap_and_size():
    text = ("This is a sentence about retrieval systems. " * 200)
    chunks = chunk_text(text, chunk_size=400, overlap=80)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)
    assert chunks[-1].chunk_index == len(chunks) - 1
    joined = "".join(c.text for c in chunks[:3])
    assert "retrieval" in joined.lower()


def test_incremental_index_skips_unchanged(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha beta gamma delta epsilon", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    first = index_documents(db, docs, model="hashing")
    assert first.indexed == 1
    assert first.skipped == 0
    second = index_documents(db, docs, model="hashing")
    assert second.indexed == 0
    assert second.skipped == 1


def test_modified_document_reindexes(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("first version content", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")
    (docs / "a.txt").write_text("second version content unique term", encoding="utf-8")
    result = index_documents(db, docs, model="hashing")
    assert result.indexed == 1
    hits = BM25Index(db).search("unique term", top_k=5)
    assert hits and hits[0].doc_path == "a.txt"
    old = BM25Index(db).search("first version", top_k=5)
    assert not old


def test_removed_file_is_dropped(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("keep me", encoding="utf-8")
    (docs / "b.txt").write_text("remove me later", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")
    (docs / "b.txt").unlink()
    result = index_documents(db, docs, model="hashing")
    assert result.removed == 1
    assert not BM25Index(db).search("remove me", top_k=5)


def test_doc_filters_and_min_score(tmp_path):
    docs = tmp_path / "docs"
    (docs / "guides" / "sub").mkdir(parents=True)
    (docs / "notes").mkdir(parents=True)
    (docs / "guides" / "a.md").write_text("alpha beta gamma", encoding="utf-8")
    (docs / "guides" / "sub" / "b.md").write_text("alpha delta epsilon", encoding="utf-8")
    (docs / "notes" / "c.md").write_text("alpha zeta theta", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")

    bm = BM25Index(db)
    filtered = bm.search("alpha", top_k=10, doc_prefix="guides")
    assert filtered and all(hit.doc_path.startswith("guides/") for hit in filtered)
    nested = bm.search("alpha", top_k=10, doc_prefix="guides/sub")
    assert nested and all(hit.doc_path == "guides/sub/b.md" for hit in nested)
    excluded = bm.search("alpha", top_k=10, exclude_docs=["guides"])
    assert excluded and all(hit.doc_path.startswith("notes/") for hit in excluded)
    assert bm.search("alpha", top_k=10, min_score=-1e9)
    assert bm.search("alpha", top_k=10, min_score=1e9) == []

    dense = DenseIndex(db, model="hashing")
    dense_filtered = dense.search("alpha", top_k=10, doc_prefix="guides/sub")
    assert dense_filtered
    paths = _doc_paths(db, [hit.chunk_id for hit in dense_filtered])
    assert all(path == "guides/sub/b.md" for path in paths.values())
    dense_excluded = dense.search("alpha", top_k=10, exclude_docs="guides")
    assert dense_excluded
    paths = _doc_paths(db, [hit.chunk_id for hit in dense_excluded])
    assert all(path.startswith("notes/") for path in paths.values())
    dense_threshold = dense.search("alpha", top_k=10, min_score=0.9999)
    assert all(hit.score >= 0.9999 for hit in dense_threshold)


def test_bm25_finds_exact_identifier(corpus):
    db, _ = corpus
    hits = BM25Index(db).search("ERR_CONN_RESET", top_k=5)
    assert hits
    assert hits[0].doc_path == "network_errors.md"


def test_bm25_porter_and_stopwords(corpus):
    db, _ = corpus
    hits = BM25Index(db).search(
        "why does KV cache memory spike with long context", top_k=5
    )
    assert hits
    assert hits[0].doc_path == "kv_cache.md"


def test_dense_index_auto_detects_embedder(corpus):
    db, _ = corpus
    dense = DenseIndex(db)
    assert dense.model == "hashing"
    assert dense.search("KV cache memory", top_k=3)


def test_dense_finds_paraphrase(corpus):
    db, _ = corpus
    hits = DenseIndex(db, model="hashing").search("memory usage goes up with very long conversations", top_k=5)
    assert hits
    lexical = {h.chunk_id for h in BM25Index(db).search("KV cache memory", top_k=10)}
    assert any(hit.chunk_id in lexical for hit in hits)


def test_rrf_combines_rankings():
    bm = [{"chunk_id": 1, "score": -1.0}, {"chunk_id": 2, "score": -2.0}]
    dense = [{"chunk_id": 2, "score": 0.9}, {"chunk_id": 1, "score": 0.1}]
    fused = reciprocal_rank_fusion([bm, dense], k=60, top_k=2)
    assert [item["chunk_id"] for item in fused] == [1, 2]
    expected = 1 / (60 + 1) + 1 / (60 + 2)
    assert fused[0]["rrf_score"] == pytest.approx(expected)


def test_rrf_weights_and_validation():
    bm = [{"chunk_id": 1, "score": 0.0}, {"chunk_id": 2, "score": 0.0}]
    dense = [{"chunk_id": 2, "score": 0.0}, {"chunk_id": 1, "score": 0.0}]
    fused = reciprocal_rank_fusion([bm, dense], weights=[0.1, 1.0], top_k=2)
    assert [item["chunk_id"] for item in fused] == [2, 1]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([bm, dense], weights=[1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([bm], k=0)


def test_rrf_tie_break_is_deterministic():
    bm = [{"chunk_id": 3, "score": 0.0}, {"chunk_id": 1, "score": 0.0}]
    dense = [{"chunk_id": 1, "score": 0.0}, {"chunk_id": 3, "score": 0.0}]
    first = [item["chunk_id"] for item in reciprocal_rank_fusion([bm, dense], k=60)]
    second = [item["chunk_id"] for item in reciprocal_rank_fusion([bm, dense], k=60)]
    assert first == second
    assert len(first) == 2


def test_eval_per_query_filters(tmp_path):
    docs = tmp_path / "docs"
    (docs / "guides").mkdir(parents=True)
    (docs / "notes").mkdir()
    (docs / "guides" / "a.md").write_text("alpha beta", encoding="utf-8")
    (docs / "notes" / "b.md").write_text("alpha gamma", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")

    queries_file = tmp_path / "queries.jsonl"
    queries_file.write_text(
        "\n".join(
            [
                json.dumps({"query": "alpha", "relevant": ["guides/a.md"], "doc_prefix": ["guides"]}),
                json.dumps({"query": "alpha", "relevant": ["notes/b.md"], "exclude_docs": ["guides"]}),
                json.dumps({"query": "alpha", "relevant": ["guides/a.md"], "exclude_docs": ["guides"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    queries = load_queries(queries_file)
    assert len(queries) == 3
    assert evaluate(db, queries[:1], mode="bm25")["recall@k"] == 1.0
    assert evaluate(db, queries[1:2], mode="dense", model="hashing")["recall@k"] == 1.0
    assert evaluate(db, queries[2:3], mode="bm25")["recall@k"] == 0.0


def test_eval_hybrid_beats_bm25_on_paraphrase(corpus):
    db, _ = corpus
    queries_file = db.parent / "queries.jsonl"
    queries_file.write_text(
        json.dumps(
            {
                "query": "why does memory usage increase with very long conversations",
                "relevant": ["kv_cache.md"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    queries = load_queries(queries_file)
    bm25_result = evaluate(db, queries, mode="bm25")
    hybrid_result = evaluate(db, queries, mode="hybrid", model="hashing")
    assert hybrid_result["recall@k"] >= bm25_result["recall@k"]
    assert hybrid_result["mrr"] >= bm25_result["mrr"]


def test_cli_search_and_stats(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("The quick brown fox jumps over the lazy dog", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    subprocess.run(
        [sys.executable, "-m", "src.cli", "index", "--docs", str(docs), "--db", str(db), "--model", "hashing"],
        check=True,
        cwd=ROOT,
    )
    result = subprocess.run(
        [sys.executable, "-m", "src.cli", "search", "quick brown fox", "--db", str(db), "--mode", "bm25"],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert "quick brown fox" in result.stdout
    stats = subprocess.run(
        [sys.executable, "-m", "src.cli", "stats", "--db", str(db)],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert "chunks:" in stats.stdout


def test_cli_search_json_filters_and_snippets(tmp_path):
    docs = tmp_path / "docs"
    (docs / "guides").mkdir(parents=True)
    (docs / "notes").mkdir()
    (docs / "guides" / "a.md").write_text("alpha beta gamma", encoding="utf-8")
    (docs / "notes" / "b.md").write_text("alpha delta", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    run_cli("index", "--docs", str(docs), "--db", str(db), "--model", "hashing")

    result = run_cli(
        "search",
        "alpha",
        "--db",
        str(db),
        "--mode",
        "bm25",
        "--doc-prefix",
        "guides",
        "--format",
        "json",
        "--top-k",
        "5",
    )
    payload = json.loads(result.stdout)
    assert payload
    assert all(item["doc_path"].startswith("guides/") for item in payload)
    assert payload[0]["source"] == "bm25"
    assert payload[0]["snippet"]

    excluded = run_cli(
        "search",
        "alpha",
        "--db",
        str(db),
        "--mode",
        "bm25",
        "--exclude-doc",
        "guides",
        "--format",
        "json",
    )
    assert json.loads(excluded.stdout)
    assert all(
        item["doc_path"].startswith("notes/")
        for item in json.loads(excluded.stdout)
    )

    snippets = run_cli(
        "search",
        "alpha",
        "--db",
        str(db),
        "--mode",
        "bm25",
        "--doc-prefix",
        "guides",
        "--snippets",
        "--top-k",
        "1",
    ).stdout
    assert "[" in snippets and "alpha" in snippets.lower()


def test_cli_eval_json_and_version(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("alpha beta gamma", encoding="utf-8")
    (docs / "b.md").write_text("delta epsilon zeta", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"query": "alpha beta", "relevant": ["a.md"]}) + "\n",
        encoding="utf-8",
    )
    run_cli("index", "--docs", str(docs), "--db", str(db), "--model", "hashing")

    result = run_cli("eval", "--db", str(db), "--queries", str(queries), "--format", "json")
    payload = json.loads(result.stdout)
    assert set(payload) == {"bm25", "dense", "hybrid"}
    assert payload["hybrid"]["recall@k"] == 1.0
    assert payload["bm25"]["recall@k"] == 1.0

    from src import __version__

    assert __version__ in run_cli("--version").stdout


def test_index_recreate_cli(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha stays", encoding="utf-8")
    (docs / "b.txt").write_text("beta removed", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    run_cli("index", "--docs", str(docs), "--db", str(db), "--model", "hashing")
    (docs / "b.txt").unlink()

    result = run_cli(
        "index",
        "--docs",
        str(docs),
        "--db",
        str(db),
        "--model",
        "hashing",
        "--recreate",
    )
    assert "indexed: 1" in result.stdout
    bm = BM25Index(db)
    assert bm.search("beta removed", top_k=5) == []
    assert bm.search("alpha stays", top_k=5)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 1


def test_rebuild_embeddings_and_prune(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha beta", encoding="utf-8")
    (docs / "b.txt").write_text("gamma delta", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    index_documents(db, docs, model="hashing")
    dense = DenseIndex(db, model="hashing")

    with sqlite3.connect(db) as con:
        other_chunk_id = 999_999
        con.execute(
            "INSERT OR REPLACE INTO embeddings(chunk_id, model, embedder_version, dim, vector) "
            "VALUES (?, 'other', '1', 256, ?)",
            (other_chunk_id, np.zeros(256, dtype=np.float32).tobytes()),
        )
    assert dense.count() == 3

    assert dense.rebuild_embeddings(model="hashing", prune=False) == 2
    assert dense.count() == 3  # other model retained
    assert dense.search("alpha beta", top_k=5)
    assert all(hit.chunk_id != other_chunk_id for hit in dense.search("alpha beta", top_k=10))

    assert dense.rebuild_embeddings(model="hashing", prune=True) == 2
    assert dense.count() == 2
    assert dense.search("gamma delta", top_k=5)


def test_cli_rebuild_embeddings(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha beta", encoding="utf-8")
    (docs / "b.txt").write_text("gamma delta", encoding="utf-8")
    db = tmp_path / "index.sqlite"
    run_cli("index", "--docs", str(docs), "--db", str(db), "--model", "hashing")

    result = run_cli("rebuild", "--db", str(db), "--embeddings")
    assert "embeddings rebuilt: 2" in result.stdout
    stats = json.loads(run_cli("stats", "--db", str(db), "--format", "json").stdout)
    assert stats["chunks"] == stats["dense_chunks"] == 2
    assert run_cli(
        "search", "alpha", "--db", str(db), "--mode", "dense", "--format", "json"
    ).stdout

    error = subprocess.run(
        [sys.executable, "-m", "src.cli", "rebuild", "--db", str(db), "--prune"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert error.returncode == 2
    assert "--prune requires" in error.stderr


def test_version_matches_pyproject():
    import re

    from src import __version__

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert match and match.group(1) == __version__

def test_bm25_ignores_terms_absent_from_the_index(corpus):
    """One word the corpus never contains must not empty the result set."""
    db, _ = corpus
    hits = BM25Index(db).search(
        "why does KV cache memory actually spike with long context", top_k=5
    )
    assert hits
    assert hits[0].doc_path == "kv_cache.md"


def test_bm25_ignores_unknown_term_and_keeps_ranking(corpus):
    """Dropping the unknown word must reproduce the strict ranking exactly."""
    db, _ = corpus
    strict = BM25Index(db).search("KV cache memory", top_k=5)
    relaxed = BM25Index(db).search("KV cache memory unrelatedword", top_k=5)
    assert strict and relaxed
    assert [hit.chunk_id for hit in relaxed] == [hit.chunk_id for hit in strict]
    assert [hit.rank for hit in relaxed] == [hit.rank for hit in strict]


def test_bm25_does_not_relax_explicit_boolean_queries(corpus):
    db, _ = corpus
    assert BM25Index(db).search("retrieval OR nonexistentterm", top_k=5)
    assert BM25Index(db).search("retrieval AND nonexistentterm", top_k=5) == []


def test_bm25_does_not_relax_short_queries(corpus):
    db, _ = corpus
    assert BM25Index(db).search("retrieval nonexistentterm", top_k=5) == []
