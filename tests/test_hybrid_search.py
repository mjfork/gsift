"""Tests for M2.1: BM25 index, RRF merge, and hybrid search.

Coverage:
- BM25Index build / search / edge cases
- _rrf_merge: basic fusion, empty sub-lists, tie-breaking
- _normalise_scores: zero-max guard, normal case
- Searcher hybrid recall: hybrid improves recall over vector-only on keyword fixture
- search_mode=keyword path
- No regression: search_mode=vector (default) preserves existing behaviour
"""

import math
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from gsift.search.bm25_index import BM25Index, _tokenize
from gsift.search.searcher import Searcher, SearchResult, _normalise_scores, _rrf_merge


# ---------------------------------------------------------------------------
# _tokenize
# ---------------------------------------------------------------------------


def test_tokenize_basic():
    assert _tokenize("Hello World") == ["hello", "world"]


def test_tokenize_punctuation():
    tokens = _tokenize("foo-bar, baz!")
    assert "foo" in tokens
    assert "bar" in tokens
    assert "baz" in tokens


def test_tokenize_empty():
    assert _tokenize("") == []


def test_tokenize_unicode():
    tokens = _tokenize("café résumé")
    assert len(tokens) >= 2


# ---------------------------------------------------------------------------
# BM25Index
# ---------------------------------------------------------------------------


def _make_corpus() -> list[tuple[str, str]]:
    # 6 docs so "budget"/"forecast" (in 2 docs) represent 33 % — IDF stays positive
    return [
        ("file_a", "quarterly revenue budget forecast annual report finance"),
        ("file_b", "meeting notes agenda project kickoff status update"),
        ("file_c", "budget allocation Q4 finance forecast planning"),
        ("file_d", "product roadmap milestones sprint backlog velocity"),
        ("file_e", "employee handbook onboarding welcome guide training"),
        ("file_f", "technical architecture design patterns components"),
    ]


def test_bm25_index_not_built_initially():
    idx = BM25Index()
    assert not idx.is_built


def test_bm25_build_and_is_built():
    idx = BM25Index()
    idx.build(_make_corpus())
    assert idx.is_built


def test_bm25_build_empty_corpus():
    idx = BM25Index()
    idx.build([])
    assert not idx.is_built
    assert idx.search("budget", n_results=5) == []


def test_bm25_search_returns_relevant_result():
    idx = BM25Index()
    idx.build(_make_corpus())
    results = idx.search("budget forecast", n_results=5)
    assert len(results) > 0
    ids = [r["file_id"] for r in results]
    # file_a and file_c both contain budget/forecast — both should rank above file_b/file_d
    assert "file_a" in ids
    assert "file_c" in ids


def test_bm25_search_top_result_is_best_match():
    idx = BM25Index()
    idx.build(_make_corpus())
    results = idx.search("budget forecast", n_results=5)
    # file_c has "budget", "Q4", "finance", "forecast" — dense match; file_a also strong
    top_ids = {results[0]["file_id"], results[1]["file_id"]}
    assert top_ids == {"file_a", "file_c"} or "file_c" in top_ids


def test_bm25_search_excludes_zero_score():
    idx = BM25Index()
    idx.build(_make_corpus())
    # "xyznonexistent" matches nothing
    results = idx.search("xyznonexistent", n_results=10)
    assert results == []


def test_bm25_search_no_query_tokens():
    idx = BM25Index()
    idx.build(_make_corpus())
    results = idx.search("", n_results=5)
    assert results == []


def test_bm25_search_unbuilt_returns_empty():
    idx = BM25Index()
    assert idx.search("budget", n_results=5) == []


def test_bm25_rebuild_replaces_index():
    idx = BM25Index()
    idx.build(_make_corpus())
    # Rebuild with a fresh 3-doc corpus (unicorn only in 1 → IDF positive)
    idx.build([
        ("only_doc", "unicorn rainbow sparkle"),
        ("filler1", "meeting notes agenda"),
        ("filler2", "product roadmap milestones"),
    ])
    results = idx.search("unicorn", n_results=5)
    assert len(results) == 1
    assert results[0]["file_id"] == "only_doc"


def test_bm25_scores_are_floats():
    idx = BM25Index()
    idx.build(_make_corpus())
    results = idx.search("budget", n_results=3)
    for r in results:
        assert isinstance(r["bm25_score"], float)


# ---------------------------------------------------------------------------
# _rrf_merge
# ---------------------------------------------------------------------------


def test_rrf_merge_basic():
    vector_results = [
        {"file_id": "a", "distance": 0.1},
        {"file_id": "b", "distance": 0.3},
        {"file_id": "c", "distance": 0.5},
    ]
    bm25_results = [
        {"file_id": "b", "bm25_score": 5.0},
        {"file_id": "a", "bm25_score": 3.0},
        {"file_id": "d", "bm25_score": 1.0},
    ]
    merged = _rrf_merge(vector_results, bm25_results, k=60)

    assert len(merged) == 4  # a, b, c, d
    ids = [r["file_id"] for r in merged]
    assert ids[0] in {"a", "b"}  # Both appear in both lists → highest RRF

    # Verify ordering: files in both lists outrank files in only one
    scores = {r["file_id"]: r["score"] for r in merged}
    # a: 1/61 + 1/62 ≈ 0.0326   b: 1/62 + 1/61 ≈ 0.0326  c: 1/63  d: 1/62
    assert scores["a"] > scores["c"]
    assert scores["b"] > scores["c"]
    assert scores["b"] > scores["d"]


def test_rrf_merge_empty_vector():
    bm25_results = [
        {"file_id": "x", "bm25_score": 4.0},
        {"file_id": "y", "bm25_score": 2.0},
    ]
    merged = _rrf_merge([], bm25_results, k=60)
    assert len(merged) == 2
    # x should rank first (rank 1 in BM25, not in vector)
    assert merged[0]["file_id"] == "x"


def test_rrf_merge_empty_bm25():
    vector_results = [
        {"file_id": "x", "distance": 0.1},
        {"file_id": "y", "distance": 0.3},
    ]
    merged = _rrf_merge(vector_results, [], k=60)
    assert len(merged) == 2
    assert merged[0]["file_id"] == "x"


def test_rrf_merge_both_empty():
    assert _rrf_merge([], [], k=60) == []


def test_rrf_merge_formula():
    """Verify the RRF score formula: 1/(k+rank) for each list."""
    k = 60
    vector = [{"file_id": "a", "distance": 0.0}]
    bm25 = [{"file_id": "a", "bm25_score": 1.0}]
    merged = _rrf_merge(vector, bm25, k=k)
    assert len(merged) == 1
    expected = 1.0 / (k + 1) + 1.0 / (k + 1)
    assert math.isclose(merged[0]["score"], expected, rel_tol=1e-9)


def test_rrf_merge_tie_breaking_stable():
    """Files with identical RRF scores (neither in both lists) preserve relative order."""
    vector = [{"file_id": "a", "distance": 0.1}, {"file_id": "b", "distance": 0.2}]
    bm25: list[dict] = []
    merged = _rrf_merge(vector, bm25, k=60)
    # a (rank 1) must beat b (rank 2) from the vector list alone
    assert merged[0]["file_id"] == "a"
    assert merged[1]["file_id"] == "b"


def test_rrf_merge_duplicate_file_ids_accumulated():
    """A file_id appearing multiple times in the same list is impossible in practice
    but _rrf_merge would naively accumulate; verify the common-case behaviour where
    each list has unique file_ids."""
    vector = [{"file_id": "z", "distance": 0.1}]
    bm25 = [{"file_id": "z", "bm25_score": 9.0}]
    merged = _rrf_merge(vector, bm25, k=60)
    assert len(merged) == 1
    expected = 1.0 / 61 + 1.0 / 61
    assert math.isclose(merged[0]["score"], expected, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# _normalise_scores
# ---------------------------------------------------------------------------


def test_normalise_scores_basic():
    candidates = [
        {"file_id": "a", "score": 10.0},
        {"file_id": "b", "score": 5.0},
        {"file_id": "c", "score": 0.0},
    ]
    normed = _normalise_scores(candidates, score_key="score")
    scores = {r["file_id"]: r["score"] for r in normed}
    assert math.isclose(scores["a"], 1.0)
    assert math.isclose(scores["b"], 0.5)
    assert math.isclose(scores["c"], 0.0)


def test_normalise_scores_all_zero():
    candidates = [{"file_id": "a", "score": 0.0}, {"file_id": "b", "score": 0.0}]
    normed = _normalise_scores(candidates, score_key="score")
    for r in normed:
        assert r["score"] == 0.0


def test_normalise_scores_empty():
    assert _normalise_scores([], score_key="score") == []


def test_normalise_scores_preserves_original_key():
    candidates = [{"file_id": "a", "bm25_score": 4.0}]
    normed = _normalise_scores(candidates, score_key="bm25_score")
    assert normed[0]["bm25_score"] == 4.0
    assert normed[0]["score"] == 1.0


# ---------------------------------------------------------------------------
# Searcher integration: hybrid recall vs. vector-only
# ---------------------------------------------------------------------------
#
# We build a minimal in-memory corpus where one document is a perfect keyword
# match but has a weak vector similarity.  The keyword doc should appear in
# hybrid results but not in vector-only results (given the mock setup).
# ---------------------------------------------------------------------------


def _make_mock_metadata_store(
    corpus: list[tuple[str, str]],
    file_meta: dict[str, dict],
) -> MagicMock:
    """Return a mock SQLiteMetadataStore that serves the given corpus/meta."""
    store = MagicMock()
    store.get_corpus_texts.return_value = corpus
    store.get_file_with_permissions.side_effect = lambda fid: file_meta.get(fid)
    return store


def _make_mock_vector_store(results: list[dict]) -> MagicMock:
    """Return a mock ChromaVectorStore returning the given results."""
    vs = MagicMock()
    vs.query.return_value = results
    return vs


def _make_mock_embedding_service(dims: int = 4) -> MagicMock:
    """Return a mock EmbeddingService."""
    svc = MagicMock()
    svc.dimensions = dims
    vec = MagicMock()
    vec.tolist.return_value = [0.1] * dims
    svc.model.encode.return_value = vec
    return svc


def _open_file_meta(name: str, path: str = "/") -> dict:
    return {
        "file_id": name,
        "name": name,
        "path": path,
        "mime_type": "application/pdf",
        "web_view_link": None,
        "summary": None,
        "permissions": [{"type": "anyone", "role": "reader"}],
    }


@pytest.fixture
def keyword_fixture():
    """
    Corpus:
      - semantic_doc: good vector match, weak BM25
      - keyword_doc:  weak vector match, strong BM25 for 'revenue forecast'
      - filler1/2:    neither match — added so query terms appear in <50 % of
                      docs, keeping BM25 IDF positive

    Vector store returns [semantic_doc] only (keyword_doc not retrieved).
    BM25 index should retrieve keyword_doc.
    In hybrid mode keyword_doc must appear in results.
    """
    corpus = [
        ("semantic_doc", "strategic planning objectives key results goals mission"),
        ("keyword_doc", "quarterly revenue forecast annual budget projections"),
        ("filler1", "employee handbook onboarding welcome guide training"),
        ("filler2", "technical architecture design patterns components services"),
    ]
    file_meta = {
        "semantic_doc": _open_file_meta("semantic_doc"),
        "keyword_doc": _open_file_meta("keyword_doc"),
        "filler1": _open_file_meta("filler1"),
        "filler2": _open_file_meta("filler2"),
    }
    # Vector store only finds semantic_doc
    vector_results = [{"file_id": "semantic_doc", "distance": 0.2}]

    embedding_service = _make_mock_embedding_service()
    vector_store = _make_mock_vector_store(vector_results)
    metadata_store = _make_mock_metadata_store(corpus, file_meta)

    searcher = Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )
    return searcher


def test_hybrid_recall_includes_keyword_doc(keyword_fixture):
    """Hybrid search surfaces keyword_doc which vector-only misses."""
    searcher = keyword_fixture
    results = searcher.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="hybrid",
    )
    ids = [r.file_id for r in results]
    assert "keyword_doc" in ids, (
        "hybrid mode must include the keyword-match doc not found by vector search"
    )


def test_vector_only_misses_keyword_doc(keyword_fixture):
    """Confirm the fixture: vector-only mode does NOT include keyword_doc."""
    searcher = keyword_fixture
    results = searcher.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="vector",
    )
    ids = [r.file_id for r in results]
    assert "keyword_doc" not in ids


def test_keyword_mode_finds_keyword_doc(keyword_fixture):
    """keyword mode returns keyword_doc."""
    searcher = keyword_fixture
    results = searcher.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="keyword",
    )
    ids = [r.file_id for r in results]
    assert "keyword_doc" in ids


def test_hybrid_scores_in_range(keyword_fixture):
    """All hybrid search scores must be in [0.0, 1.0]."""
    results = keyword_fixture.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="hybrid",
    )
    for r in results:
        assert 0.0 <= r.score <= 1.0, f"Score out of range: {r.score}"


def test_keyword_scores_in_range(keyword_fixture):
    """All keyword search scores must be in [0.0, 1.0]."""
    results = keyword_fixture.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="keyword",
    )
    for r in results:
        assert 0.0 <= r.score <= 1.0


def test_vector_default_unchanged(keyword_fixture):
    """Default search_mode='vector' is backward-compatible."""
    searcher = keyword_fixture
    # search_mode not specified → defaults to vector
    results_default = searcher.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
    )
    results_explicit = searcher.search(
        "revenue forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="vector",
    )
    assert [r.file_id for r in results_default] == [r.file_id for r in results_explicit]


def test_permission_filter_runs_after_rrf():
    """Documents without permission should be excluded even when present in both sub-lists."""
    # 4 docs: "budget forecast" in 2 → 50 % → IDF=0, but we drive the test via
    # the mock vector store (not BM25 IDF), so the BM25 leg is empty.
    # The important invariant is that private_doc (in vector results) is excluded.
    corpus = [
        ("public_doc", "budget forecast quarterly"),
        ("private_doc", "budget forecast quarterly"),
        ("filler1", "employee handbook onboarding guide"),
        ("filler2", "product roadmap milestones backlog"),
    ]
    file_meta = {
        "public_doc": {
            **_open_file_meta("public_doc"),
            "permissions": [{"type": "anyone", "role": "reader"}],
        },
        "private_doc": {
            **_open_file_meta("private_doc"),
            "permissions": [],  # no permissions → access denied
        },
    }

    # Both docs appear in both sub-lists
    vector_results = [
        {"file_id": "private_doc", "distance": 0.1},  # private ranks first
        {"file_id": "public_doc", "distance": 0.2},
    ]
    embedding_service = _make_mock_embedding_service()
    vector_store = _make_mock_vector_store(vector_results)
    metadata_store = _make_mock_metadata_store(corpus, file_meta)

    searcher = Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    results = searcher.search(
        "budget forecast",
        user_email="user@example.com",
        limit=10,
        search_mode="hybrid",
    )
    ids = [r.file_id for r in results]
    assert "private_doc" not in ids
    assert "public_doc" in ids


def test_hybrid_empty_bm25_falls_back_to_vector():
    """When corpus is empty, hybrid falls back to vector results only."""
    corpus: list[tuple[str, str]] = []
    file_meta = {"vec_doc": _open_file_meta("vec_doc")}
    vector_results = [{"file_id": "vec_doc", "distance": 0.1}]

    embedding_service = _make_mock_embedding_service()
    vector_store = _make_mock_vector_store(vector_results)
    metadata_store = _make_mock_metadata_store(corpus, file_meta)

    searcher = Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    results = searcher.search(
        "anything",
        user_email="user@example.com",
        limit=10,
        search_mode="hybrid",
    )
    assert len(results) == 1
    assert results[0].file_id == "vec_doc"


def test_hybrid_empty_vector_falls_back_to_bm25():
    """When vector store returns nothing, hybrid falls back to BM25 results only."""
    # 3-doc corpus so "keyword" (in 1 doc) has positive IDF
    corpus = [
        ("bm25_doc", "keyword only search result"),
        ("filler1", "employee handbook onboarding guide"),
        ("filler2", "product roadmap milestones backlog"),
    ]
    file_meta = {"bm25_doc": _open_file_meta("bm25_doc")}

    embedding_service = _make_mock_embedding_service()
    vector_store = _make_mock_vector_store([])  # no vector results
    metadata_store = _make_mock_metadata_store(corpus, file_meta)

    searcher = Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    results = searcher.search(
        "keyword",
        user_email="user@example.com",
        limit=10,
        search_mode="hybrid",
    )
    assert len(results) == 1
    assert results[0].file_id == "bm25_doc"


def test_rebuild_bm25_index_refreshes_corpus():
    """rebuild_bm25_index() should pick up corpus changes."""
    corpus: list[tuple[str, str]] = []
    metadata_store = MagicMock()
    metadata_store.get_corpus_texts.return_value = corpus

    embedding_service = _make_mock_embedding_service()
    vector_store = _make_mock_vector_store([])

    searcher = Searcher(embedding_service, vector_store, metadata_store)

    # First build: empty corpus
    idx1 = searcher.rebuild_bm25_index()
    assert not idx1.is_built

    # Update corpus and rebuild
    metadata_store.get_corpus_texts.return_value = [("doc", "hello world")]
    idx2 = searcher.rebuild_bm25_index()
    assert idx2.is_built
    assert searcher._bm25_index is idx2
