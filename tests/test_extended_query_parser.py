"""Tests for M2.2: extended query parser (Boolean operators, negation, phrases,
date/owner filters) and searcher integration.

Coverage:
- AST construction: AND, OR, NOT, negation prefix, phrases, filters
- extract_text_for_search: positive terms only
- extract_negated_terms: negated terms and phrases
- extract_date_filters / extract_owner_filters
- Malformed input: graceful degradation, no exceptions
- parse_query backward compatibility: text + filters unchanged for simple queries
- Searcher: negation post-filter excludes matching docs
- Searcher: date filter excludes out-of-range docs
- Searcher: owner filter restricts by permission email
- Existing search_mode behaviour unchanged (regression guard)
"""

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

import pytest

from gsift.search.query_parser import (
    AndNode,
    FilterNode,
    OrNode,
    ParsedQuery,
    PhraseNode,
    TermNode,
    extract_all_filters,
    extract_date_filters,
    extract_negated_terms,
    extract_owner_filters,
    extract_text_for_search,
    parse_query,
)
from gsift.search.searcher import (
    Searcher,
    _has_permission_match,
    _parse_iso_date,
    _passes_date_filter,
)


# ===========================================================================
# AST construction via parse_query
# ===========================================================================


class TestParseQueryAST:
    def test_simple_term_produces_term_node(self):
        result = parse_query("budget")
        assert isinstance(result.ast, TermNode)
        assert result.ast.term == "budget"
        assert not result.ast.negated

    def test_two_terms_implicit_and(self):
        result = parse_query("budget forecast")
        assert isinstance(result.ast, AndNode)
        assert len(result.ast.operands) == 2
        terms = {n.term for n in result.ast.operands if isinstance(n, TermNode)}
        assert terms == {"budget", "forecast"}

    def test_explicit_and_keyword(self):
        result = parse_query("budget AND forecast")
        assert isinstance(result.ast, AndNode)
        terms = {n.term for n in result.ast.operands if isinstance(n, TermNode)}
        assert terms == {"budget", "forecast"}

    def test_explicit_or_keyword(self):
        result = parse_query("revenue OR income")
        assert isinstance(result.ast, OrNode)
        assert len(result.ast.operands) == 2

    def test_or_has_lower_precedence_than_and(self):
        # "a b OR c" should parse as "(a AND b) OR c"
        result = parse_query("alpha beta OR gamma")
        assert isinstance(result.ast, OrNode)
        left, right = result.ast.operands
        assert isinstance(left, AndNode)
        assert isinstance(right, TermNode)
        assert right.term == "gamma"

    def test_negation_prefix_dash(self):
        result = parse_query("-confidential budget")
        # AST: AndNode([TermNode(negated=True), TermNode])
        assert isinstance(result.ast, AndNode)
        neg_nodes = [n for n in result.ast.operands if isinstance(n, TermNode) and n.negated]
        assert len(neg_nodes) == 1
        assert neg_nodes[0].term == "confidential"

    def test_negation_not_keyword(self):
        result = parse_query("NOT draft budget")
        assert isinstance(result.ast, AndNode)
        neg_nodes = [n for n in result.ast.operands if isinstance(n, TermNode) and n.negated]
        assert len(neg_nodes) == 1
        assert neg_nodes[0].term == "draft"

    def test_phrase_node(self):
        result = parse_query('"exact phrase"')
        assert isinstance(result.ast, PhraseNode)
        assert result.ast.phrase == "exact phrase"
        assert not result.ast.negated

    def test_negated_phrase(self):
        result = parse_query('-"internal only"')
        assert isinstance(result.ast, PhraseNode)
        assert result.ast.phrase == "internal only"
        assert result.ast.negated

    def test_not_phrase(self):
        result = parse_query('NOT "internal only"')
        assert isinstance(result.ast, PhraseNode)
        assert result.ast.phrase == "internal only"
        assert result.ast.negated

    def test_filter_node(self):
        result = parse_query("type:doc")
        assert isinstance(result.ast, FilterNode)
        assert result.ast.field == "type"
        assert result.ast.value == "doc"

    def test_date_filter_created_after(self):
        result = parse_query("created_after:2025-01-01")
        assert isinstance(result.ast, FilterNode)
        assert result.ast.field == "created_after"
        assert result.ast.value == "2025-01-01"

    def test_date_filter_created_before(self):
        result = parse_query("report created_before:2026-01-01")
        assert isinstance(result.ast, AndNode)
        filter_nodes = [n for n in result.ast.operands if isinstance(n, FilterNode)]
        assert any(f.field == "created_before" for f in filter_nodes)

    def test_owner_filter(self):
        result = parse_query("owner:alice report")
        assert isinstance(result.ast, AndNode)
        filter_nodes = [n for n in result.ast.operands if isinstance(n, FilterNode)]
        assert any(f.field == "owner" and f.value == "alice" for f in filter_nodes)

    def test_author_filter(self):
        result = parse_query("author:bob@example.com notes")
        assert isinstance(result.ast, AndNode)
        filter_nodes = [n for n in result.ast.operands if isinstance(n, FilterNode)]
        assert any(f.field == "author" and "bob" in f.value for f in filter_nodes)

    def test_empty_query_returns_none_ast(self):
        result = parse_query("")
        assert result.ast is None

    def test_whitespace_only_returns_none_ast(self):
        result = parse_query("   ")
        assert result.ast is None

    def test_complex_boolean(self):
        # "budget AND forecast OR revenue"
        result = parse_query("budget AND forecast OR revenue")
        # OR groups: (budget AND forecast) OR revenue
        assert isinstance(result.ast, OrNode)

    def test_mixed_operators_and_filters(self):
        result = parse_query("budget type:doc owner:alice")
        assert isinstance(result.ast, AndNode)
        filter_nodes = [n for n in result.ast.operands if isinstance(n, FilterNode)]
        fields = {f.field for f in filter_nodes}
        assert "type" in fields
        assert "owner" in fields

    def test_quoted_filter_value(self):
        result = parse_query('folder:"Q4 Reports" revenue')
        assert isinstance(result.ast, AndNode)
        filter_nodes = [n for n in result.ast.operands if isinstance(n, FilterNode)]
        assert any(f.field == "folder" and f.value == "Q4 Reports" for f in filter_nodes)


# ===========================================================================
# extract_text_for_search
# ===========================================================================


class TestExtractTextForSearch:
    def test_single_term(self):
        ast = TermNode(term="budget")
        assert extract_text_for_search(ast) == "budget"

    def test_negated_term_excluded(self):
        ast = TermNode(term="confidential", negated=True)
        assert extract_text_for_search(ast) == ""

    def test_phrase_included(self):
        ast = PhraseNode(phrase="annual report")
        assert extract_text_for_search(ast) == "annual report"

    def test_negated_phrase_excluded(self):
        ast = PhraseNode(phrase="internal only", negated=True)
        assert extract_text_for_search(ast) == ""

    def test_filter_excluded(self):
        ast = FilterNode(field="type", value="doc")
        assert extract_text_for_search(ast) == ""

    def test_and_node_joins_positives(self):
        ast = AndNode(operands=[TermNode("budget"), TermNode("forecast")])
        text = extract_text_for_search(ast)
        assert "budget" in text
        assert "forecast" in text

    def test_and_node_skips_negated(self):
        ast = AndNode(operands=[
            TermNode("budget"),
            TermNode("confidential", negated=True),
        ])
        text = extract_text_for_search(ast)
        assert "budget" in text
        assert "confidential" not in text

    def test_or_node_includes_all_positive(self):
        ast = OrNode(operands=[TermNode("revenue"), TermNode("income")])
        text = extract_text_for_search(ast)
        assert "revenue" in text
        assert "income" in text

    def test_none_ast_returns_empty(self):
        assert extract_text_for_search(None) == ""


# ===========================================================================
# extract_negated_terms
# ===========================================================================


class TestExtractNegatedTerms:
    def test_negated_term(self):
        ast = TermNode(term="confidential", negated=True)
        assert extract_negated_terms(ast) == ["confidential"]

    def test_positive_term_not_included(self):
        ast = TermNode(term="budget")
        assert extract_negated_terms(ast) == []

    def test_negated_phrase(self):
        ast = PhraseNode(phrase="Internal Only", negated=True)
        assert extract_negated_terms(ast) == ["internal only"]

    def test_filter_not_included(self):
        ast = FilterNode(field="type", value="doc")
        assert extract_negated_terms(ast) == []

    def test_and_node_collects_negated(self):
        ast = AndNode(operands=[
            TermNode("budget"),
            TermNode("DRAFT", negated=True),
        ])
        terms = extract_negated_terms(ast)
        assert "draft" in terms
        assert "budget" not in terms

    def test_none_ast_returns_empty(self):
        assert extract_negated_terms(None) == []


# ===========================================================================
# extract_date_filters / extract_owner_filters
# ===========================================================================


class TestExtractDateFilters:
    def test_created_after(self):
        ast = FilterNode(field="created_after", value="2025-01-01")
        assert extract_date_filters(ast) == {"created_after": "2025-01-01"}

    def test_created_before(self):
        ast = FilterNode(field="created_before", value="2026-01-01")
        assert extract_date_filters(ast) == {"created_before": "2026-01-01"}

    def test_non_date_filter_excluded(self):
        ast = FilterNode(field="type", value="pdf")
        assert extract_date_filters(ast) == {}

    def test_mixed_ast_extracts_date_only(self):
        ast = AndNode(operands=[
            FilterNode("created_after", "2025-01-01"),
            FilterNode("owner", "alice"),
            TermNode("report"),
        ])
        result = extract_date_filters(ast)
        assert result == {"created_after": "2025-01-01"}
        assert "owner" not in result

    def test_none_ast_returns_empty(self):
        assert extract_date_filters(None) == {}


class TestExtractOwnerFilters:
    def test_owner(self):
        ast = FilterNode(field="owner", value="alice")
        assert extract_owner_filters(ast) == {"owner": "alice"}

    def test_author(self):
        ast = FilterNode(field="author", value="bob@example.com")
        assert extract_owner_filters(ast) == {"author": "bob@example.com"}

    def test_non_owner_filter_excluded(self):
        ast = FilterNode(field="type", value="doc")
        assert extract_owner_filters(ast) == {}

    def test_none_ast_returns_empty(self):
        assert extract_owner_filters(None) == {}


# ===========================================================================
# parse_query backward compatibility
# ===========================================================================


class TestParseQueryBackwardCompat:
    def test_plain_text_unchanged(self):
        result = parse_query("budget report Q4")
        assert result.text == "budget report Q4"
        assert result.filters == {}

    def test_simple_filter_extracted(self):
        result = parse_query("report type:doc")
        assert result.filters == {"type": "doc"}
        assert result.text == "report"

    def test_quoted_filter_value(self):
        result = parse_query('folder:"Q4 Reports" revenue')
        assert result.filters["folder"] == "Q4 Reports"
        assert "revenue" in result.text

    def test_email_owner_filter(self):
        result = parse_query("docs owner:alice@example.com")
        assert result.filters["owner"] == "alice@example.com"
        assert "docs" in result.text

    def test_returns_parsed_query_instance(self):
        result = parse_query("test")
        assert isinstance(result, ParsedQuery)
        assert hasattr(result, "text")
        assert hasattr(result, "filters")
        assert hasattr(result, "ast")

    def test_multiple_filters(self):
        result = parse_query("notes type:doc folder:Finance")
        assert result.filters["type"] == "doc"
        assert result.filters["folder"] == "Finance"
        assert "notes" in result.text

    def test_filter_only_empty_text(self):
        result = parse_query("type:pdf")
        assert result.text == ""
        assert result.filters["type"] == "pdf"

    def test_boolean_terms_in_text(self):
        # AND/OR operators should NOT appear in the text field
        result = parse_query("budget AND forecast")
        assert "AND" not in result.text
        assert "budget" in result.text
        assert "forecast" in result.text

    def test_negated_term_excluded_from_text(self):
        result = parse_query("budget -confidential")
        assert "confidential" not in result.text
        assert "budget" in result.text

    def test_date_filter_in_filters_dict(self):
        result = parse_query("report created_after:2025-01-01")
        assert result.filters.get("created_after") == "2025-01-01"

    def test_owner_filter_in_filters_dict(self):
        result = parse_query("notes owner:alice")
        assert result.filters.get("owner") == "alice"


# ===========================================================================
# Malformed input — graceful degradation
# ===========================================================================


class TestMalformedInput:
    def test_bare_and_keyword(self):
        # "AND" alone should not raise
        result = parse_query("AND")
        assert isinstance(result, ParsedQuery)

    def test_bare_or_keyword(self):
        result = parse_query("OR")
        assert isinstance(result, ParsedQuery)

    def test_trailing_and(self):
        result = parse_query("budget AND")
        assert isinstance(result, ParsedQuery)

    def test_lone_dash(self):
        # '-' not followed by a term should not raise
        result = parse_query("- report")
        assert isinstance(result, ParsedQuery)
        assert "report" in result.text

    def test_empty_quoted_phrase(self):
        result = parse_query('""')
        assert isinstance(result, ParsedQuery)

    def test_unknown_filter_field_preserved(self):
        # Unknown filter fields pass through as-is
        result = parse_query("foo:bar report")
        assert result.filters.get("foo") == "bar"
        assert "report" in result.text

    def test_no_exception_on_any_input(self):
        # Sample of potentially tricky strings — none should raise
        tricky = [
            "AND OR NOT",
            "---",
            '""""""',
            "type:",
            ":value",
            "a:b:c",
            "NOT NOT NOT term",
        ]
        for q in tricky:
            result = parse_query(q)
            assert isinstance(result, ParsedQuery), f"Failed for query: {q!r}"


# ===========================================================================
# _parse_iso_date helper
# ===========================================================================


class TestParseIsoDate:
    def test_date_only(self):
        dt = _parse_iso_date("2025-01-01")
        assert dt is not None
        assert dt.year == 2025 and dt.month == 1 and dt.day == 1

    def test_datetime_with_tz(self):
        dt = _parse_iso_date("2025-06-15T12:00:00+00:00")
        assert dt is not None
        assert dt.tzinfo is not None

    def test_invalid_returns_none(self):
        assert _parse_iso_date("not-a-date") is None

    def test_empty_returns_none(self):
        assert _parse_iso_date("") is None


# ===========================================================================
# _passes_date_filter helper
# ===========================================================================

def _make_file_data(
    created: Optional[datetime] = None,
    modified: Optional[datetime] = None,
) -> dict:
    return {
        "file_id": "x",
        "name": "test.pdf",
        "path": "/",
        "mime_type": "application/pdf",
        "created_time": created,
        "modified_time": modified,
        "permissions": [],
    }


class TestPassesDateFilter:
    def test_created_after_passes(self):
        file = _make_file_data(created=datetime(2025, 6, 1, tzinfo=timezone.utc))
        assert _passes_date_filter(file, {"created_after": "2025-01-01"})

    def test_created_after_fails(self):
        file = _make_file_data(created=datetime(2024, 12, 31, tzinfo=timezone.utc))
        assert not _passes_date_filter(file, {"created_after": "2025-01-01"})

    def test_created_before_passes(self):
        file = _make_file_data(created=datetime(2024, 6, 1, tzinfo=timezone.utc))
        assert _passes_date_filter(file, {"created_before": "2025-01-01"})

    def test_created_before_fails(self):
        file = _make_file_data(created=datetime(2025, 6, 1, tzinfo=timezone.utc))
        assert not _passes_date_filter(file, {"created_before": "2025-01-01"})

    def test_missing_created_time_passes(self):
        # No data → no exclusion
        file = _make_file_data(created=None)
        assert _passes_date_filter(file, {"created_after": "2025-01-01"})

    def test_bad_date_value_ignored(self):
        file = _make_file_data(created=datetime(2024, 1, 1, tzinfo=timezone.utc))
        # Bad value for created_after → constraint ignored → passes
        assert _passes_date_filter(file, {"created_after": "not-a-date"})

    def test_combined_after_and_before(self):
        file = _make_file_data(created=datetime(2025, 6, 1, tzinfo=timezone.utc))
        assert _passes_date_filter(file, {
            "created_after": "2025-01-01",
            "created_before": "2026-01-01",
        })

    def test_combined_fails_before(self):
        file = _make_file_data(created=datetime(2026, 6, 1, tzinfo=timezone.utc))
        assert not _passes_date_filter(file, {
            "created_after": "2025-01-01",
            "created_before": "2026-01-01",
        })


# ===========================================================================
# _has_permission_match helper
# ===========================================================================


class TestHasPermissionMatch:
    def test_exact_match(self):
        perms = [{"email_address": "alice@example.com", "role": "reader"}]
        assert _has_permission_match(perms, "alice@example.com")

    def test_substring_match(self):
        perms = [{"email_address": "alice@example.com", "role": "reader"}]
        assert _has_permission_match(perms, "alice")

    def test_no_match(self):
        perms = [{"email_address": "bob@example.com", "role": "reader"}]
        assert not _has_permission_match(perms, "alice")

    def test_empty_permissions(self):
        assert not _has_permission_match([], "alice")

    def test_case_insensitive(self):
        perms = [{"email_address": "Alice@Example.COM", "role": "reader"}]
        assert _has_permission_match(perms, "alice")

    def test_none_email_skipped(self):
        perms = [{"email_address": None, "role": "reader"},
                 {"email_address": "alice@example.com", "role": "writer"}]
        assert _has_permission_match(perms, "alice")


# ===========================================================================
# Searcher integration: negation, date, and owner filters
# ===========================================================================


def _make_meta(
    name: str,
    path: str = "/",
    summary: Optional[str] = None,
    created: Optional[datetime] = None,
    modified: Optional[datetime] = None,
    owner_email: Optional[str] = None,
    open_access: bool = True,
) -> dict:
    permissions: list[dict] = []
    if open_access:
        permissions.append({"type": "anyone", "role": "reader", "email_address": None})
    if owner_email:
        permissions.append({
            "type": "user",
            "role": "owner",
            "email_address": owner_email,
        })
    return {
        "file_id": name,
        "name": name,
        "path": path,
        "mime_type": "application/pdf",
        "web_view_link": None,
        "summary": summary,
        "created_time": created,
        "modified_time": modified,
        "size_bytes": None,
        "permissions": permissions,
    }


def _make_searcher(
    corpus: list[tuple[str, str]],
    file_meta: dict[str, dict],
    vector_results: list[dict],
) -> Searcher:
    metadata_store = MagicMock()
    metadata_store.get_corpus_texts.return_value = corpus
    metadata_store.get_file_with_permissions.side_effect = lambda fid: file_meta.get(fid)

    vector_store = MagicMock()
    vector_store.query.return_value = vector_results

    embedding_service = MagicMock()
    embedding_service.dimensions = 4
    vec = MagicMock()
    vec.tolist.return_value = [0.1] * 4
    embedding_service.model.encode.return_value = vec

    return Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )


class TestSearcherNegation:
    def test_negation_excludes_matching_doc(self):
        file_meta = {
            "doc_a": _make_meta("report_q4", summary="budget forecast quarterly"),
            "doc_b": _make_meta("confidential_plan", summary="confidential strategic"),
        }
        corpus = [
            ("doc_a", "budget forecast quarterly"),
            ("doc_b", "confidential strategic plan"),
        ]
        vector_results = [
            {"file_id": "doc_a", "distance": 0.1},
            {"file_id": "doc_b", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget -confidential",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "doc_a" in ids
        assert "doc_b" not in ids

    def test_not_keyword_excludes_matching_doc(self):
        file_meta = {
            "doc_a": _make_meta("draft_report", summary="draft budget"),
            "doc_b": _make_meta("final_report", summary="final budget"),
        }
        corpus = [
            ("doc_a", "draft budget"),
            ("doc_b", "final budget"),
        ]
        vector_results = [
            {"file_id": "doc_a", "distance": 0.1},
            {"file_id": "doc_b", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget NOT draft",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "doc_b" in ids
        assert "doc_a" not in ids

    def test_negation_in_name(self):
        """Negation match should also fire on the file name."""
        file_meta = {
            "doc_a": _make_meta("DRAFT_plan", summary="budget planning"),
            "doc_b": _make_meta("final_plan", summary="budget planning"),
        }
        corpus = [("doc_a", "budget"), ("doc_b", "budget")]
        vector_results = [
            {"file_id": "doc_a", "distance": 0.1},
            {"file_id": "doc_b", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget -draft",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "doc_b" in ids
        assert "doc_a" not in ids


class TestSearcherDateFilter:
    def test_created_after_excludes_old_doc(self):
        old = datetime(2024, 1, 1, tzinfo=timezone.utc)
        new = datetime(2025, 6, 1, tzinfo=timezone.utc)
        file_meta = {
            "old_doc": _make_meta("old_doc", created=old),
            "new_doc": _make_meta("new_doc", created=new),
        }
        corpus = [("old_doc", "budget"), ("new_doc", "budget")]
        vector_results = [
            {"file_id": "old_doc", "distance": 0.1},
            {"file_id": "new_doc", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget created_after:2025-01-01",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "new_doc" in ids
        assert "old_doc" not in ids

    def test_created_before_excludes_new_doc(self):
        old = datetime(2024, 6, 1, tzinfo=timezone.utc)
        new = datetime(2026, 1, 1, tzinfo=timezone.utc)
        file_meta = {
            "old_doc": _make_meta("old_doc", created=old),
            "new_doc": _make_meta("new_doc", created=new),
        }
        corpus = [("old_doc", "budget"), ("new_doc", "budget")]
        vector_results = [
            {"file_id": "old_doc", "distance": 0.1},
            {"file_id": "new_doc", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget created_before:2025-01-01",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "old_doc" in ids
        assert "new_doc" not in ids

    def test_missing_created_time_passes_filter(self):
        """Documents with no created_time should not be excluded."""
        file_meta = {
            "no_date_doc": _make_meta("no_date_doc", created=None),
        }
        corpus = [("no_date_doc", "budget")]
        vector_results = [{"file_id": "no_date_doc", "distance": 0.1}]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget created_after:2025-01-01",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "no_date_doc" in ids


class TestSearcherOwnerFilter:
    def test_owner_filter_restricts_by_email(self):
        file_meta = {
            "alice_doc": _make_meta("alice_doc", owner_email="alice@example.com"),
            "bob_doc": _make_meta("bob_doc", owner_email="bob@example.com"),
        }
        corpus = [("alice_doc", "budget"), ("bob_doc", "budget")]
        vector_results = [
            {"file_id": "alice_doc", "distance": 0.1},
            {"file_id": "bob_doc", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget owner:alice",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "alice_doc" in ids
        assert "bob_doc" not in ids

    def test_author_filter_works_like_owner(self):
        file_meta = {
            "alice_doc": _make_meta("alice_doc", owner_email="alice@example.com"),
            "bob_doc": _make_meta("bob_doc", owner_email="bob@example.com"),
        }
        corpus = [("alice_doc", "budget"), ("bob_doc", "budget")]
        vector_results = [
            {"file_id": "alice_doc", "distance": 0.1},
            {"file_id": "bob_doc", "distance": 0.2},
        ]
        searcher = _make_searcher(corpus, file_meta, vector_results)
        results = searcher.search(
            "budget author:alice",
            user_email="user@example.com",
            limit=10,
        )
        ids = [r.file_id for r in results]
        assert "alice_doc" in ids
        assert "bob_doc" not in ids


class TestSearcherRegressionGuard:
    """Ensure existing search modes behave identically without new filter syntax."""

    def test_simple_vector_search_unchanged(self):
        file_meta = {
            "doc_a": _make_meta("doc_a"),
            "doc_b": _make_meta("doc_b"),
        }
        corpus = [("doc_a", "budget"), ("doc_b", "forecast")]
        vector_results = [{"file_id": "doc_a", "distance": 0.1}]
        searcher = _make_searcher(corpus, file_meta, vector_results)

        results = searcher.search("budget", user_email="user@example.com", limit=10)
        assert len(results) == 1
        assert results[0].file_id == "doc_a"

    def test_simple_query_text_forwarded_correctly(self):
        """parse_query must still produce the same text for a plain query."""
        result = parse_query("budget report")
        assert "budget" in result.text
        assert "report" in result.text

    def test_or_query_text_includes_both_sides(self):
        """OR query should forward both branches to BM25/vector."""
        result = parse_query("budget OR forecast")
        assert "budget" in result.text
        assert "forecast" in result.text
