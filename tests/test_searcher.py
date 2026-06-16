"""Tests for M2.3 Searcher permission pre-filter helpers.

Covers:
- _build_permission_where: structure of generated ChromaDB clause
- _and_where: merge helper for None / single / combined where clauses
- Integration: _process_results warning for un-migrated docs
"""

from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from gsift.search.searcher import Searcher


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def searcher():
    """Minimal Searcher with all external dependencies mocked out."""
    mock_metadata = MagicMock()
    mock_vectors = MagicMock()
    mock_embedding = MagicMock()
    mock_embedding.dimensions = 4

    s = Searcher.__new__(Searcher)
    s.metadata_store = mock_metadata
    s.vector_store = mock_vectors
    s.embedding_service = mock_embedding
    s._bm25_index = None
    return s


# ---------------------------------------------------------------------------
# _build_permission_where
# ---------------------------------------------------------------------------

class TestBuildPermissionWhere:
    def test_user_with_domain_includes_three_conditions(self, searcher):
        clause = searcher._build_permission_where("alice@corp.com")
        assert clause["$or"] is not None
        # Should have: allowed_everyone, allowed_users, allowed_domains
        assert len(clause["$or"]) == 3

    def test_user_without_domain_has_two_conditions(self, searcher):
        """Email without '@' has no domain — only everyone + user conditions."""
        clause = searcher._build_permission_where("noemail")
        assert len(clause["$or"]) == 2

    def test_email_lowercased_in_clause(self, searcher):
        clause = searcher._build_permission_where("Alice@Corp.COM")
        users_cond = next(
            c for c in clause["$or"]
            if "allowed_users" in c
        )
        assert users_cond["allowed_users"]["$contains"] == ",alice@corp.com,"

    def test_domain_lowercased_in_clause(self, searcher):
        clause = searcher._build_permission_where("user@Corp.COM")
        domain_cond = next(
            c for c in clause["$or"]
            if "allowed_domains" in c
        )
        assert domain_cond["allowed_domains"]["$contains"] == ",corp.com,"

    def test_everyone_condition_uses_eq_true(self, searcher):
        clause = searcher._build_permission_where("user@corp.com")
        everyone_cond = next(
            c for c in clause["$or"]
            if "allowed_everyone" in c
        )
        assert everyone_cond["allowed_everyone"]["$eq"] is True

    def test_users_sentinel_format(self, searcher):
        clause = searcher._build_permission_where("me@example.com")
        users_cond = next(
            c for c in clause["$or"]
            if "allowed_users" in c
        )
        # Must have leading+trailing comma sentinels
        value = users_cond["allowed_users"]["$contains"]
        assert value.startswith(",") and value.endswith(",")


# ---------------------------------------------------------------------------
# _and_where
# ---------------------------------------------------------------------------

class TestAndWhere:
    def test_both_none_returns_none(self, searcher):
        assert searcher._and_where(None, None) is None

    def test_a_none_returns_b(self, searcher):
        b = {"path": {"$contains": "/docs"}}
        assert searcher._and_where(None, b) == b

    def test_b_none_returns_a(self, searcher):
        a = {"allowed_everyone": {"$eq": True}}
        assert searcher._and_where(a, None) == a

    def test_both_present_wraps_in_and(self, searcher):
        a = {"path": {"$contains": "/docs"}}
        b = {"allowed_everyone": {"$eq": True}}
        result = searcher._and_where(a, b)
        assert "$and" in result
        assert a in result["$and"]
        assert b in result["$and"]


# ---------------------------------------------------------------------------
# _process_results: unmigrated-doc warning
# ---------------------------------------------------------------------------

class TestProcessResultsUnmigratedWarning:
    """Warning is emitted when candidates lack perm_metadata_version."""

    def _make_candidate(self, file_id: str, has_perm_version: bool) -> dict:
        meta = {"path": "/docs", "name": "file.pdf"}
        if has_perm_version:
            meta["perm_metadata_version"] = 1
            meta["allowed_everyone"] = True
        return {"file_id": file_id, "distance": 0.1, "metadata": meta}

    def test_no_warning_when_all_migrated(self, searcher, caplog):
        import logging

        # All candidates have perm_metadata_version
        candidates = [self._make_candidate("f1", True), self._make_candidate("f2", True)]

        # Mock get_file_with_permissions to return accessible files
        searcher.metadata_store.get_file_with_permissions.return_value = {
            "name": "file.pdf",
            "path": "/docs",
            "mime_type": "application/pdf",
            "web_view_link": None,
            "summary": None,
            "created_time": None,
            "modified_time": None,
            "size_bytes": None,
            "permissions": [{"type": "anyone", "role": "reader"}],
        }

        with caplog.at_level(logging.WARNING, logger="gsift.search.searcher"):
            searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False
            )

        assert "permission_prefilter_skipped" not in caplog.text

    def test_warning_emitted_for_unmigrated_docs(self, searcher, caplog):
        import logging

        # Mix: one migrated, one not
        candidates = [
            self._make_candidate("f1", True),
            self._make_candidate("f2", False),  # un-migrated
        ]

        searcher.metadata_store.get_file_with_permissions.return_value = {
            "name": "file.pdf",
            "path": "/docs",
            "mime_type": "application/pdf",
            "web_view_link": None,
            "summary": None,
            "created_time": None,
            "modified_time": None,
            "size_bytes": None,
            "permissions": [{"type": "anyone", "role": "reader"}],
        }

        with caplog.at_level(logging.WARNING, logger="gsift.search.searcher"):
            searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False
            )

        assert "permission_prefilter_skipped" in caplog.text

    def test_sqlite_post_check_always_runs(self, searcher):
        """can_access_file() must be called for each result regardless of perm_metadata_version."""
        candidates = [self._make_candidate("f1", True)]

        searcher.metadata_store.get_file_with_permissions.return_value = {
            "name": "file.pdf",
            "path": "/docs",
            "mime_type": "application/pdf",
            "web_view_link": None,
            "summary": None,
            "created_time": None,
            "modified_time": None,
            "size_bytes": None,
            "permissions": [{"type": "user", "email_address": "alice@corp.com"}],
        }

        # Patch can_access_file at the searcher module's binding (imported by name)
        with patch("gsift.search.searcher.can_access_file", return_value=True) as mock_can:
            searcher._process_results(
                candidates, "alice@corp.com", limit=10, offset=0, include_summary=False
            )
            mock_can.assert_called_once()


# ---------------------------------------------------------------------------
# _process_results: type (mime_type) post-filter
# ---------------------------------------------------------------------------

class TestTypeFilter:
    """type_filter in _process_results filters by mime_type post-retrieval."""

    def _make_candidate(self, file_id: str) -> dict:
        return {"file_id": file_id, "distance": 0.1, "metadata": {"perm_metadata_version": 1}}

    def _make_file_data(self, mime_type: str) -> dict:
        return {
            "name": "file",
            "path": "/docs",
            "mime_type": mime_type,
            "web_view_link": None,
            "summary": None,
            "created_time": None,
            "modified_time": None,
            "size_bytes": None,
            "permissions": [{"type": "anyone", "role": "reader"}],
        }

    def test_type_pdf_returns_only_pdfs(self, searcher):
        """type=pdf must exclude non-PDF results."""
        candidates = [
            self._make_candidate("pdf1"),
            self._make_candidate("doc1"),
            self._make_candidate("sheet1"),
        ]

        def get_file(file_id):
            mime_map = {
                "pdf1": "application/pdf",
                "doc1": "application/vnd.google-apps.document",
                "sheet1": "application/vnd.google-apps.spreadsheet",
            }
            return self._make_file_data(mime_map[file_id])

        searcher.metadata_store.get_file_with_permissions.side_effect = get_file

        with patch("gsift.search.searcher.can_access_file", return_value=True):
            results = searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False,
                type_filter="pdf",
            )

        assert len(results) == 1
        assert results[0].file_id == "pdf1"
        assert results[0].mime_type == "application/pdf"

    def test_type_multi_returns_matching_types(self, searcher):
        """type=doc,pdf must return both Google Docs and PDFs."""
        candidates = [
            self._make_candidate("pdf1"),
            self._make_candidate("doc1"),
            self._make_candidate("sheet1"),
        ]

        def get_file(file_id):
            mime_map = {
                "pdf1": "application/pdf",
                "doc1": "application/vnd.google-apps.document",
                "sheet1": "application/vnd.google-apps.spreadsheet",
            }
            return self._make_file_data(mime_map[file_id])

        searcher.metadata_store.get_file_with_permissions.side_effect = get_file

        with patch("gsift.search.searcher.can_access_file", return_value=True):
            results = searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False,
                type_filter="doc,pdf",
            )

        result_ids = {r.file_id for r in results}
        assert result_ids == {"pdf1", "doc1"}

    def test_type_full_mime_string_accepted(self, searcher):
        """Passing a full MIME type string (not a shortcut) must also work."""
        candidates = [self._make_candidate("f1"), self._make_candidate("f2")]

        def get_file(file_id):
            mime_map = {
                "f1": "application/pdf",
                "f2": "application/vnd.google-apps.document",
            }
            return self._make_file_data(mime_map[file_id])

        searcher.metadata_store.get_file_with_permissions.side_effect = get_file

        with patch("gsift.search.searcher.can_access_file", return_value=True):
            results = searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False,
                type_filter="application/pdf",
            )

        assert len(results) == 1
        assert results[0].file_id == "f1"

    def test_no_type_filter_returns_all(self, searcher):
        """When type_filter is None, all mime types pass through."""
        candidates = [self._make_candidate("f1"), self._make_candidate("f2")]

        def get_file(file_id):
            mime_map = {
                "f1": "application/pdf",
                "f2": "application/vnd.google-apps.document",
            }
            return self._make_file_data(mime_map[file_id])

        searcher.metadata_store.get_file_with_permissions.side_effect = get_file

        with patch("gsift.search.searcher.can_access_file", return_value=True):
            results = searcher._process_results(
                candidates, "user@corp.com", limit=10, offset=0, include_summary=False,
                type_filter=None,
            )

        assert len(results) == 2
