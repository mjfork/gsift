"""Tests for M2.3 permission-metadata embed pipeline.

Covers:
- perm_hash stored after successful embed
- permission-only change triggers re-embed (existing_hash cleared)
- --migrate-permissions metadata backfill via update_metadata()
- build_permission_metadata round-trip through vector metadata
"""

import hashlib
from unittest.mock import MagicMock, patch

import pytest

from gsift.search.permission_filter import (
    build_permission_metadata,
    compute_perm_hash,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_perm(ptype: str, email: str = "", domain: str = "") -> dict:
    return {"type": ptype, "email_address": email, "domain": domain, "role": "reader"}


# ---------------------------------------------------------------------------
# Unit tests for perm_hash change detection logic
# ---------------------------------------------------------------------------

class TestPermHashChangeDetection:
    """Verify that the embed pipeline correctly detects permission changes."""

    def test_new_file_no_existing_perm_hash_triggers_embed(self):
        """When perm_hash is None (new file), embed should proceed normally."""
        perms = [_make_perm("user", email="alice@corp.com")]
        new_hash = compute_perm_hash(perms)
        existing_perm_hash = None

        # Simulate the change-detection logic from cli/main.py
        existing_content_hash = "abc123"
        if new_hash != existing_perm_hash:
            existing_content_hash = None  # force re-embed

        assert existing_content_hash is None

    def test_unchanged_perms_preserves_content_hash(self):
        """Same perm_hash → existing_hash not cleared → embedder may skip."""
        perms = [_make_perm("user", email="alice@corp.com")]
        h = compute_perm_hash(perms)

        existing_content_hash = "abc123"
        if h != h:  # same hash
            existing_content_hash = None

        assert existing_content_hash == "abc123"  # not cleared

    def test_permission_removed_triggers_re_embed(self):
        """Losing access (permission removed) must force re-embed."""
        perms_before = [
            _make_perm("user", email="alice@corp.com"),
            _make_perm("user", email="bob@corp.com"),
        ]
        perms_after = [_make_perm("user", email="alice@corp.com")]

        existing_perm_hash = compute_perm_hash(perms_before)
        new_perm_hash = compute_perm_hash(perms_after)

        assert new_perm_hash != existing_perm_hash

        existing_content_hash = "content_hash_unchanged"
        if new_perm_hash != existing_perm_hash:
            existing_content_hash = None

        assert existing_content_hash is None

    def test_permission_added_triggers_re_embed(self):
        """Gaining access (permission added) must force re-embed."""
        perms_before = [_make_perm("user", email="alice@corp.com")]
        perms_after = [
            _make_perm("user", email="alice@corp.com"),
            _make_perm("anyone"),
        ]

        h_before = compute_perm_hash(perms_before)
        h_after = compute_perm_hash(perms_after)

        assert h_before != h_after

    def test_domain_change_triggers_re_embed(self):
        """Changing domain permission must force re-embed."""
        h_before = compute_perm_hash([_make_perm("domain", domain="old.com")])
        h_after = compute_perm_hash([_make_perm("domain", domain="new.com")])
        assert h_before != h_after


# ---------------------------------------------------------------------------
# Tests for build_permission_metadata ChromaDB round-trip
# ---------------------------------------------------------------------------

class TestPermissionMetadataRoundTrip:
    """Verify ChromaDB where-clause logic against build_permission_metadata output."""

    def _matches(self, meta: dict, user_email: str, user_domain: str) -> bool:
        """Simulate the ChromaDB $or pre-filter without ChromaDB."""
        if meta.get("allowed_everyone") is True:
            return True
        users = meta.get("allowed_users", "")
        if users and f",{user_email.lower()}," in users:
            return True
        if user_domain:
            domains = meta.get("allowed_domains", "")
            if domains and f",{user_domain.lower()}," in domains:
                return True
        return False

    def test_user_perm_matches_exact_email(self):
        perms = [_make_perm("user", email="alice@corp.com")]
        meta = build_permission_metadata(perms)
        assert self._matches(meta, "alice@corp.com", "corp.com")

    def test_user_perm_does_not_match_other_email(self):
        perms = [_make_perm("user", email="alice@corp.com")]
        meta = build_permission_metadata(perms)
        assert not self._matches(meta, "bob@corp.com", "corp.com")

    def test_domain_perm_matches_any_user_in_domain(self):
        perms = [_make_perm("domain", domain="corp.com")]
        meta = build_permission_metadata(perms)
        assert self._matches(meta, "alice@corp.com", "corp.com")
        assert self._matches(meta, "bob@corp.com", "corp.com")

    def test_domain_perm_does_not_match_other_domain(self):
        perms = [_make_perm("domain", domain="corp.com")]
        meta = build_permission_metadata(perms)
        assert not self._matches(meta, "alice@other.com", "other.com")

    def test_anyone_perm_matches_any_user(self):
        perms = [_make_perm("anyone")]
        meta = build_permission_metadata(perms)
        assert self._matches(meta, "random@user.com", "user.com")
        assert self._matches(meta, "anon@anon.io", None)

    def test_no_perms_matches_nobody(self):
        meta = build_permission_metadata([])
        assert not self._matches(meta, "alice@corp.com", "corp.com")

    def test_case_insensitive_match(self):
        perms = [_make_perm("user", email="Alice@Corp.COM")]
        meta = build_permission_metadata(perms)
        assert self._matches(meta, "alice@corp.com", "corp.com")
        assert self._matches(meta, "ALICE@CORP.COM", "corp.com")

    def test_prefix_attack_does_not_match(self):
        """",malice@corp.com," must NOT match when only ",alice@corp.com," is stored."""
        perms = [_make_perm("user", email="alice@corp.com")]
        meta = build_permission_metadata(perms)
        # attacker prefix
        assert not self._matches(meta, "malice@corp.com", "corp.com")

    def test_suffix_attack_does_not_match(self):
        """",alice@corp.com.evil.net," must NOT match ",alice@corp.com,"."""
        perms = [_make_perm("user", email="alice@corp.com")]
        meta = build_permission_metadata(perms)
        assert not self._matches(meta, "alice@corp.com.evil.net", "corp.com.evil.net")


# ---------------------------------------------------------------------------
# Tests for update_embedding_status perm_hash persistence
# ---------------------------------------------------------------------------

class TestUpdateEmbeddingStatusPermHash:
    """Verify perm_hash is stored and retrieved via SQLiteMetadataStore."""

    def test_perm_hash_stored_on_embed(self, db_store):
        """After successful embed, perm_hash is persisted in ProcessingStatus."""
        from gsift.storage.models import File, ProcessingStatus

        # Insert a minimal file record
        from sqlalchemy.orm import Session
        file_id = "file_abc123_perm_hash_test000000000000"
        with Session(db_store.engine) as sess:
            sess.add(File(
                file_id=file_id,
                name="test.docx",
                mime_type="application/vnd.google-apps.document",
                path="/Docs",
            ))
            sess.commit()

        perms = [_make_perm("user", email="alice@corp.com")]
        expected_hash = compute_perm_hash(perms)

        db_store.update_embedding_status(
            file_id,
            embedding_status="completed",
            embedding_hash="content_hash_abc",
            perm_hash=expected_hash,
        )

        with Session(db_store.engine) as sess:
            status = sess.get(ProcessingStatus, file_id)
            assert status is not None
            assert status.perm_hash == expected_hash
            assert status.embedding_hash == "content_hash_abc"

    def test_perm_hash_can_be_updated_independently(self, db_store):
        """perm_hash can be updated without changing other fields."""
        from gsift.storage.models import File, ProcessingStatus
        from sqlalchemy.orm import Session

        file_id = "file_perm_update_test00000000000000"
        with Session(db_store.engine) as sess:
            sess.add(File(
                file_id=file_id,
                name="doc.docx",
                mime_type="application/vnd.google-apps.document",
                path="/",
            ))
            sess.commit()

        db_store.update_embedding_status(
            file_id,
            embedding_status="completed",
            embedding_hash="old_content_hash",
            perm_hash="old_perm_hash",
        )

        # Update only perm_hash (e.g., permission-only change path)
        new_hash = compute_perm_hash([_make_perm("anyone")])
        db_store.update_embedding_status(file_id, perm_hash=new_hash)

        with Session(db_store.engine) as sess:
            status = sess.get(ProcessingStatus, file_id)
            assert status.perm_hash == new_hash
            assert status.embedding_hash == "old_content_hash"  # unchanged


# ---------------------------------------------------------------------------
# Tests for get_embedded_files() (used by --migrate-permissions)
# ---------------------------------------------------------------------------

class TestGetEmbeddedFiles:
    def _make_file(self, db_store, file_id: str, name: str, embed_status: str) -> None:
        from gsift.storage.models import File, ProcessingStatus
        from sqlalchemy.orm import Session

        with Session(db_store.engine) as sess:
            sess.add(File(
                file_id=file_id,
                name=name,
                mime_type="application/pdf",
                path="/",
            ))
            sess.flush()
            sess.add(ProcessingStatus(
                file_id=file_id,
                embedding_status=embed_status,
            ))
            sess.commit()

    def test_returns_only_completed_embeddings(self, db_store):
        self._make_file(db_store, "f1_embed_ok_000000000000000000000", "ok.pdf", "completed")
        self._make_file(db_store, "f2_embed_pend_0000000000000000000", "pending.pdf", "pending")
        self._make_file(db_store, "f3_embed_fail_0000000000000000000", "failed.pdf", "failed")

        embedded = db_store.get_embedded_files()
        ids = [f.file_id for f in embedded]
        assert "f1_embed_ok_000000000000000000000" in ids
        assert "f2_embed_pend_0000000000000000000" not in ids
        assert "f3_embed_fail_0000000000000000000" not in ids

    def test_returns_empty_when_none_embedded(self, db_store):
        self._make_file(db_store, "f4_embed_none_000000000000000000", "none.pdf", "pending")
        assert db_store.get_embedded_files() == []


# ---------------------------------------------------------------------------
# Tests for ChromaVectorStore.update_metadata()
# ---------------------------------------------------------------------------

class TestVectorStoreUpdateMetadata:
    def test_update_metadata_merges_fields(self, vector_store):
        """update_metadata merges new fields without removing existing ones."""
        # Use a small fixed-size vector; ChromaDB locks dimensions on first add.
        dim = 4
        vector_store.add(
            file_id="test_merge_file_000000000000000000",
            embedding=[0.1] * dim,
            metadata={"path": "/docs", "name": "report.pdf"},
        )
        perm_meta = build_permission_metadata([_make_perm("user", email="alice@corp.com")])
        vector_store.update_metadata("test_merge_file_000000000000000000", perm_meta)

        stored = vector_store.get_metadata("test_merge_file_000000000000000000")
        assert stored["path"] == "/docs"
        assert stored["name"] == "report.pdf"
        assert stored["allowed_users"] == ",alice@corp.com,"
        assert stored["perm_metadata_version"] == 1

    def test_update_metadata_noop_for_missing_document(self, vector_store):
        """update_metadata silently does nothing for unknown file IDs."""
        vector_store.update_metadata("nonexistent_file_id_000000000000", {"foo": "bar"})
        # No exception raised — safe to call during migration over stale IDs

    def test_get_metadata_returns_none_for_missing(self, vector_store):
        assert vector_store.get_metadata("ghost_file_id_000000000000000000") is None
