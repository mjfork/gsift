"""Tests for M4.2 — Periodic Permission Refresh.

Covers:
- get_files_needing_permission_refresh: interval selection and batch cap
- refresh_file_permissions: timestamp update and 403/inaccessible handling
- upsert_file_with_permissions: stamps permissions_refreshed_at
- _run_permission_refresh helper: drives stats and handles API errors
"""

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gsift.storage.metadata import SQLiteMetadataStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _upsert(store: SQLiteMetadataStore, file_id: str, **extra) -> None:
    """Insert a minimal file + permissions into the store."""
    store.upsert_file_with_permissions(
        file_id=file_id,
        metadata={
            "name": f"{file_id}.pdf",
            "mime_type": "application/pdf",
            "path": f"/{file_id}.pdf",
            **extra,
        },
        permissions=[],
    )


def _backdate(store: SQLiteMetadataStore, file_id: str, hours_ago: int) -> None:
    """Manually set permissions_refreshed_at to hours_ago in the past."""
    from sqlalchemy.orm import Session
    from gsift.storage.models import File

    ts = datetime.utcnow() - timedelta(hours=hours_ago)
    with Session(store.engine) as session:
        f = session.get(File, file_id)
        f.permissions_refreshed_at = ts
        session.commit()


def _get_refreshed_at(store: SQLiteMetadataStore, file_id: str):
    """Return the permissions_refreshed_at timestamp for a file."""
    from sqlalchemy.orm import Session
    from gsift.storage.models import File

    with Session(store.engine) as session:
        f = session.get(File, file_id)
        return f.permissions_refreshed_at if f else None


def _get_permissions(store: SQLiteMetadataStore, file_id: str) -> list:
    """Return permission rows for a file."""
    result = store.get_file_with_permissions(file_id)
    return result["permissions"] if result else []


# ---------------------------------------------------------------------------
# get_files_needing_permission_refresh
# ---------------------------------------------------------------------------

class TestGetFilesNeedingPermissionRefresh:

    def test_null_refreshed_at_is_included(self, db_store):
        """Files that have never been refreshed (NULL) are always selected."""
        _upsert(db_store, "f1")
        # Force NULL (upsert stamps it; override manually)
        from sqlalchemy.orm import Session
        from gsift.storage.models import File
        with Session(db_store.engine) as s:
            f = s.get(File, "f1")
            f.permissions_refreshed_at = None
            s.commit()

        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        assert "f1" in result

    def test_fresh_file_excluded(self, db_store):
        """Files refreshed within the interval are excluded."""
        _upsert(db_store, "f1")
        # upsert stamps now — well within 24h interval
        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        assert "f1" not in result

    def test_stale_file_included(self, db_store):
        """Files refreshed longer ago than the interval are included."""
        _upsert(db_store, "f1")
        _backdate(db_store, "f1", hours_ago=25)

        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        assert "f1" in result

    def test_batch_size_cap(self, db_store):
        """Returned list is capped at batch_size."""
        for i in range(10):
            _upsert(db_store, f"f{i}")
            _backdate(db_store, f"f{i}", hours_ago=48)

        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=3
        )
        assert len(result) == 3

    def test_oldest_first_ordering(self, db_store):
        """Files are ordered oldest-first so the most stale are prioritised."""
        _upsert(db_store, "f_old")
        _backdate(db_store, "f_old", hours_ago=72)

        _upsert(db_store, "f_mid")
        _backdate(db_store, "f_mid", hours_ago=48)

        _upsert(db_store, "f_new")
        _backdate(db_store, "f_new", hours_ago=25)

        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        # All three are stale; oldest must come first
        assert result[0] == "f_old"
        assert result[1] == "f_mid"
        assert result[2] == "f_new"

    def test_empty_when_no_stale_files(self, db_store):
        """Returns empty list when all files are fresh."""
        _upsert(db_store, "f1")
        _upsert(db_store, "f2")
        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        assert result == []

    def test_null_sorted_before_dated(self, db_store):
        """NULL timestamps (never refreshed) appear before stale-dated files."""
        _upsert(db_store, "f_dated")
        _backdate(db_store, "f_dated", hours_ago=48)

        _upsert(db_store, "f_null")
        from sqlalchemy.orm import Session
        from gsift.storage.models import File
        with Session(db_store.engine) as s:
            f = s.get(File, "f_null")
            f.permissions_refreshed_at = None
            s.commit()

        result = db_store.get_files_needing_permission_refresh(
            interval_hours=24, batch_size=10
        )
        assert result[0] == "f_null"


# ---------------------------------------------------------------------------
# refresh_file_permissions
# ---------------------------------------------------------------------------

class TestRefreshFilePermissions:

    def test_updates_permissions_refreshed_at(self, db_store):
        """After refresh, permissions_refreshed_at must be recent (within 5s)."""
        _upsert(db_store, "f1")
        _backdate(db_store, "f1", hours_ago=48)

        before = datetime.utcnow()
        db_store.refresh_file_permissions("f1", [])
        after = datetime.utcnow()

        ts = _get_refreshed_at(db_store, "f1")
        assert ts is not None
        assert before <= ts <= after

    def test_replaces_permissions_with_new_set(self, db_store):
        """New permissions replace old ones entirely."""
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "x.pdf", "mime_type": "application/pdf", "path": "/x.pdf"},
            permissions=[{"id": "old_perm", "type": "user", "role": "reader",
                          "emailAddress": "old@example.com"}],
        )

        new_perms = [
            {"id": "new_perm", "type": "user", "role": "writer",
             "emailAddress": "new@example.com"}
        ]
        db_store.refresh_file_permissions("f1", new_perms)

        perms = _get_permissions(db_store, "f1")
        emails = [p["email_address"] for p in perms]
        assert "new@example.com" in emails
        assert "old@example.com" not in emails

    def test_clears_permissions_on_empty_list(self, db_store):
        """Passing empty list clears all permissions (inaccessible file)."""
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "x.pdf", "mime_type": "application/pdf", "path": "/x.pdf"},
            permissions=[{"id": "p1", "type": "user", "role": "reader",
                          "emailAddress": "alice@example.com"}],
        )
        db_store.refresh_file_permissions("f1", [])
        assert _get_permissions(db_store, "f1") == []

    def test_noop_for_missing_file(self, db_store):
        """refresh_file_permissions on a missing file must not raise."""
        db_store.refresh_file_permissions("nonexistent", [])  # should not raise

    def test_stores_inherited_permission_details(self, db_store):
        """permissionDetails inheritance info is persisted correctly."""
        _upsert(db_store, "f1")
        inherited_perm = {
            "id": "p1",
            "type": "user",
            "role": "reader",
            "emailAddress": "user@example.com",
            "permissionDetails": [
                {"permissionType": "file", "role": "reader",
                 "inherited": True, "inheritedFrom": "parent_folder_id"}
            ],
        }
        db_store.refresh_file_permissions("f1", [inherited_perm])
        perms = _get_permissions(db_store, "f1")
        assert len(perms) == 1
        assert perms[0]["inherited"] is True
        assert perms[0]["inherited_from"] == "parent_folder_id"


# ---------------------------------------------------------------------------
# upsert_file_with_permissions stamps permissions_refreshed_at
# ---------------------------------------------------------------------------

class TestUpsertFileWithPermissionsStamp:

    def test_stamps_permissions_refreshed_at_on_new_file(self, db_store):
        before = datetime.utcnow()
        _upsert(db_store, "f1")
        after = datetime.utcnow()

        ts = _get_refreshed_at(db_store, "f1")
        assert ts is not None
        assert before <= ts <= after

    def test_updates_permissions_refreshed_at_on_re_upsert(self, db_store):
        _upsert(db_store, "f1")
        _backdate(db_store, "f1", hours_ago=48)

        before = datetime.utcnow()
        _upsert(db_store, "f1")
        after = datetime.utcnow()

        ts = _get_refreshed_at(db_store, "f1")
        assert before <= ts <= after


# ---------------------------------------------------------------------------
# _run_permission_refresh helper
# ---------------------------------------------------------------------------

class TestRunPermissionRefresh:
    """Tests for the CLI helper that drives the refresh batch."""

    def _make_store_with_stale_file(self, tmp_path: Path) -> SQLiteMetadataStore:
        store = SQLiteMetadataStore(tmp_path / "test.db")
        store.initialize()
        _upsert(store, "f1")
        _backdate(store, "f1", hours_ago=48)
        return store

    def test_refreshes_stale_files(self, tmp_path):
        from gsift.crawler.perm_refresh import run_permission_refresh_batch as _run_permission_refresh

        store = self._make_store_with_stale_file(tmp_path)
        mock_drive = MagicMock()
        mock_drive.get_file_permissions.return_value = [
            {"id": "p1", "type": "anyone", "role": "reader"}
        ]

        refreshed, errors = _run_permission_refresh(
            drive_service=mock_drive,
            metadata_store=store,
            interval_hours=24,
            batch_size=100,
        )

        assert refreshed == 1
        assert errors == 0
        mock_drive.get_file_permissions.assert_called_once_with("f1")
        store.close()

    def test_clears_permissions_on_403(self, tmp_path):
        """When Drive returns None (403/404), permissions are cleared."""
        from gsift.crawler.perm_refresh import run_permission_refresh_batch as _run_permission_refresh

        store = self._make_store_with_stale_file(tmp_path)
        # Give the file some permissions first
        store.upsert_file_with_permissions(
            "f1",
            {"name": "f1.pdf", "mime_type": "application/pdf", "path": "/f1.pdf"},
            permissions=[{"id": "p1", "type": "user", "role": "reader",
                          "emailAddress": "alice@example.com"}],
        )
        _backdate(store, "f1", hours_ago=48)

        mock_drive = MagicMock()
        mock_drive.get_file_permissions.return_value = None  # 403/404

        refreshed, errors = _run_permission_refresh(
            drive_service=mock_drive,
            metadata_store=store,
            interval_hours=24,
            batch_size=100,
        )

        assert refreshed == 1  # counted as refreshed (cleared counts)
        assert errors == 0
        assert _get_permissions(store, "f1") == []
        store.close()

    def test_counts_api_errors(self, tmp_path):
        """Unexpected API exceptions increment the error counter."""
        from gsift.crawler.perm_refresh import run_permission_refresh_batch as _run_permission_refresh
        from googleapiclient.errors import HttpError

        store = self._make_store_with_stale_file(tmp_path)
        mock_drive = MagicMock()

        # Simulate a 500 server error that bubbles through get_file_permissions
        mock_drive.get_file_permissions.side_effect = RuntimeError("API flake")

        refreshed, errors = _run_permission_refresh(
            drive_service=mock_drive,
            metadata_store=store,
            interval_hours=24,
            batch_size=100,
        )

        assert refreshed == 0
        assert errors == 1
        store.close()

    def test_batch_size_limits_api_calls(self, tmp_path):
        """Only batch_size files are fetched per run."""
        from gsift.crawler.perm_refresh import run_permission_refresh_batch as _run_permission_refresh

        store = SQLiteMetadataStore(tmp_path / "test.db")
        store.initialize()
        for i in range(10):
            _upsert(store, f"f{i}")
            _backdate(store, f"f{i}", hours_ago=48)

        mock_drive = MagicMock()
        mock_drive.get_file_permissions.return_value = []

        refreshed, errors = _run_permission_refresh(
            drive_service=mock_drive,
            metadata_store=store,
            interval_hours=24,
            batch_size=3,
        )

        assert refreshed == 3
        assert mock_drive.get_file_permissions.call_count == 3
        store.close()

    def test_returns_zero_when_no_stale_files(self, tmp_path):
        """Returns (0, 0) when all files have fresh permissions."""
        from gsift.crawler.perm_refresh import run_permission_refresh_batch as _run_permission_refresh

        store = SQLiteMetadataStore(tmp_path / "test.db")
        store.initialize()
        _upsert(store, "f1")  # fresh — just inserted

        mock_drive = MagicMock()

        refreshed, errors = _run_permission_refresh(
            drive_service=mock_drive,
            metadata_store=store,
            interval_hours=24,
            batch_size=100,
        )

        assert refreshed == 0
        assert errors == 0
        mock_drive.get_file_permissions.assert_not_called()
        store.close()
