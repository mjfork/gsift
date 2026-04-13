"""Tests for gsift.crawler.sync — change classification and sync stats."""

import pytest
from unittest.mock import MagicMock

from gsift.crawler.sync import (
    ChangeAction,
    IncrementalSync,
    ProcessedChange,
    SyncStats,
    hash_paths,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_sync(existing_file=None):
    """Create IncrementalSync with mocked drive + metadata store."""
    drive = MagicMock()
    metadata_store = MagicMock()
    metadata_store.get_file.return_value = existing_file
    sync = IncrementalSync(
        drive_service=drive,
        metadata_store=metadata_store,
    )
    return sync, metadata_store


# ---------------------------------------------------------------------------
# classify_change
# ---------------------------------------------------------------------------

class TestClassifyChange:
    def test_removed_flag_yields_delete(self):
        sync, _ = make_sync()
        change = {"fileId": "abc123", "removed": True}
        result = sync.classify_change(change)
        assert result.action == ChangeAction.DELETE
        assert result.file_id == "abc123"

    def test_trashed_file_yields_delete(self):
        sync, _ = make_sync()
        change = {"fileId": "abc123", "removed": False, "file": {"trashed": True}}
        result = sync.classify_change(change)
        assert result.action == ChangeAction.DELETE

    def test_missing_file_data_yields_skip(self):
        sync, _ = make_sync()
        change = {"fileId": "abc123", "removed": False, "file": None}
        result = sync.classify_change(change)
        assert result.action == ChangeAction.SKIP

    def test_new_file_not_in_index_yields_add(self):
        sync, mock_store = make_sync(existing_file=None)
        change = {
            "fileId": "newfile1",
            "removed": False,
            "file": {"name": "report.pdf", "mimeType": "application/pdf"},
        }
        result = sync.classify_change(change)
        assert result.action == ChangeAction.ADD
        assert result.file_data["name"] == "report.pdf"
        mock_store.get_file.assert_called_once_with("newfile1")

    def test_name_changed_yields_reprocess(self):
        existing = {
            "name": "old_name.pdf",
            "path": "/Finance/old_name.pdf",
            "md5_checksum": "abc123",
        }
        sync, _ = make_sync(existing_file=existing)
        change = {
            "fileId": "existingfile",
            "removed": False,
            "file": {"name": "new_name.pdf", "mimeType": "application/pdf", "md5Checksum": "abc123"},
        }
        result = sync.classify_change(change)
        assert result.action == ChangeAction.REPROCESS
        assert result.old_name == "old_name.pdf"
        assert result.old_path == "/Finance/old_name.pdf"

    def test_md5_changed_yields_reprocess(self):
        existing = {
            "name": "report.pdf",
            "path": "/Finance/report.pdf",
            "md5_checksum": "old_hash_abc",
        }
        sync, _ = make_sync(existing_file=existing)
        change = {
            "fileId": "existingfile",
            "removed": False,
            "file": {
                "name": "report.pdf",
                "mimeType": "application/pdf",
                "md5Checksum": "new_hash_xyz",
            },
        }
        result = sync.classify_change(change)
        assert result.action == ChangeAction.REPROCESS

    def test_same_name_and_md5_yields_update_metadata(self):
        existing = {
            "name": "report.pdf",
            "path": "/Finance/report.pdf",
            "md5_checksum": "abc123",
        }
        sync, _ = make_sync(existing_file=existing)
        change = {
            "fileId": "existingfile",
            "removed": False,
            "file": {
                "name": "report.pdf",
                "mimeType": "application/pdf",
                "md5Checksum": "abc123",
            },
        }
        result = sync.classify_change(change)
        assert result.action == ChangeAction.UPDATE_METADATA

    def test_google_doc_without_md5_yields_update_metadata(self):
        """Google Workspace files (Docs, Sheets) don't have md5 — should be UPDATE_METADATA."""
        existing = {
            "name": "Budget.gdoc",
            "path": "/Finance/Budget.gdoc",
            "md5_checksum": None,
        }
        sync, _ = make_sync(existing_file=existing)
        change = {
            "fileId": "docfile",
            "removed": False,
            "file": {
                "name": "Budget.gdoc",
                "mimeType": "application/vnd.google-apps.document",
                # No md5Checksum
            },
        }
        result = sync.classify_change(change)
        assert result.action == ChangeAction.UPDATE_METADATA

    def test_result_is_processed_change_dataclass(self):
        sync, _ = make_sync()
        change = {"fileId": "abc", "removed": True}
        result = sync.classify_change(change)
        assert isinstance(result, ProcessedChange)


# ---------------------------------------------------------------------------
# SyncStats
# ---------------------------------------------------------------------------

class TestSyncStats:
    def test_format_summary_no_changes(self):
        stats = SyncStats()
        assert stats.format_summary() == "No changes"

    def test_format_summary_with_adds(self):
        stats = SyncStats(added=3)
        assert "3 new" in stats.format_summary()

    def test_format_summary_with_multiple_actions(self):
        stats = SyncStats(added=2, updated=1, deleted=3, reprocessed=1)
        summary = stats.format_summary()
        assert "2 new" in summary
        assert "1 updated" in summary
        assert "3 deleted" in summary
        assert "1 reprocessed" in summary

    def test_to_dict_status_success_when_no_failures(self):
        stats = SyncStats(added=5, failed=0)
        d = stats.to_dict()
        assert d["status"] == "success"
        assert d["added"] == 5

    def test_to_dict_status_partial_when_failures(self):
        stats = SyncStats(added=3, failed=2)
        d = stats.to_dict()
        assert d["status"] == "partial"
        assert d["failed"] == 2

    def test_to_dict_mode_incremental(self):
        stats = SyncStats(is_incremental=True)
        assert stats.to_dict()["mode"] == "incremental"

    def test_to_dict_mode_full(self):
        stats = SyncStats(is_incremental=False)
        assert stats.to_dict()["mode"] == "full"


# ---------------------------------------------------------------------------
# hash_paths
# ---------------------------------------------------------------------------

class TestHashPaths:
    def test_order_independent(self):
        h1 = hash_paths(["/a", "/b", "/c"])
        h2 = hash_paths(["/c", "/a", "/b"])
        assert h1 == h2

    def test_different_paths_produce_different_hash(self):
        assert hash_paths(["/a"]) != hash_paths(["/b"])

    def test_empty_paths_returns_valid_hash(self):
        h = hash_paths([])
        assert isinstance(h, str)
        assert len(h) == 64  # SHA256 hex digest length

    def test_same_paths_same_hash(self):
        assert hash_paths(["/x", "/y"]) == hash_paths(["/x", "/y"])


# ---------------------------------------------------------------------------
# should_do_incremental
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# process_change — integration with mocked stores
# ---------------------------------------------------------------------------

class TestProcessChange:
    def test_delete_calls_delete_file(self):
        sync, mock_store = make_sync()
        change = ProcessedChange(file_id="file1", action=ChangeAction.DELETE)
        result = sync.process_change(change)
        assert result is True
        mock_store.delete_file.assert_called_once_with("file1")
        assert sync._stats.deleted == 1

    def test_delete_also_removes_from_vector_store(self):
        drive = MagicMock()
        meta = MagicMock()
        vectors = MagicMock()
        sync = IncrementalSync(drive_service=drive, metadata_store=meta, vector_store=vectors)
        change = ProcessedChange(file_id="file1", action=ChangeAction.DELETE)
        sync.process_change(change)
        vectors.delete.assert_called_once_with("file1")

    def test_delete_tolerates_vector_store_error(self):
        """Vector store delete failures must not propagate (file may not exist)."""
        drive = MagicMock()
        meta = MagicMock()
        vectors = MagicMock()
        vectors.delete.side_effect = Exception("not found")
        sync = IncrementalSync(drive_service=drive, metadata_store=meta, vector_store=vectors)
        change = ProcessedChange(file_id="file1", action=ChangeAction.DELETE)
        result = sync.process_change(change)
        assert result is True  # error swallowed

    def test_skip_increments_skipped_stat(self):
        sync, _ = make_sync()
        change = ProcessedChange(file_id="file1", action=ChangeAction.SKIP)
        result = sync.process_change(change)
        assert result is True
        assert sync._stats.skipped == 1

    def test_add_calls_upsert_with_permissions(self):
        sync, mock_store = make_sync()
        file_data = {
            "name": "new.pdf",
            "mimeType": "application/pdf",
            "parents": ["parent123"],
            "permissions": [{"id": "p1", "type": "anyone", "role": "reader"}],
        }
        change = ProcessedChange(file_id="file1", action=ChangeAction.ADD, file_data=file_data)
        result = sync.process_change(change)
        assert result is True
        mock_store.upsert_file_with_permissions.assert_called_once()
        call_kwargs = mock_store.upsert_file_with_permissions.call_args
        assert call_kwargs.kwargs["file_id"] == "file1"
        assert call_kwargs.kwargs["metadata"]["name"] == "new.pdf"
        assert sync._stats.added == 1

    def test_add_folder_path_gets_trailing_slash(self):
        sync, mock_store = make_sync()
        file_data = {
            "name": "MyFolder",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [],
            "permissions": [],
        }
        change = ProcessedChange(file_id="folder1", action=ChangeAction.ADD, file_data=file_data)
        sync.process_change(change)
        call_kwargs = mock_store.upsert_file_with_permissions.call_args
        assert call_kwargs.kwargs["metadata"]["path"].endswith("/")

    def test_update_metadata_increments_updated_stat(self):
        sync, mock_store = make_sync()
        file_data = {"name": "doc.pdf", "mimeType": "application/pdf", "parents": [], "permissions": []}
        change = ProcessedChange(file_id="file1", action=ChangeAction.UPDATE_METADATA, file_data=file_data)
        result = sync.process_change(change)
        assert result is True
        mock_store.upsert_file_with_permissions.assert_called_once()
        assert sync._stats.updated == 1

    def test_reprocess_resets_processing_statuses(self):
        sync, mock_store = make_sync()
        file_data = {"name": "doc.pdf", "mimeType": "application/pdf", "parents": [], "permissions": []}
        change = ProcessedChange(file_id="file1", action=ChangeAction.REPROCESS, file_data=file_data)
        result = sync.process_change(change)
        assert result is True
        mock_store.update_processing_status.assert_called_once_with(
            file_id="file1",
            extraction_status="pending",
            summary_status="pending",
        )
        mock_store.update_embedding_status.assert_called_once_with(
            file_id="file1",
            embedding_status="pending",
        )
        assert sync._stats.reprocessed == 1

    def test_exception_adds_to_retry_queue(self):
        sync, mock_store = make_sync()
        mock_store.delete_file.side_effect = RuntimeError("DB locked")
        change = ProcessedChange(file_id="file1", action=ChangeAction.DELETE)
        result = sync.process_change(change)
        assert result is False
        mock_store.add_to_retry_queue.assert_called_once()
        assert sync._stats.failed == 1

    def test_size_bytes_parsed_when_present(self):
        sync, mock_store = make_sync()
        file_data = {
            "name": "big.pdf",
            "mimeType": "application/pdf",
            "parents": [],
            "permissions": [],
            "size": "204800",
        }
        change = ProcessedChange(file_id="file1", action=ChangeAction.ADD, file_data=file_data)
        sync.process_change(change)
        metadata = mock_store.upsert_file_with_permissions.call_args.kwargs["metadata"]
        assert metadata["size_bytes"] == 204800


# ---------------------------------------------------------------------------
# process_retry_queue
# ---------------------------------------------------------------------------

class TestProcessRetryQueue:
    def test_empty_queue_returns_zero(self):
        drive, store = MagicMock(), MagicMock()
        store.get_retry_queue.return_value = []
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        assert sync.process_retry_queue() == 0

    def test_delete_entry_processed_and_removed(self):
        drive, store = MagicMock(), MagicMock()
        store.get_retry_queue.return_value = [
            {"file_id": "f1", "operation": "delete", "file_data": None}
        ]
        store.delete_file.return_value = None
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        count = sync.process_retry_queue()
        assert count == 1
        store.remove_from_retry_queue.assert_called_once_with("f1")

    def test_add_entry_with_file_data_processed(self):
        drive, store = MagicMock(), MagicMock()
        store.get_file.return_value = None
        store.get_retry_queue.return_value = [
            {"file_id": "f1", "operation": "add", "file_data": {"name": "doc.pdf", "mimeType": "application/pdf", "parents": [], "permissions": []}}
        ]
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        count = sync.process_retry_queue()
        assert count == 1

    def test_entry_without_file_data_and_non_delete_skipped(self):
        """Entries with no file_data and operation != delete cannot be retried."""
        drive, store = MagicMock(), MagicMock()
        store.get_retry_queue.return_value = [
            {"file_id": "f1", "operation": "add", "file_data": None}
        ]
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        count = sync.process_retry_queue()
        assert count == 0
        store.remove_from_retry_queue.assert_not_called()


# ---------------------------------------------------------------------------
# sync() method
# ---------------------------------------------------------------------------

class TestSync:
    def _make_sync_with_changes(self, changes_list, batch_token="new_token_456"):
        """Build IncrementalSync where drive.list_changes yields one batch."""
        drive, store = MagicMock(), MagicMock()
        store.get_file.return_value = None  # all changes are new files
        # drive.list_changes is a generator that yields (batch, token)
        drive.list_changes.return_value = iter([(changes_list, batch_token)])
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        return sync, store

    def test_sync_add_increments_stats(self):
        changes = [
            {"fileId": "f1", "removed": False, "file": {"name": "a.pdf", "mimeType": "application/pdf", "parents": [], "permissions": []}},
        ]
        sync, _ = self._make_sync_with_changes(changes)
        stats, new_token = sync.sync("old_token")
        assert stats.added == 1
        assert new_token == "new_token_456"

    def test_sync_delete_increments_stats(self):
        changes = [{"fileId": "f1", "removed": True}]
        sync, _ = self._make_sync_with_changes(changes)
        stats, _ = sync.sync("old_token")
        assert stats.deleted == 1

    def test_sync_dry_run_does_not_update_token(self):
        changes = [{"fileId": "f1", "removed": True}]
        sync, store = self._make_sync_with_changes(changes)
        stats, new_token = sync.sync("old_token", dry_run=True)
        assert new_token is None
        # In dry-run, upsert should NOT be called
        store.delete_file.assert_not_called()

    def test_sync_dry_run_counts_actions(self):
        changes = [
            {"fileId": "f1", "removed": True},
            {"fileId": "f2", "removed": False, "file": {"name": "b.pdf", "mimeType": "application/pdf", "parents": [], "permissions": []}},
        ]
        sync, _ = self._make_sync_with_changes(changes)
        stats, _ = sync.sync("old_token", dry_run=True)
        assert stats.deleted == 1
        assert stats.added == 1

    def test_sync_empty_changes_returns_no_changes(self):
        sync, _ = self._make_sync_with_changes([])
        stats, _ = sync.sync("old_token")
        assert stats.format_summary() == "No changes"

    def test_sync_stats_property(self):
        sync, _ = self._make_sync_with_changes([])
        sync.sync("old_token")
        assert sync.stats is sync._stats


# ---------------------------------------------------------------------------
# Regression tests — cascading delete
# ---------------------------------------------------------------------------

class TestCascadingDelete:
    def test_deleted_file_not_in_search_results(self, vector_store):
        """Regression: IncrementalSync.process_change DELETE removes vector so
        file no longer appears in query results."""
        from unittest.mock import MagicMock

        file_id = "file_to_delete_abc123"
        embedding = [0.1] * 16
        vector_store.add(file_id, embedding, {"name": "gone.pdf", "path": "/docs/gone.pdf"})

        # Confirm it's in the store before deletion
        vector_store.add("anchor", [0.9] * 16, {"name": "anchor.pdf", "path": "/anchor.pdf"})
        results_before = vector_store.query(embedding, n_results=10)
        assert any(r["file_id"] == file_id for r in results_before)

        # Run process_change DELETE with the real vector store
        drive = MagicMock()
        meta = MagicMock()
        sync = IncrementalSync(drive_service=drive, metadata_store=meta, vector_store=vector_store)
        change = ProcessedChange(file_id=file_id, action=ChangeAction.DELETE)
        result = sync.process_change(change)

        assert result is True
        results_after = vector_store.query(embedding, n_results=10)
        assert not any(r["file_id"] == file_id for r in results_after)

    def test_vector_delete_is_idempotent(self, vector_store):
        """Deleting an already-absent file_id must not raise."""
        vector_store.delete("nonexistent_file_xyz")  # Must not raise
        vector_store.delete("nonexistent_file_xyz")  # Second call also safe


class TestShouldDoIncremental:
    def test_force_full_returns_false(self):
        drive, store = MagicMock(), MagicMock()
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        can, reason = sync.should_do_incremental(force_full=True)
        assert can is False
        assert reason  # non-empty reason

    def test_no_sync_state_returns_false(self):
        drive, store = MagicMock(), MagicMock()
        store.get_sync_state.return_value = None
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        can, reason = sync.should_do_incremental()
        assert can is False
        assert "token" in reason.lower() or "full" in reason.lower()

    def test_no_change_token_returns_false(self):
        drive, store = MagicMock(), MagicMock()
        store.get_sync_state.return_value = {"change_token": None, "indexed_path_hash": None}
        sync = IncrementalSync(drive_service=drive, metadata_store=store)
        can, _ = sync.should_do_incremental()
        assert can is False

    def test_valid_token_returns_true(self):
        drive, store = MagicMock(), MagicMock()
        store.get_sync_state.return_value = {
            "change_token": "token_abc123",
            "indexed_path_hash": None,
        }
        sync = IncrementalSync(drive_service=drive, metadata_store=store, indexed_paths=[])
        can, _ = sync.should_do_incremental()
        assert can is True

    def test_indexed_paths_changed_returns_false(self):
        """If the indexed path hash no longer matches, force full re-index."""
        drive, store = MagicMock(), MagicMock()
        store.get_sync_state.return_value = {
            "change_token": "token_abc123",
            "indexed_path_hash": "old_hash_xyz",
        }
        sync = IncrementalSync(
            drive_service=drive,
            metadata_store=store,
            indexed_paths=["/different/path"],
        )
        can, reason = sync.should_do_incremental()
        assert can is False
        assert "path" in reason.lower()
