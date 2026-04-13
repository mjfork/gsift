"""Tests for gsift.storage.metadata — SQLiteMetadataStore."""

import pytest

from gsift.storage.metadata import SQLiteMetadataStore


# ---------------------------------------------------------------------------
# upsert_file
# ---------------------------------------------------------------------------

class TestUpsertFile:
    def test_insert_new_file(self, db_store):
        db_store.upsert_file(
            "file1",
            {"name": "test.pdf", "mime_type": "application/pdf", "path": "/test.pdf"},
        )
        result = db_store.get_file("file1")
        assert result is not None
        assert result["file_id"] == "file1"
        assert result["name"] == "test.pdf"
        assert result["mime_type"] == "application/pdf"

    def test_update_existing_file(self, db_store):
        db_store.upsert_file(
            "file1",
            {"name": "old.pdf", "mime_type": "application/pdf", "path": "/old.pdf"},
        )
        db_store.upsert_file(
            "file1",
            {"name": "new.pdf", "mime_type": "application/pdf", "path": "/new.pdf"},
        )
        result = db_store.get_file("file1")
        assert result["name"] == "new.pdf"
        assert result["path"] == "/new.pdf"


# ---------------------------------------------------------------------------
# get_file
# ---------------------------------------------------------------------------

class TestGetFile:
    def test_returns_none_for_missing_file(self, db_store):
        assert db_store.get_file("does_not_exist") is None

    def test_returns_dict_for_existing_file(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "doc.txt", "mime_type": "text/plain", "path": "/doc.txt"},
        )
        result = db_store.get_file("f1")
        assert isinstance(result, dict)
        assert result["mime_type"] == "text/plain"

    def test_returned_dict_has_required_keys(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        result = db_store.get_file("f1")
        for key in ("file_id", "name", "mime_type", "path"):
            assert key in result


# ---------------------------------------------------------------------------
# delete_file
# ---------------------------------------------------------------------------

class TestDeleteFile:
    def test_delete_existing_file(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "a.pdf", "mime_type": "application/pdf", "path": "/a.pdf"},
        )
        db_store.delete_file("f1")
        assert db_store.get_file("f1") is None

    def test_delete_nonexistent_file_is_noop(self, db_store):
        """Deleting a file that does not exist must not raise."""
        db_store.delete_file("does_not_exist")  # Should not raise

    def test_delete_one_file_leaves_others(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "a.pdf", "mime_type": "application/pdf", "path": "/a.pdf"},
        )
        db_store.upsert_file(
            "f2",
            {"name": "b.pdf", "mime_type": "application/pdf", "path": "/b.pdf"},
        )
        db_store.delete_file("f1")
        assert db_store.get_file("f1") is None
        assert db_store.get_file("f2") is not None


# ---------------------------------------------------------------------------
# get_files_for_embedding
# ---------------------------------------------------------------------------

class TestGetFilesForEmbedding:
    def test_file_with_summary_and_default_pending_status_is_returned(self, db_store):
        """Files with a summary and no explicit embedding status should be queued."""
        db_store.upsert_file(
            "f1",
            {
                "name": "doc.pdf",
                "mime_type": "application/pdf",
                "path": "/doc.pdf",
                "summary": "This is a document summary.",
            },
        )
        files = db_store.get_files_for_embedding()
        assert any(f.file_id == "f1" for f in files)

    def test_file_without_summary_is_excluded(self, db_store):
        """Files without a summary are not ready for embedding."""
        db_store.upsert_file(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        files = db_store.get_files_for_embedding()
        assert not any(f.file_id == "f1" for f in files)

    def test_folder_is_excluded_from_embedding(self, db_store):
        """Folders are never embedded."""
        db_store.upsert_file(
            "folder1",
            {
                "name": "MyFolder",
                "mime_type": "application/vnd.google-apps.folder",
                "path": "/MyFolder/",
                "summary": "Some folder summary",
            },
        )
        files = db_store.get_files_for_embedding()
        assert not any(f.file_id == "folder1" for f in files)

    def test_completed_embedding_excluded_by_default(self, db_store):
        """Already-embedded files are not re-queued unless force_all=True."""
        db_store.upsert_file(
            "f1",
            {
                "name": "doc.pdf",
                "mime_type": "application/pdf",
                "path": "/doc.pdf",
                "summary": "A summary.",
            },
        )
        db_store.update_embedding_status("f1", embedding_status="completed")
        files = db_store.get_files_for_embedding()
        assert not any(f.file_id == "f1" for f in files)

    def test_failed_embedding_excluded_by_default(self, db_store):
        """Failed embeddings are not retried unless retry_failed=True."""
        db_store.upsert_file(
            "f1",
            {
                "name": "doc.pdf",
                "mime_type": "application/pdf",
                "path": "/doc.pdf",
                "summary": "A summary.",
            },
        )
        db_store.update_embedding_status("f1", embedding_status="failed")
        files = db_store.get_files_for_embedding()
        assert not any(f.file_id == "f1" for f in files)

    def test_failed_embedding_included_when_retry_failed(self, db_store):
        """retry_failed=True should include failed files."""
        db_store.upsert_file(
            "f1",
            {
                "name": "doc.pdf",
                "mime_type": "application/pdf",
                "path": "/doc.pdf",
                "summary": "A summary.",
            },
        )
        db_store.update_embedding_status("f1", embedding_status="failed")
        files = db_store.get_files_for_embedding(retry_failed=True)
        assert any(f.file_id == "f1" for f in files)

    def test_empty_store_returns_empty_list(self, db_store):
        files = db_store.get_files_for_embedding()
        assert files == []


# ---------------------------------------------------------------------------
# upsert_file_with_permissions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# update_processing_status
# ---------------------------------------------------------------------------

class TestUpdateProcessingStatus:
    def test_creates_status_for_new_file(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        db_store.update_processing_status("f1", extraction_status="completed")
        # Verify via get_files_for_summarization (completed extraction required)
        db_store.update_processing_status("f1", summary_status="pending")
        files = db_store.get_files_for_summarization()
        assert any(f.file_id == "f1" for f in files)

    def test_updates_extraction_status(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        db_store.update_processing_status("f1", extraction_status="failed", extraction_error="parse error")
        files = db_store.get_files_for_processing(retry_failed=True)
        assert any(f.file_id == "f1" for f in files)

    def test_stores_summary_on_file(self, db_store):
        db_store.upsert_file(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        db_store.update_processing_status("f1", summary="A great document summary.")
        result = db_store.get_file_with_permissions("f1")
        assert result["summary"] == "A great document summary."


# ---------------------------------------------------------------------------
# Sync state
# ---------------------------------------------------------------------------

class TestSyncState:
    def test_get_sync_state_returns_none_when_empty(self, db_store):
        assert db_store.get_sync_state() is None

    def test_update_and_get_sync_state(self, db_store):
        db_store.update_sync_state(change_token="token_abc")
        state = db_store.get_sync_state()
        assert state is not None
        assert state["change_token"] == "token_abc"

    def test_update_sync_state_is_idempotent(self, db_store):
        db_store.update_sync_state(change_token="token1")
        db_store.update_sync_state(change_token="token2")
        state = db_store.get_sync_state()
        assert state["change_token"] == "token2"

    def test_clear_sync_state(self, db_store):
        db_store.update_sync_state(change_token="token_xyz")
        db_store.clear_sync_state()
        assert db_store.get_sync_state() is None

    def test_clear_sync_state_when_empty_is_noop(self, db_store):
        db_store.clear_sync_state()  # Should not raise


# ---------------------------------------------------------------------------
# Retry queue
# ---------------------------------------------------------------------------

class TestRetryQueue:
    def test_add_and_get_retry_queue(self, db_store):
        db_store.add_to_retry_queue(
            "f1",
            operation="add",
            error_message="Network error",
            file_data={"name": "doc.pdf"},
        )
        queue = db_store.get_retry_queue()
        assert len(queue) == 1
        assert queue[0]["file_id"] == "f1"
        assert queue[0]["file_data"]["name"] == "doc.pdf"

    def test_retry_count_increments_on_re_add(self, db_store):
        db_store.add_to_retry_queue("f1", "add", "error 1")
        db_store.add_to_retry_queue("f1", "add", "error 2")
        queue = db_store.get_retry_queue()
        assert queue[0]["retry_count"] == 1

    def test_remove_from_retry_queue(self, db_store):
        db_store.add_to_retry_queue("f1", "add", "error")
        db_store.remove_from_retry_queue("f1")
        assert db_store.get_retry_queue() == []

    def test_files_over_max_retries_excluded(self, db_store):
        db_store.add_to_retry_queue("f1", "add", "error")
        # Increment retry count beyond the default max (5)
        for _ in range(6):
            db_store.add_to_retry_queue("f1", "add", "error")
        queue = db_store.get_retry_queue(max_retries=5)
        assert not any(e["file_id"] == "f1" for e in queue)

    def test_remove_nonexistent_is_noop(self, db_store):
        db_store.remove_from_retry_queue("does_not_exist")  # Should not raise


# ---------------------------------------------------------------------------
# list_files and count_files
# ---------------------------------------------------------------------------

class TestListFiles:
    def test_list_files_returns_files(self, db_store):
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "a.pdf", "mime_type": "application/pdf", "path": "/docs/a.pdf"},
            [],
        )
        results = db_store.list_files()
        assert len(results) == 1
        assert results[0]["file_id"] == "f1"

    def test_list_files_excludes_folders(self, db_store):
        db_store.upsert_file_with_permissions(
            "folder1",
            {"name": "Docs", "mime_type": "application/vnd.google-apps.folder", "path": "/Docs/"},
            [],
        )
        results = db_store.list_files()
        assert all(r["file_id"] != "folder1" for r in results)

    def test_list_files_folder_filter(self, db_store):
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "a.pdf", "mime_type": "application/pdf", "path": "/Finance/a.pdf"},
            [],
        )
        db_store.upsert_file_with_permissions(
            "f2",
            {"name": "b.pdf", "mime_type": "application/pdf", "path": "/Engineering/b.pdf"},
            [],
        )
        results = db_store.list_files(folder="/Finance")
        assert len(results) == 1
        assert results[0]["file_id"] == "f1"

    def test_count_files_empty(self, db_store):
        assert db_store.count_files() == 0

    def test_count_files_matches_list(self, db_store):
        for i in range(3):
            db_store.upsert_file_with_permissions(
                f"f{i}",
                {"name": f"doc{i}.pdf", "mime_type": "application/pdf", "path": f"/doc{i}.pdf"},
                [],
            )
        assert db_store.count_files() == 3


class TestUpsertFileWithPermissions:
    def test_permissions_are_stored(self, db_store):
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
            [{"id": "perm1", "type": "user", "role": "reader", "emailAddress": "alice@test.com"}],
        )
        result = db_store.get_file_with_permissions("f1")
        assert result is not None
        assert len(result["permissions"]) == 1
        assert result["permissions"][0]["type"] == "user"
        assert result["permissions"][0]["email_address"] == "alice@test.com"

    def test_permissions_replaced_on_re_upsert(self, db_store):
        """Subsequent upsert must replace old permissions entirely."""
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
            [{"id": "perm1", "type": "anyone", "role": "reader"}],
        )
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
            [{"id": "perm2", "type": "user", "role": "writer", "emailAddress": "bob@test.com"}],
        )
        result = db_store.get_file_with_permissions("f1")
        assert len(result["permissions"]) == 1
        assert result["permissions"][0]["type"] == "user"

    def test_empty_permissions_list_is_valid(self, db_store):
        """Files may have no permissions (e.g., private files)."""
        db_store.upsert_file_with_permissions(
            "f1",
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
            [],
        )
        result = db_store.get_file_with_permissions("f1")
        assert result is not None
        assert result["permissions"] == []

    def test_get_file_with_permissions_returns_none_for_missing(self, db_store):
        assert db_store.get_file_with_permissions("does_not_exist") is None


# ---------------------------------------------------------------------------
# update_extracted_text (M1.3)
# ---------------------------------------------------------------------------

class TestUpdateExtractedText:
    def _seed_file(self, db_store, file_id: str = "f1") -> None:
        db_store.upsert_file(
            file_id,
            {"name": "doc.pdf", "mime_type": "application/pdf", "path": "/doc.pdf"},
        )
        db_store.update_processing_status(file_id, extraction_status="completed")

    def test_stores_extracted_text_on_processing_status(self, db_store):
        self._seed_file(db_store)
        db_store.update_extracted_text("f1", "Hello world content")
        from sqlalchemy.orm import Session
        from gsift.storage.models import ProcessingStatus
        with Session(db_store.engine) as session:
            status = session.get(ProcessingStatus, "f1")
            assert status.extracted_text == "Hello world content"
            assert status.extracted_at is not None

    def test_creates_processing_status_if_missing(self, db_store):
        """update_extracted_text must work even when ProcessingStatus row doesn't exist yet."""
        db_store.upsert_file(
            "f2",
            {"name": "new.pdf", "mime_type": "application/pdf", "path": "/new.pdf"},
        )
        db_store.update_extracted_text("f2", "some text")
        from sqlalchemy.orm import Session
        from gsift.storage.models import ProcessingStatus
        with Session(db_store.engine) as session:
            status = session.get(ProcessingStatus, "f2")
            assert status is not None
            assert status.extracted_text == "some text"

    def test_update_is_idempotent_second_call_overwrites(self, db_store):
        self._seed_file(db_store)
        db_store.update_extracted_text("f1", "first version")
        db_store.update_extracted_text("f1", "second version")
        from sqlalchemy.orm import Session
        from gsift.storage.models import ProcessingStatus
        with Session(db_store.engine) as session:
            status = session.get(ProcessingStatus, "f1")
            assert status.extracted_text == "second version"


# ---------------------------------------------------------------------------
# _migrate idempotency (M1.3)
# ---------------------------------------------------------------------------

class TestMigrateIdempotency:
    def test_initialize_twice_does_not_raise(self, db_store):
        """Calling initialize() again on an existing DB must not raise."""
        db_store.initialize()  # second call — migration re-runs idempotently
