"""Tests for M4.1 — Drive shortcut (application/vnd.google-apps.shortcut) resolution.

Covers:
- Unit: shortcut MIME triggers resolution, not a skip or direct index
- Unit: folder shortcut enqueues target folder into BFS queue
- Unit: cycle guard prevents resolving the same target twice
- Unit: missing / malformed shortcutDetails does not crash
- Integration: shortcut-resolved file is persisted in the metadata store
- Integration: shortcut pointing to already-indexed file is deduplicated
  (upsert is idempotent — target is not indexed twice)
"""

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from gsift.crawler.checkpoint import CheckpointStore
from gsift.crawler.indexer import (
    FOLDER_MIME_TYPE,
    SHORTCUT_MIME_TYPE,
    CrawlStats,
    DriveIndexer,
    FolderTask,
)
from gsift.storage.metadata import SQLiteMetadataStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SHORTCUT_MIME = SHORTCUT_MIME_TYPE
FOLDER_MIME = FOLDER_MIME_TYPE


def _make_shortcut(
    shortcut_id: str,
    name: str,
    target_id: str,
    target_mime: str,
    parent_id: str = "parent_folder",
) -> dict:
    """Build a minimal Drive API shortcut file dict."""
    return {
        "id": shortcut_id,
        "name": name,
        "mimeType": SHORTCUT_MIME,
        "parents": [parent_id],
        "shortcutDetails": {
            "targetId": target_id,
            "targetMimeType": target_mime,
        },
    }


def _make_file(
    file_id: str,
    name: str,
    mime: str = "application/pdf",
    size: str = "1024",
    parent_id: str = "parent_folder",
) -> dict:
    """Build a minimal Drive API file dict."""
    item = {
        "id": file_id,
        "name": name,
        "mimeType": mime,
        "parents": [parent_id],
    }
    if size:
        item["size"] = size
    return item


def _make_indexer(
    tmp_path: Path,
    drive: MagicMock,
    metadata_store=None,
    on_file=None,
) -> DriveIndexer:
    """Build a DriveIndexer with a real CheckpointStore backed by tmp_path."""
    checkpoint = CheckpointStore(tmp_path / "checkpoint.db")
    return DriveIndexer(
        drive_service=drive,
        checkpoint_store=checkpoint,
        metadata_store=metadata_store,
        on_file=on_file,
    )


def _stub_drive_list(drive: MagicMock, files: list[dict]) -> None:
    """Make drive.service.files().list().execute() return the given files."""
    drive.service.files.return_value.list.return_value.execute.return_value = {
        "files": files
    }


def _stub_drive_get(drive: MagicMock, file_dict: dict) -> None:
    """Make drive.service.files().get().execute() return the given file dict."""
    drive.service.files.return_value.get.return_value.execute.return_value = file_dict


# ---------------------------------------------------------------------------
# Unit: shortcut MIME triggers resolution
# ---------------------------------------------------------------------------

class TestShortcutMimeTriggersResolution:
    def test_shortcut_file_is_not_indexed_directly(self, tmp_path):
        """The shortcut itself must not be persisted in the metadata store."""
        drive = MagicMock()
        meta = MagicMock()

        target = _make_file("target_id_001", "report.pdf")
        shortcut = _make_shortcut("sc_id_001", "report_link", "target_id_001", "application/pdf")

        _stub_drive_list(drive, [shortcut])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder", "My Drive")])

        # The shortcut's own ID must never be passed to upsert_file_with_permissions
        for upsert_call in meta.upsert_file_with_permissions.call_args_list:
            assert upsert_call.kwargs["file_id"] != "sc_id_001", (
                "Shortcut itself should not be indexed"
            )

    def test_shortcut_triggers_fetch_of_target_metadata(self, tmp_path):
        """Resolving a file shortcut must call files().get() for the target."""
        drive = MagicMock()
        target = _make_file("target_id_002", "notes.pdf")
        shortcut = _make_shortcut("sc_id_002", "notes_link", "target_id_002", "application/pdf")

        _stub_drive_list(drive, [shortcut])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive)
        indexer.crawl([("root_folder", "My Drive")])

        drive.service.files.return_value.get.assert_called_once()
        get_kwargs = drive.service.files.return_value.get.call_args.kwargs
        assert get_kwargs["fileId"] == "target_id_002"

    def test_shortcut_target_is_indexed_in_metadata_store(self, tmp_path):
        """The target file must be persisted via upsert_file_with_permissions."""
        drive = MagicMock()
        meta = MagicMock()

        target = _make_file("target_id_003", "contract.pdf")
        shortcut = _make_shortcut("sc_id_003", "contract_link", "target_id_003", "application/pdf")

        _stub_drive_list(drive, [shortcut])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder", "My Drive")])

        # crawl() also upserts the root folder itself, so filter for our target
        target_calls = [
            c for c in meta.upsert_file_with_permissions.call_args_list
            if c.kwargs["file_id"] == "target_id_003"
        ]
        assert len(target_calls) == 1, "Target file not found in upsert calls"
        assert target_calls[0].kwargs["metadata"]["name"] == "contract.pdf"

    def test_on_file_callback_invoked_for_target(self, tmp_path):
        """on_file callback must fire for the shortcut target, not the shortcut."""
        drive = MagicMock()
        seen_ids = []

        target = _make_file("target_id_004", "slide.pdf")
        shortcut = _make_shortcut("sc_id_004", "slide_link", "target_id_004", "application/pdf")

        _stub_drive_list(drive, [shortcut])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, on_file=lambda f: seen_ids.append(f["id"]))
        indexer.crawl([("root_folder", "My Drive")])

        assert "target_id_004" in seen_ids
        assert "sc_id_004" not in seen_ids


# ---------------------------------------------------------------------------
# Unit: folder shortcut enqueues target into BFS queue
# ---------------------------------------------------------------------------

class TestFolderShortcutEnqueuesBFS:
    def test_folder_shortcut_enqueues_target_folder(self, tmp_path):
        """A shortcut to a folder must cause the target to be crawled as a folder."""
        drive = MagicMock()
        seen_folders = []

        # The root list returns a single folder shortcut.
        folder_shortcut = _make_shortcut(
            "sc_folder_001", "Archive Link", "target_folder_001", FOLDER_MIME
        )

        # First call: root folder → shortcut
        # Second call: target folder → empty (leaf)
        drive.service.files.return_value.list.return_value.execute.side_effect = [
            {"files": [folder_shortcut]},
            {"files": []},
        ]

        def _on_file(f):
            if f["mimeType"] == FOLDER_MIME:
                seen_folders.append(f["id"])

        indexer = _make_indexer(tmp_path, drive, on_file=_on_file)
        indexer.crawl([("root_folder", "My Drive")])

        # files().list() should have been called twice: once for root, once for target folder
        assert drive.service.files.return_value.list.call_count == 2

    def test_folder_shortcut_path_uses_shortcut_name(self, tmp_path):
        """Path segment for a folder shortcut should use the shortcut's display name."""
        drive = MagicMock()
        folder_paths: list[str] = []

        folder_shortcut = _make_shortcut(
            "sc_folder_002", "Shared Docs", "target_folder_002", FOLDER_MIME
        )

        drive.service.files.return_value.list.return_value.execute.side_effect = [
            {"files": [folder_shortcut]},
            {"files": []},
        ]

        indexer = _make_indexer(tmp_path, drive, on_file=None)

        # Patch checkpoint.add_folder to capture the path used for the target folder
        original_add = indexer.checkpoint.add_folder
        captured_paths: list[str] = []

        def _capture_add(folder_id, path, depth):
            captured_paths.append((folder_id, path))
            return original_add(folder_id, path, depth)

        indexer.checkpoint.add_folder = _capture_add
        indexer.crawl([("root_folder", "My Drive")])

        # The target folder should have a path that includes "Shared Docs"
        target_entries = [(fid, p) for fid, p in captured_paths if fid == "target_folder_002"]
        assert target_entries, "Target folder was not added to checkpoint"
        assert "Shared Docs" in target_entries[0][1]


# ---------------------------------------------------------------------------
# Unit: cycle guard
# ---------------------------------------------------------------------------

class TestCycleGuard:
    def test_two_shortcuts_to_same_target_only_fetched_once(self, tmp_path):
        """If two shortcuts point to the same file, the target is only fetched once."""
        drive = MagicMock()
        meta = MagicMock()

        target = _make_file("target_id_dup", "shared.pdf")
        sc1 = _make_shortcut("sc_a", "link_a", "target_id_dup", "application/pdf")
        sc2 = _make_shortcut("sc_b", "link_b", "target_id_dup", "application/pdf")

        _stub_drive_list(drive, [sc1, sc2])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder", "My Drive")])

        # files().get() should only have been called once for the duplicate target
        assert drive.service.files.return_value.get.call_count == 1
        # Target upsert only once (root folder upsert doesn't count)
        target_upserts = [
            c for c in meta.upsert_file_with_permissions.call_args_list
            if c.kwargs["file_id"] == "target_id_dup"
        ]
        assert len(target_upserts) == 1

    def test_visited_targets_reset_between_crawls(self, tmp_path):
        """_visited_shortcut_targets must be cleared on each call to crawl()."""
        drive = MagicMock()
        meta = MagicMock()

        target = _make_file("target_id_reset", "doc.pdf")
        sc = _make_shortcut("sc_reset", "doc_link", "target_id_reset", "application/pdf")

        # Both crawl calls return the same shortcut
        drive.service.files.return_value.list.return_value.execute.return_value = {
            "files": [sc]
        }
        drive.service.files.return_value.get.return_value.execute.return_value = target

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder_a", "My Drive")])
        indexer.crawl([("root_folder_b", "My Drive")])

        # Each crawl should have independently resolved the shortcut
        assert drive.service.files.return_value.get.call_count == 2

    def test_shortcut_with_no_shortcut_details_is_skipped_gracefully(self, tmp_path):
        """A shortcut missing shortcutDetails must not crash the crawl."""
        drive = MagicMock()
        meta = MagicMock()

        broken_shortcut = {
            "id": "sc_broken",
            "name": "broken_link",
            "mimeType": SHORTCUT_MIME,
            "parents": ["root_folder"],
            # shortcutDetails intentionally absent
        }

        _stub_drive_list(drive, [broken_shortcut])

        indexer = _make_indexer(tmp_path, drive, meta)
        stats = indexer.crawl([("root_folder", "My Drive")])

        # Crawl completed without exception; no file (non-root) was indexed
        assert isinstance(stats, CrawlStats)
        # Only the root folder upsert should have happened — not any file
        non_root_calls = [
            c for c in meta.upsert_file_with_permissions.call_args_list
            if c.kwargs["file_id"] != "root_folder"
        ]
        assert non_root_calls == []

    def test_shortcut_with_missing_target_id_is_skipped(self, tmp_path):
        """A shortcut with shortcutDetails but no targetId must not crash."""
        drive = MagicMock()
        meta = MagicMock()

        bad_shortcut = {
            "id": "sc_no_target",
            "name": "bad_link",
            "mimeType": SHORTCUT_MIME,
            "parents": ["root_folder"],
            "shortcutDetails": {"targetMimeType": "application/pdf"},  # no targetId
        }

        _stub_drive_list(drive, [bad_shortcut])

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder", "My Drive")])

        drive.service.files.return_value.get.assert_not_called()
        # Only the root folder upsert should have happened — no file was indexed
        non_root_calls = [
            c for c in meta.upsert_file_with_permissions.call_args_list
            if c.kwargs["file_id"] != "root_folder"
        ]
        assert non_root_calls == []

    def test_failed_target_fetch_does_not_abort_crawl(self, tmp_path):
        """If fetching a shortcut target raises, the crawl continues."""
        drive = MagicMock()
        meta = MagicMock()

        good_file = _make_file("good_file_id", "ok.pdf")
        sc_bad = _make_shortcut("sc_fail", "fail_link", "target_fail_id", "application/pdf")

        # Root: one failing shortcut + one regular file
        drive.service.files.return_value.list.return_value.execute.return_value = {
            "files": [sc_bad, good_file]
        }
        # get() raises for the shortcut target
        drive.service.files.return_value.get.return_value.execute.side_effect = Exception(
            "404 not found"
        )

        indexer = _make_indexer(tmp_path, drive, meta)
        stats = indexer.crawl([("root_folder", "My Drive")])

        # The good regular file must still be indexed
        indexed_ids = [
            c.kwargs["file_id"]
            for c in meta.upsert_file_with_permissions.call_args_list
        ]
        assert "good_file_id" in indexed_ids


# ---------------------------------------------------------------------------
# Integration: shortcut file persisted in SQLite metadata store
# ---------------------------------------------------------------------------

class TestShortcutIntegration:
    def test_shortcut_target_appears_in_metadata_store(self, tmp_path):
        """Full integration: shortcut target should be findable in the real SQLite store."""
        drive = MagicMock()
        meta_store = SQLiteMetadataStore(tmp_path / "meta.db")
        meta_store.initialize()

        target = _make_file(
            "target_int_001",
            "report.pdf",
            mime="application/pdf",
            size="2048",
        )
        shortcut = _make_shortcut(
            "sc_int_001", "report_shortcut", "target_int_001", "application/pdf"
        )

        _stub_drive_list(drive, [shortcut])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, meta_store)
        indexer.crawl([("root_folder", "My Drive")])

        # Target must be retrievable from the store
        stored = meta_store.get_file("target_int_001")
        assert stored is not None, "Target file not found in metadata store"
        assert stored["name"] == "report.pdf"
        assert stored["size_bytes"] == 2048

        meta_store.close()

    def test_shortcut_target_not_double_indexed(self, tmp_path):
        """Two shortcuts to the same file: the target's record is written only once."""
        drive = MagicMock()
        meta = MagicMock()

        target = _make_file("target_dedup", "shared.pdf")
        sc1 = _make_shortcut("sc_d1", "link_1", "target_dedup", "application/pdf")
        sc2 = _make_shortcut("sc_d2", "link_2", "target_dedup", "application/pdf")

        _stub_drive_list(drive, [sc1, sc2])
        _stub_drive_get(drive, target)

        indexer = _make_indexer(tmp_path, drive, meta)
        indexer.crawl([("root_folder", "My Drive")])

        upsert_calls = [
            c for c in meta.upsert_file_with_permissions.call_args_list
            if c.kwargs["file_id"] == "target_dedup"
        ]
        assert len(upsert_calls) == 1, (
            f"Target indexed {len(upsert_calls)} times, expected exactly 1"
        )
