"""Integration tests for migrate_collection (M2.4).

These tests use real ChromaDB collections (in temp dirs) but mock the
EmbeddingService so they run without loading any model weights.

Test scenario
-------------
1. Build a "before" corpus: ChromaDB collection tagged with model-A,
   containing embeddings for N fixture files.
2. Call migrate_collection(..., to_model_slug="model-B") with a mock
   embedder that returns deterministic fake embeddings.
3. Verify post-migration state:
   - Active collection is tagged with model-B.
   - All documents are present and queryable.
   - An archived collection exists and is tagged with model-A.
   - model-A store can no longer be opened without error via model-B config.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import Optional

import pytest

from gsift.storage.vectors import ChromaVectorStore, ModelMismatchError, migrate_collection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 16  # small dimension for speed


def make_embedding(seed: float = 0.1, dim: int = DIM) -> list[float]:
    return [seed] * dim


@dataclass
class FakeEmbeddingResult:
    file_id: str
    embedding: list[float]
    content_hash: str
    success: bool
    error: Optional[str] = None


@dataclass
class FakeFile:
    """Minimal stand-in for the file objects returned by metadata_store."""
    file_id: str
    name: str
    path: str
    summary: str
    processing_status: object = None


def make_mock_embedder(dim: int = DIM, fail_ids: set = None) -> MagicMock:
    """Return a mock EmbeddingService whose embed_one always succeeds."""
    fail_ids = fail_ids or set()
    embedder = MagicMock()

    def _embed_one(file_id, path, name, summary, existing_hash=None):
        if file_id in fail_ids:
            return FakeEmbeddingResult(
                file_id=file_id,
                embedding=[],
                content_hash="",
                success=False,
                error="mock failure",
            )
        return FakeEmbeddingResult(
            file_id=file_id,
            embedding=make_embedding(seed=hash(file_id) % 10 * 0.1, dim=dim),
            content_hash=f"hash-{file_id}",
            success=True,
        )

    embedder.embed_one.side_effect = _embed_one
    return embedder


def make_mock_metadata_store(files: list[FakeFile]) -> MagicMock:
    store = MagicMock()
    store.get_files_for_embedding.return_value = files
    return store


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FIXTURE_FILES = [
    FakeFile("file-1", "report.pdf", "/reports", "Annual revenue report 2024"),
    FakeFile("file-2", "spec.docx", "/docs", "Technical specification v3"),
    FakeFile("file-3", "notes.txt", "/notes", "Meeting notes from Q1 planning"),
]


@pytest.fixture
def populated_store(tmp_path: Path) -> tuple[Path, ChromaVectorStore]:
    """A ChromaDB collection tagged with 'model-A' containing FIXTURE_FILES."""
    data_dir = tmp_path / "gsift_data"
    store = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-A")
    store.initialize()
    for f in FIXTURE_FILES:
        store.add(f.file_id, make_embedding(0.1), {"name": f.name, "path": f.path})
    store.close()
    return data_dir, store


# ---------------------------------------------------------------------------
# Migration integration tests
# ---------------------------------------------------------------------------

class TestMigrateCollection:

    def test_migration_creates_active_collection_with_new_model(self, populated_store):
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert result["status"] == "success"
        assert result["to_model"] == "model-B"

        # Active collection must be tagged with model-B
        active = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-B")
        active.initialize()
        assert active.get_stored_model_slug() == "model-B"
        active.close()

    def test_migration_embeds_all_fixture_files(self, populated_store):
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert result["embedded"] == len(FIXTURE_FILES)
        assert result["failed"] == 0

    def test_migration_archives_old_collection(self, populated_store):
        """The old model-A collection must still exist as an archive."""
        import chromadb
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert "archived_collection" in result
        archived_name = result["archived_collection"]
        assert "archived" in archived_name

        # The archived collection must still exist in ChromaDB
        client = chromadb.PersistentClient(path=str(data_dir / "chroma"))
        archived_col = client.get_collection(archived_name)
        assert archived_col is not None
        # And it must still be tagged with the old model
        assert archived_col.metadata.get("embedding_model") == "model-A"

    def test_migrated_collection_is_queryable(self, populated_store):
        """After migration, vector search against the new collection must return results."""
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        active = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-B")
        active.initialize()
        results = active.query(make_embedding(0.1), n_results=3)
        assert len(results) == len(FIXTURE_FILES)
        active.close()

    def test_model_A_config_rejected_after_migration(self, populated_store):
        """After migrating to model-B, opening with model-A must raise ModelMismatchError."""
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        store = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-A")
        with pytest.raises(ModelMismatchError) as exc_info:
            store.initialize()

        assert exc_info.value.stored_model == "model-B"
        assert exc_info.value.configured_model == "model-A"

    def test_dry_run_makes_no_changes(self, populated_store):
        """--dry-run must return a preview dict and leave the collection untouched."""
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
            dry_run=True,
        )

        assert result["status"] == "dry_run"
        assert result["from_model"] == "model-A"
        assert result["to_model"] == "model-B"
        assert result["files_to_migrate"] == len(FIXTURE_FILES)

        # Collection must still be tagged with model-A
        store = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-A")
        store.initialize()
        assert store.get_stored_model_slug() == "model-A"
        store.close()

    def test_noop_when_already_on_target_model(self, populated_store):
        """Migrating to the same model that is already active must be a no-op."""
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-A",  # same as current
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert result["status"] == "noop"
        # Embedder must not have been called
        embedder.embed_one.assert_not_called()

    def test_partial_failure_reported_but_migration_completes(self, populated_store):
        """Files that fail to embed are counted; migration still completes."""
        data_dir, _ = populated_store
        fail_ids = {"file-2"}
        embedder = make_mock_embedder(fail_ids=fail_ids)
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert result["status"] == "success"
        assert result["failed"] == 1
        assert result["embedded"] == len(FIXTURE_FILES) - 1

    def test_progress_callback_invoked(self, populated_store):
        """progress_callback must be called once per successfully embedded file."""
        data_dir, _ = populated_store
        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        calls = []

        def cb(embedded, total):
            calls.append((embedded, total))

        migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
            progress_callback=cb,
        )

        assert len(calls) == len(FIXTURE_FILES)
        assert calls[-1][0] == len(FIXTURE_FILES)

    def test_interrupted_migration_recovery(self, tmp_path):
        """If active collection is absent but migration collection exists, auto-recover."""
        import chromadb
        data_dir = tmp_path / "gsift_data"
        chroma_path = data_dir / "chroma"
        chroma_path.mkdir(parents=True, exist_ok=True)

        # Simulate interrupted migration: only migration collection exists
        client = chromadb.PersistentClient(path=str(chroma_path))
        migration_col = client.create_collection(
            "gsift_documents_migration",
            metadata={"hnsw:space": "cosine", "embedding_model": "model-B"},
        )
        migration_col.upsert(
            ids=["file-1"],
            embeddings=[make_embedding()],
            metadatas=[{"name": "report.pdf"}],
        )

        embedder = make_mock_embedder()
        metadata_store = make_mock_metadata_store(FIXTURE_FILES)

        result = migrate_collection(
            data_dir=data_dir,
            to_model_slug="model-B",
            embedder=embedder,
            metadata_store=metadata_store,
        )

        assert result["status"] == "recovered"

        # Active collection must now be present
        active = ChromaVectorStore(data_dir, collection_name="gsift_documents", model_slug="model-B")
        active.initialize()
        assert active.get_stored_model_slug() == "model-B"
        active.close()
