"""Tests for /admin/* endpoints in the gsift FastAPI server.

All admin endpoints require Authorization: Bearer <admin_api_key>.
Uses FastAPI TestClient with the real SQLiteMetadataStore but mocked
Searcher/ChromaDB so tests don't require a model download.
"""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from gsift.core.config import GsiftConfig, ProfileConfig, ServerConfig
from gsift.storage.metadata import SQLiteMetadataStore


ADMIN_KEY = "test-admin-secret"
SEARCH_KEY = "test-search-key"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path: Path) -> SQLiteMetadataStore:
    """Isolated SQLiteMetadataStore with a few seeded files."""
    db_path = tmp_path / "metadata.db"
    s = SQLiteMetadataStore(db_path)
    s.initialize()
    return s


def _seed_file(store: SQLiteMetadataStore, file_id: str, name: str, path: str = "/") -> None:
    """Insert a minimal file record."""
    store.upsert_file(file_id, {
        "name": name,
        "mime_type": "application/pdf",
        "path": path,
        "parent_id": None,
        "drive_id": None,
        "size_bytes": 1024,
        "created_time": datetime(2026, 1, 1),
        "modified_time": datetime(2026, 1, 1),
        "md5_checksum": "abc123",
        "web_view_link": None,
        "indexed_at": datetime(2026, 1, 1),
        "source": "drive",
    })
    store.update_processing_status(file_id, extraction_status="pending")


@pytest.fixture
def admin_client(tmp_path: Path, store: SQLiteMetadataStore, monkeypatch):
    """TestClient with admin_api_key and mocked heavy dependencies."""
    mock_config = GsiftConfig(profiles={
        "default": ProfileConfig(
            server=ServerConfig(
                api_key=SEARCH_KEY,
                admin_api_key=ADMIN_KEY,
            )
        )
    })

    # Patch config and data-dir resolution *before* create_app runs so the
    # closures inside the route handlers capture the patched versions.
    monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

    from gsift.server.app import create_app
    app = create_app(profile_name="default")

    # Skip the real startup (needs ChromaDB + sentence-transformers model).
    app.router.on_startup.clear()

    # Inject state directly.
    app.state.metadata_store = store
    app.state._started_at = datetime(2026, 4, 13, 0, 0, 0)

    mock_searcher = MagicMock()
    mock_searcher.vector_store.collection.count.return_value = 42
    app.state.searcher = mock_searcher

    return TestClient(app, raise_server_exceptions=True)


@pytest.fixture
def no_auth_config_client(tmp_path: Path, store: SQLiteMetadataStore, monkeypatch):
    """TestClient where admin_api_key is not configured (open access)."""
    mock_config = GsiftConfig(profiles={
        "default": ProfileConfig(server=ServerConfig())
    })

    monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

    from gsift.server.app import create_app
    app = create_app(profile_name="default")
    app.router.on_startup.clear()

    app.state.metadata_store = store
    app.state._started_at = datetime(2026, 4, 13, 0, 0, 0)
    mock_searcher = MagicMock()
    mock_searcher.vector_store.collection.count.return_value = 0
    app.state.searcher = mock_searcher

    return TestClient(app, raise_server_exceptions=True)


def auth(key: str = ADMIN_KEY) -> dict:
    return {"Authorization": f"Bearer {key}"}


# ---------------------------------------------------------------------------
# Auth header tests (shared across every protected endpoint)
# ---------------------------------------------------------------------------

class TestAdminAuth:
    def test_missing_key_returns_401(self, admin_client):
        resp = admin_client.get("/admin/status")
        assert resp.status_code == 401
        assert "WWW-Authenticate" in resp.headers
        assert resp.headers["WWW-Authenticate"] == "Bearer"

    def test_wrong_key_returns_401(self, admin_client):
        resp = admin_client.get("/admin/status", headers=auth("wrong-key"))
        assert resp.status_code == 401

    def test_valid_key_passes(self, admin_client):
        resp = admin_client.get("/admin/status", headers=auth())
        assert resp.status_code == 200

    def test_no_auth_configured_blocks_admin(self, no_auth_config_client):
        """admin_api_key not configured → admin endpoints return 503."""
        resp = no_auth_config_client.get("/admin/status")
        assert resp.status_code == 503

    def test_admin_key_rejected_on_search_endpoint(self, admin_client):
        """Admin key must not grant access to /search (different key space)."""
        resp = admin_client.get("/search?q=hello", headers=auth())
        # The search key is SEARCH_KEY; admin key is different → 401
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# GET /admin/status
# ---------------------------------------------------------------------------

class TestAdminStatus:
    def test_response_shape(self, admin_client):
        resp = admin_client.get("/admin/status", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert "version" in body
        assert "profile" in body
        assert "index" in body
        assert "pipeline" in body
        assert "storage" in body
        assert "uptime_seconds" in body

    def test_profile_name_matches(self, admin_client):
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert body["profile"] == "default"

    def test_index_block_has_required_keys(self, admin_client):
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert "total_files" in body["index"]
        assert "last_sync" in body["index"]
        assert "sync_mode" in body["index"]

    def test_pipeline_block_has_required_keys(self, admin_client):
        body = admin_client.get("/admin/status", headers=auth()).json()
        for key in ("extracted", "summarized", "embedded", "failed"):
            assert key in body["pipeline"], f"missing pipeline key: {key}"

    def test_storage_block_has_required_keys(self, admin_client, tmp_path):
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert "db_size_mb" in body["storage"]
        assert "vector_count" in body["storage"]
        assert "model" in body["storage"]

    def test_vector_count_from_searcher(self, admin_client):
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert body["storage"]["vector_count"] == 42

    def test_uptime_is_non_negative(self, admin_client):
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert body["uptime_seconds"] >= 0

    def test_counts_reflect_seeded_files(self, admin_client, store):
        _seed_file(store, "f001", "report.pdf", "/Finance")
        _seed_file(store, "f002", "invoice.pdf", "/Finance")
        body = admin_client.get("/admin/status", headers=auth()).json()
        assert body["index"]["total_files"] == 2


# ---------------------------------------------------------------------------
# GET /admin/pipeline
# ---------------------------------------------------------------------------

class TestAdminPipeline:
    def test_response_has_three_stages(self, admin_client):
        resp = admin_client.get("/admin/pipeline", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert "extraction" in body
        assert "summary" in body
        assert "embedding" in body

    def test_counts_reflect_db_state(self, admin_client, store):
        _seed_file(store, "p001", "a.pdf")
        _seed_file(store, "p002", "b.pdf")
        store.update_processing_status("p001", extraction_status="completed")
        store.update_processing_status("p002", extraction_status="failed", extraction_error="boom")

        body = admin_client.get("/admin/pipeline", headers=auth()).json()
        assert body["extraction"].get("completed", 0) == 1
        assert body["extraction"].get("failed", 0) == 1


# ---------------------------------------------------------------------------
# GET /admin/errors
# ---------------------------------------------------------------------------

class TestAdminErrors:
    def test_empty_when_no_failures(self, admin_client):
        resp = admin_client.get("/admin/errors", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 0
        assert body["errors"] == []

    def test_returns_failed_file(self, admin_client, store):
        _seed_file(store, "e001", "broken.pdf")
        store.update_processing_status("e001", extraction_status="failed", extraction_error="parse error")

        body = admin_client.get("/admin/errors", headers=auth()).json()
        assert body["count"] == 1
        entry = body["errors"][0]
        assert entry["file_id"] == "e001"
        assert entry["name"] == "broken.pdf"
        assert any(e["stage"] == "extraction" for e in entry["errors"])

    def test_max_50_results(self, admin_client, store):
        for i in range(60):
            fid = f"err{i:04d}"
            _seed_file(store, fid, f"file{i}.pdf")
            store.update_processing_status(fid, extraction_status="failed", extraction_error="x")

        body = admin_client.get("/admin/errors", headers=auth()).json()
        # The endpoint returns at most 50
        assert body["count"] <= 50

    def test_multiple_stages_per_file(self, admin_client, store):
        _seed_file(store, "m001", "multi.pdf")
        store.update_processing_status(
            "m001",
            extraction_status="failed",
            extraction_error="extract err",
            summary_status="failed",
            summary_error="summary err",
        )

        body = admin_client.get("/admin/errors", headers=auth()).json()
        entry = next(e for e in body["errors"] if e["file_id"] == "m001")
        stages = [e["stage"] for e in entry["errors"]]
        assert "extraction" in stages
        assert "summary" in stages


# ---------------------------------------------------------------------------
# POST /admin/reindex
# ---------------------------------------------------------------------------

class TestAdminReindex:
    def test_returns_job_id(self, admin_client):
        resp = admin_client.post("/admin/reindex", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert "job_id" in body
        assert body["status"] == "running"

    def test_job_id_is_unique_per_request(self, admin_client):
        r1 = admin_client.post("/admin/reindex", headers=auth()).json()
        r2 = admin_client.post("/admin/reindex", headers=auth()).json()
        assert r1["job_id"] != r2["job_id"]

    def test_missing_auth_rejected(self, admin_client):
        resp = admin_client.post("/admin/reindex")
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# GET /admin/jobs/{job_id}
# ---------------------------------------------------------------------------

class TestAdminJobStatus:
    def test_can_poll_submitted_job(self, admin_client):
        job_id = admin_client.post("/admin/reindex", headers=auth()).json()["job_id"]
        resp = admin_client.get(f"/admin/jobs/{job_id}", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"] == job_id
        assert body["status"] in ("running", "done", "error")

    def test_unknown_job_returns_404(self, admin_client):
        resp = admin_client.get("/admin/jobs/does-not-exist", headers=auth())
        assert resp.status_code == 404

    def test_job_has_timestamps(self, admin_client):
        job_id = admin_client.post("/admin/reindex", headers=auth()).json()["job_id"]
        body = admin_client.get(f"/admin/jobs/{job_id}", headers=auth()).json()
        assert "started_at" in body


# ---------------------------------------------------------------------------
# DELETE /admin/errors/{file_id}
# ---------------------------------------------------------------------------

class TestAdminClearError:
    def test_clears_failed_file(self, admin_client, store):
        _seed_file(store, "clr001", "bad.pdf")
        store.update_processing_status("clr001", extraction_status="failed", extraction_error="timeout")

        resp = admin_client.delete("/admin/errors/clr001", headers=auth())
        assert resp.status_code == 200
        body = resp.json()
        assert body["file_id"] == "clr001"
        assert body["status"] == "re-queued"

    def test_cleared_file_no_longer_in_errors(self, admin_client, store):
        _seed_file(store, "clr002", "retry.pdf")
        store.update_processing_status("clr002", extraction_status="failed", extraction_error="net error")

        admin_client.delete("/admin/errors/clr002", headers=auth())

        errors_body = admin_client.get("/admin/errors", headers=auth()).json()
        assert not any(e["file_id"] == "clr002" for e in errors_body["errors"])

    def test_nonexistent_file_returns_404(self, admin_client):
        resp = admin_client.delete("/admin/errors/no-such-id", headers=auth())
        assert resp.status_code == 404

    def test_missing_auth_rejected(self, admin_client):
        resp = admin_client.delete("/admin/errors/some-id")
        assert resp.status_code == 401

    def test_only_failed_stages_reset(self, admin_client, store):
        """A completed extraction must NOT be rolled back to pending."""
        _seed_file(store, "clr003", "partial.pdf")
        store.update_processing_status("clr003", extraction_status="completed")
        store.update_embedding_status("clr003", embedding_status="failed", embedding_error="oom")

        admin_client.delete("/admin/errors/clr003", headers=auth())

        # Extraction was completed — must stay completed.
        from gsift.storage.models import ProcessingStatus
        from sqlalchemy.orm import Session
        with Session(store.engine) as sess:
            ps = sess.get(ProcessingStatus, "clr003")
        assert ps.extraction_status == "completed"
        assert ps.embedding_status == "pending"
        assert ps.embedding_error is None


# ---------------------------------------------------------------------------
# GET /documents/{file_id}/status
# ---------------------------------------------------------------------------

class TestUploadStatus:
    """Tests for the upload status polling endpoint."""

    def test_not_extractable_returns_done(self, admin_client, store):
        """Image/video uploads with extraction_status='not_extractable' must
        report overall status='done' — not 'processing' — so clients don't poll forever."""
        _seed_file(store, "img001", "photo.png")
        store.update_processing_status("img001", extraction_status="not_extractable")

        resp = admin_client.get("/documents/img001/status",
                                headers={"Authorization": f"Bearer {SEARCH_KEY}"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "done"
        assert body["stages"]["extraction"] == "not_extractable"

    def test_all_completed_returns_done(self, admin_client, store):
        """When all stages are completed the overall status is 'done'."""
        _seed_file(store, "pdf001", "doc.pdf")
        store.update_processing_status("pdf001", extraction_status="completed")
        store.update_processing_status("pdf001", summary_status="completed")
        store.update_embedding_status("pdf001", embedding_status="completed")

        resp = admin_client.get("/documents/pdf001/status",
                                headers={"Authorization": f"Bearer {SEARCH_KEY}"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "done"

    def test_failed_stage_returns_failed(self, admin_client, store):
        """Any failed stage makes the overall status 'failed'."""
        _seed_file(store, "pdf002", "broken.pdf")
        store.update_processing_status("pdf002", extraction_status="failed",
                                       extraction_error="corrupt file")

        resp = admin_client.get("/documents/pdf002/status",
                                headers={"Authorization": f"Bearer {SEARCH_KEY}"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "failed"

    def test_pending_returns_processing(self, admin_client, store):
        """A freshly seeded file with no stage progress returns 'processing'."""
        _seed_file(store, "pdf003", "new.pdf")

        resp = admin_client.get("/documents/pdf003/status",
                                headers={"Authorization": f"Bearer {SEARCH_KEY}"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "processing"

    def test_unknown_file_returns_404(self, admin_client):
        """A file_id with no processing record returns 404."""
        resp = admin_client.get("/documents/no-such-file/status",
                                headers={"Authorization": f"Bearer {SEARCH_KEY}"})
        assert resp.status_code == 404
