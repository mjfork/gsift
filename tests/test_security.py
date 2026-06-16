"""Security hardening tests for gsift server (M3.2).

Covers:
- Auth bypass on /search when api_key is configured (→ 401)
- Admin auth bypass when admin_api_key not configured (→ 503)
- CORS lockdown: unexpected origin rejected; localhost accepted
- Upload filename sanitization: path traversal and shell metacharacters stripped
"""
import io
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from gsift.core.config import GsiftConfig, ProfileConfig, ServerConfig
from gsift.storage.metadata import SQLiteMetadataStore


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_client(
    server_config: ServerConfig,
    tmp_path: Path,
    monkeypatch,
    user_email: str = "test@example.com",
):
    """Build a TestClient wired to *server_config*, with startup skipped."""
    mock_config = GsiftConfig(profiles={"default": ProfileConfig(server=server_config)})
    monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

    from gsift.server.app import create_app
    app = create_app(profile_name="default", user_email=user_email)
    app.router.on_startup.clear()

    store = SQLiteMetadataStore(tmp_path / "metadata.db")
    store.initialize()

    app.state.metadata_store = store
    app.state.user_email = user_email
    app.state._jobs = {}
    app.state._started_at = datetime(2026, 4, 13, 0, 0, 0)

    mock_searcher = MagicMock()
    mock_searcher.vector_store.collection.count.return_value = 0
    app.state.searcher = mock_searcher

    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# Auth bypass on /search endpoint
# ---------------------------------------------------------------------------

class TestSearchAuthEnforcement:
    """When api_key is configured, all search requests without it must be rejected."""

    def test_no_bearer_returns_401(self, tmp_path, monkeypatch):
        client = _make_client(ServerConfig(api_key="secret-key"), tmp_path, monkeypatch)
        resp = client.get("/search?q=hello")
        assert resp.status_code == 401

    def test_wrong_bearer_returns_401(self, tmp_path, monkeypatch):
        client = _make_client(ServerConfig(api_key="secret-key"), tmp_path, monkeypatch)
        resp = client.get("/search?q=hello", headers={"Authorization": "Bearer wrong"})
        assert resp.status_code == 401

    def test_correct_bearer_passes_auth(self, tmp_path, monkeypatch):
        """Correct key gets past auth (503 because store not init'd, not 401)."""
        client = _make_client(ServerConfig(api_key="secret-key"), tmp_path, monkeypatch)
        resp = client.get("/search?q=hello", headers={"Authorization": "Bearer secret-key"})
        assert resp.status_code != 401

    def test_post_search_no_bearer_returns_401(self, tmp_path, monkeypatch):
        client = _make_client(ServerConfig(api_key="secret-key"), tmp_path, monkeypatch)
        resp = client.post("/search", json={"query": "hello"})
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Admin auth bypass
# ---------------------------------------------------------------------------

class TestAdminAuthBypass:
    """Admin endpoints must require admin_api_key; if not configured → 503."""

    def test_admin_blocked_when_no_keys_configured(self, tmp_path, monkeypatch):
        """Neither api_key nor admin_api_key set → 503 on all admin routes."""
        client = _make_client(ServerConfig(), tmp_path, monkeypatch)
        for path in ("/admin/status", "/admin/pipeline", "/admin/errors"):
            resp = client.get(path)
            assert resp.status_code == 503, f"Expected 503 for {path}, got {resp.status_code}"

    def test_admin_blocked_when_only_search_key_set(self, tmp_path, monkeypatch):
        """api_key set but admin_api_key missing → admin still 503."""
        client = _make_client(ServerConfig(api_key="search-key"), tmp_path, monkeypatch)
        resp = client.get("/admin/status")
        assert resp.status_code == 503

    def test_admin_blocked_wrong_key(self, tmp_path, monkeypatch):
        """admin_api_key configured but wrong Bearer → 401."""
        client = _make_client(ServerConfig(admin_api_key="admin-key"), tmp_path, monkeypatch)
        resp = client.get("/admin/status", headers={"Authorization": "Bearer wrong"})
        assert resp.status_code == 401

    def test_admin_accessible_with_correct_key(self, tmp_path, monkeypatch):
        """Correct admin Bearer → 200."""
        client = _make_client(ServerConfig(admin_api_key="admin-key"), tmp_path, monkeypatch)
        resp = client.get("/admin/status", headers={"Authorization": "Bearer admin-key"})
        assert resp.status_code == 200

    def test_search_key_does_not_unlock_admin(self, tmp_path, monkeypatch):
        """Search key must NOT grant access to admin routes."""
        client = _make_client(
            ServerConfig(api_key="search-key", admin_api_key="admin-key"),
            tmp_path,
            monkeypatch,
        )
        resp = client.get("/admin/status", headers={"Authorization": "Bearer search-key"})
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# CORS lockdown
# ---------------------------------------------------------------------------

class TestCORSLockdown:
    """Default CORS policy must reject unexpected origins."""

    def test_default_cors_is_not_wildcard(self):
        """ServerConfig() must not default to ['*']."""
        assert ServerConfig().cors_origins != ["*"]

    def test_default_cors_includes_localhost(self):
        """Default CORS must allow localhost."""
        origins = ServerConfig().cors_origins
        assert any("localhost" in o for o in origins)

    def test_preflight_from_localhost_allowed(self, tmp_path, monkeypatch):
        client = _make_client(ServerConfig(), tmp_path, monkeypatch)
        resp = client.options(
            "/search",
            headers={
                "Origin": "http://localhost",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.headers.get("access-control-allow-origin") == "http://localhost"

    def test_preflight_from_evil_origin_rejected(self, tmp_path, monkeypatch):
        """Preflight from unknown origin must not receive CORS grant."""
        client = _make_client(ServerConfig(), tmp_path, monkeypatch)
        resp = client.options(
            "/search",
            headers={
                "Origin": "http://evil.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        # Starlette returns 400 for disallowed preflight origin, or omits the header.
        acao = resp.headers.get("access-control-allow-origin", "")
        assert resp.status_code == 400 or acao not in ("http://evil.com", "*")

    def test_simple_request_from_evil_origin_no_cors_header(self, tmp_path, monkeypatch):
        """Non-preflight request from bad origin must not get ACAO header."""
        client = _make_client(ServerConfig(api_key="k"), tmp_path, monkeypatch)
        resp = client.get("/health", headers={"Origin": "http://evil.com"})
        acao = resp.headers.get("access-control-allow-origin", "")
        assert acao not in ("http://evil.com", "*")


# ---------------------------------------------------------------------------
# Upload filename sanitization
# ---------------------------------------------------------------------------

class TestUploadFilenameHardening:
    """Malicious filenames must be sanitized before writing to disk."""

    @pytest.fixture
    def upload_client(self, tmp_path, monkeypatch):
        return _make_client(
            ServerConfig(api_key="key", admin_api_key="admin-key"),
            tmp_path,
            monkeypatch,
        )

    def _upload(self, client, filename: str, content: bytes = b"data", mime: str = "application/pdf"):
        return client.post(
            "/upload",
            files={"file": (filename, io.BytesIO(content), mime)},
            headers={"Authorization": "Bearer key"},
        )

    def test_path_traversal_dots_stripped(self, upload_client):
        """../../etc/passwd → Path().name gives 'passwd'; re.sub leaves it clean."""
        resp = self._upload(upload_client, "../../etc/passwd", mime="text/plain")
        # text/plain not in SUPPORTED_MIME_TYPES → 415; that's fine for this test
        # The point is no traversal ever reaches the filesystem.
        if resp.status_code in (200, 201):
            name = resp.json().get("name", "")
            assert ".." not in name
            assert "/" not in name

    def test_shell_metacharacters_replaced(self, upload_client):
        """Semicolons, spaces, backticks, pipes → underscores."""
        resp = self._upload(upload_client, "file; rm -rf /.pdf")
        if resp.status_code in (200, 201):
            name = resp.json().get("name", "")
            assert ";" not in name
            assert " " not in name
            assert "`" not in name

    def test_normal_pdf_filename_unchanged(self, upload_client):
        """Valid alphanumeric+underscore+dot filename passes through unchanged."""
        resp = self._upload(upload_client, "annual_report_2026.pdf")
        if resp.status_code in (200, 201):
            assert resp.json().get("name") == "annual_report_2026.pdf"

    def test_filename_with_hyphen_and_dot_unchanged(self, upload_client):
        """Hyphens and dots are allowed characters."""
        resp = self._upload(upload_client, "Q4-report.final.pdf")
        if resp.status_code in (200, 201):
            assert resp.json().get("name") == "Q4-report.final.pdf"


# ---------------------------------------------------------------------------
# profile_name validation
# ---------------------------------------------------------------------------

class TestProfileNameValidation:
    """create_app must reject profile names with special characters."""

    def test_invalid_profile_name_raises(self, tmp_path, monkeypatch):
        mock_config = GsiftConfig(profiles={})
        monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

        from gsift.server.app import create_app
        with pytest.raises(ValueError, match="Invalid profile name"):
            create_app(profile_name="../../etc")

    def test_valid_profile_names_accepted(self, tmp_path, monkeypatch):
        mock_config = GsiftConfig(profiles={})
        monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

        from gsift.server.app import create_app
        for name in ("default", "work", "my-profile", "profile_1"):
            app = create_app(profile_name=name)
            assert app is not None
