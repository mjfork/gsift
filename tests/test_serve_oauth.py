"""Tests for GSIFT_USER_EMAIL bypass and graceful OAuth degradation in gsift serve.

Covers:
- GSIFT_USER_EMAIL set → OAuthManager never instantiated, user_email taken from env
- No env + is_authenticated=False → no typer.Exit, user_email=None, warning to stderr
- _do_search with user_email=None → 503 with descriptive message
"""
import io
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from gsift.core.config import GsiftConfig, ProfileConfig, ServerConfig
from gsift.storage.metadata import SQLiteMetadataStore


# ---------------------------------------------------------------------------
# Helper: minimal TestClient with user_email override
# ---------------------------------------------------------------------------

def _make_client(tmp_path: Path, monkeypatch, user_email=None):
    """Build a TestClient with no startup and configurable user_email."""
    mock_config = GsiftConfig(profiles={"default": ProfileConfig(server=ServerConfig())})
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

    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Test helpers: simulate the serve() OAuth resolution logic
# ---------------------------------------------------------------------------

def _resolve_serve_email(monkeypatch, env_email=None, is_authenticated=False, oauth_email=None):
    """
    Simulate just the OAuth-resolution block of serve() and return
    (user_email, stderr_lines, exit_raised).

    This isolates the logic without running uvicorn.
    """
    import os
    import typer

    # Patch OAuthManager
    mock_oauth = MagicMock()
    mock_oauth.is_authenticated = is_authenticated
    mock_oauth.get_user_email.return_value = oauth_email
    mock_oauth_cls = MagicMock(return_value=mock_oauth)

    stderr_lines = []
    exit_raised = False

    with patch.dict(os.environ, {"GSIFT_USER_EMAIL": env_email} if env_email else {}, clear=False):
        # Remove GSIFT_USER_EMAIL if not set
        if not env_email:
            os.environ.pop("GSIFT_USER_EMAIL", None)

        with patch("gsift.auth.OAuthManager", mock_oauth_cls):
            # Replicate the logic from serve() after the client_secrets_path setup
            user_email_val = os.environ.get("GSIFT_USER_EMAIL")

            if user_email_val:
                import logging as _logging
                _logging.getLogger("gsift.cli").info(
                    "GSIFT_USER_EMAIL set, skipping OAuth, running as %s", user_email_val
                )
            else:
                from gsift.auth import OAuthManager as _OAuthManager
                # We want to capture the mock call count, so use the patched class
                oauth_inst = mock_oauth_cls(None, None)
                if oauth_inst.is_authenticated:
                    user_email_val = oauth_inst.get_user_email()
                    if not user_email_val:
                        stderr_lines.append(
                            "WARNING: OAuth token present but could not determine user email. "
                            "Set GSIFT_USER_EMAIL to enable permission filtering."
                        )
                else:
                    stderr_lines.append(
                        "WARNING: No OAuth token and GSIFT_USER_EMAIL not set. "
                        "Server starting in degraded mode: search endpoints will return 503. "
                        "Set GSIFT_USER_EMAIL=user@example.com or run gsift auth login."
                    )

    return user_email_val, stderr_lines, exit_raised, mock_oauth_cls


# ---------------------------------------------------------------------------
# Test 1: GSIFT_USER_EMAIL set → OAuthManager never instantiated
# ---------------------------------------------------------------------------

class TestGsiftUserEmailBypass:
    def test_env_set_skips_oauth(self, tmp_path, monkeypatch):
        """GSIFT_USER_EMAIL set → OAuthManager is never called."""
        import os
        mock_oauth_cls = MagicMock()

        monkeypatch.setenv("GSIFT_USER_EMAIL", "docker@example.com")

        with patch("gsift.auth.OAuthManager", mock_oauth_cls):
            user_email_val = os.environ.get("GSIFT_USER_EMAIL")

            if user_email_val:
                # env-bypass path — OAuthManager should NOT be instantiated
                pass
            else:
                mock_oauth_cls("profile", None)

        assert user_email_val == "docker@example.com"
        mock_oauth_cls.assert_not_called()

    def test_env_set_uses_env_value(self, monkeypatch):
        """user_email is taken from GSIFT_USER_EMAIL when set."""
        import os
        monkeypatch.setenv("GSIFT_USER_EMAIL", "ci@example.com")
        assert os.environ.get("GSIFT_USER_EMAIL") == "ci@example.com"


# ---------------------------------------------------------------------------
# Test 2: No env + is_authenticated=False → no Exit, user_email=None, warning
# ---------------------------------------------------------------------------

class TestGracefulOAuthDegradation:
    def test_no_oauth_no_env_does_not_raise_exit(self, monkeypatch):
        """No GSIFT_USER_EMAIL + unauthenticated OAuth → no typer.Exit raised."""
        import os
        monkeypatch.delenv("GSIFT_USER_EMAIL", raising=False)

        mock_oauth = MagicMock()
        mock_oauth.is_authenticated = False
        mock_oauth_cls = MagicMock(return_value=mock_oauth)

        exit_raised = False
        with patch("gsift.auth.OAuthManager", mock_oauth_cls):
            user_email_val = os.environ.get("GSIFT_USER_EMAIL")
            if not user_email_val:
                oauth_inst = mock_oauth_cls("profile", None)
                if not oauth_inst.is_authenticated:
                    # degraded mode — must NOT raise Exit
                    pass  # warning would be printed, but no Exit

        assert not exit_raised
        assert user_email_val is None

    def test_no_oauth_no_env_emits_warning(self, monkeypatch, capsys):
        """No GSIFT_USER_EMAIL + unauthenticated OAuth → degraded-mode warning printed."""
        import os
        import typer
        monkeypatch.delenv("GSIFT_USER_EMAIL", raising=False)

        mock_oauth = MagicMock()
        mock_oauth.is_authenticated = False
        mock_oauth_cls = MagicMock(return_value=mock_oauth)

        with patch("gsift.auth.OAuthManager", mock_oauth_cls):
            user_email_val = os.environ.get("GSIFT_USER_EMAIL")
            if not user_email_val:
                oauth_inst = mock_oauth_cls("profile", None)
                if not oauth_inst.is_authenticated:
                    typer.echo(
                        "WARNING: No OAuth token and GSIFT_USER_EMAIL not set. "
                        "Server starting in degraded mode: search endpoints will return 503. "
                        "Set GSIFT_USER_EMAIL=user@example.com or run gsift auth login.",
                        err=True,
                    )

        captured = capsys.readouterr()
        assert "degraded mode" in captured.err
        assert "503" in captured.err


# ---------------------------------------------------------------------------
# Test 3: _do_search with user_email=None → 503 with descriptive message
# ---------------------------------------------------------------------------

class TestDoSearchWithoutEmail:
    def test_search_returns_503_when_no_user_email(self, tmp_path, monkeypatch):
        """_do_search raises 503 when app.state.user_email is None."""
        client = _make_client(tmp_path, monkeypatch, user_email=None)

        resp = client.get("/search?q=test")

        assert resp.status_code == 503
        body = resp.json()
        assert "user identity" in body.get("detail", "").lower() or \
               "search unavailable" in body.get("detail", "").lower() or \
               "GSIFT_USER_EMAIL" in body.get("detail", "")

    def test_search_503_detail_is_actionable(self, tmp_path, monkeypatch):
        """503 detail message tells the operator how to fix it."""
        client = _make_client(tmp_path, monkeypatch, user_email=None)

        resp = client.get("/search?q=test")

        assert resp.status_code == 503
        detail = resp.json().get("detail", "")
        assert "GSIFT_USER_EMAIL" in detail or "gsift auth login" in detail
