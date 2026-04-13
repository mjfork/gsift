"""Tests for server startup pre-warm and shutdown handler (SIF-33/SIF-36).

Verifies:
- EmbeddingService.model is accessed during startup to pre-warm the model
- Pre-warm failure is non-fatal (server still starts)
- Shutdown handler fires without error
- Both uvicorn.run() calls in the serve command include timeout_graceful_shutdown=8
"""
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import pytest
from starlette.testclient import TestClient

from gsift.core.config import GsiftConfig, ProfileConfig, ServerConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_app(monkeypatch, tmp_path: Path, mock_embedding: MagicMock):
    """Create a minimal server app with all heavy dependencies mocked."""
    mock_config = GsiftConfig(profiles={"default": ProfileConfig(server=ServerConfig())})
    monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

    # Create a real DB file so db_path.exists() returns True
    (tmp_path / "metadata.db").touch()

    monkeypatch.setattr("gsift.storage.metadata.SQLiteMetadataStore", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("gsift.storage.vectors.ChromaVectorStore", lambda *a, **kw: MagicMock())
    monkeypatch.setattr("gsift.embedding.EmbeddingService", lambda *a, **kw: mock_embedding)
    monkeypatch.setattr("gsift.search.Searcher", lambda **kw: MagicMock())

    from gsift.server.app import create_app
    return create_app(profile_name="default")


# ---------------------------------------------------------------------------
# Pre-warm tests
# ---------------------------------------------------------------------------

def test_startup_prewarms_embedding_model(monkeypatch, tmp_path):
    """EmbeddingService.model is accessed during startup to pre-warm the model."""
    mock_embedding = MagicMock()
    model_prop = PropertyMock(return_value=MagicMock())
    type(mock_embedding).model = model_prop

    app = _make_app(monkeypatch, tmp_path, mock_embedding)

    with TestClient(app):
        pass

    model_prop.assert_called()


def test_startup_prewarm_failure_is_nonfatal(monkeypatch, tmp_path):
    """If .model raises during pre-warm, startup still completes successfully."""
    mock_embedding = MagicMock()
    model_prop = PropertyMock(side_effect=RuntimeError("model download failed"))
    type(mock_embedding).model = model_prop

    app = _make_app(monkeypatch, tmp_path, mock_embedding)

    with TestClient(app) as client:
        # Startup should succeed despite pre-warm failure — no init_error set
        assert getattr(app.state, "init_error", None) is None


# ---------------------------------------------------------------------------
# Shutdown handler test
# ---------------------------------------------------------------------------

def test_shutdown_handler_fires_without_error(monkeypatch, tmp_path):
    """Shutdown handler runs cleanly when TestClient context exits."""
    mock_embedding = MagicMock()
    type(mock_embedding).model = PropertyMock(return_value=MagicMock())

    app = _make_app(monkeypatch, tmp_path, mock_embedding)

    # TestClient context manager triggers both startup and shutdown.
    # No exception means the shutdown handler fired cleanly.
    with TestClient(app):
        pass


# ---------------------------------------------------------------------------
# uvicorn timeout_graceful_shutdown test
# ---------------------------------------------------------------------------

def test_serve_uvicorn_calls_have_graceful_shutdown_timeout():
    """Both serve-command uvicorn.run() calls include timeout_graceful_shutdown=8."""
    src = (Path(__file__).parent.parent / "src/gsift/cli/main.py").read_text()

    serve_lines = [
        line for line in src.splitlines()
        if "uvicorn.run(" in line and "bind_host" in line
    ]
    assert len(serve_lines) == 2, (
        f"Expected 2 serve uvicorn.run() lines (with bind_host), found {len(serve_lines)}: {serve_lines}"
    )
    for line in serve_lines:
        assert "timeout_graceful_shutdown=8" in line, (
            f"Missing timeout_graceful_shutdown=8 in: {line!r}"
        )
