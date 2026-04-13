"""Tests for embedding pre-warm and uvicorn graceful shutdown (SIF-33/SIF-36).

Covers:
- Startup handler accesses EmbeddingService.model to pre-warm SentenceTransformer
- Pre-warm failure is non-fatal (warning logged, server continues)
- Shutdown handler fires without error (TestClient lifespan context)
- Both uvicorn.run() calls in serve() include timeout_graceful_shutdown=8
"""
import inspect
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from starlette.testclient import TestClient

from gsift.core.config import GsiftConfig, ProfileConfig, ServerConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_app(monkeypatch, tmp_path: Path):
    """
    Build a minimal FastAPI app via create_app with all external deps mocked.
    Startup events are NOT cleared so lifespan fires on TestClient enter/exit.
    """
    mock_config = GsiftConfig(
        profiles={"default": ProfileConfig(server=ServerConfig())}
    )
    monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
    monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

    # Create a fake DB so startup doesn't bail early on missing file check
    db_path = tmp_path / "metadata.db"
    db_path.touch()

    mock_embedding = MagicMock()
    mock_metadata = MagicMock()
    mock_vector = MagicMock()
    mock_searcher = MagicMock()
    mock_searcher.vector_store.collection.count.return_value = 0

    with (
        patch("gsift.embedding.EmbeddingService", return_value=mock_embedding),
        patch("gsift.storage.metadata.SQLiteMetadataStore", return_value=mock_metadata),
        patch("gsift.storage.vectors.ChromaVectorStore", return_value=mock_vector),
        patch("gsift.search.Searcher", return_value=mock_searcher),
    ):
        from gsift.server.app import create_app
        app = create_app(profile_name="default", user_email="test@example.com")

    return app, mock_embedding


# ---------------------------------------------------------------------------
# Test: pre-warm accesses .model
# ---------------------------------------------------------------------------

class TestEmbeddingPrewarm:
    def test_prewarm_accesses_model_on_startup(self, tmp_path, monkeypatch):
        """Startup handler must access embedding_service.model to trigger lazy load."""
        mock_config = GsiftConfig(
            profiles={"default": ProfileConfig(server=ServerConfig())}
        )
        monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

        db_path = tmp_path / "metadata.db"
        db_path.touch()

        mock_embedding = MagicMock()
        accessed = []

        model_mock = MagicMock()
        type(mock_embedding).model = PropertyMock(
            side_effect=lambda: (accessed.append(True), model_mock)[1]
        )

        mock_metadata = MagicMock()
        mock_vector = MagicMock()
        mock_searcher = MagicMock()
        mock_searcher.vector_store.collection.count.return_value = 0

        with (
            patch("gsift.embedding.EmbeddingService", return_value=mock_embedding),
            patch("gsift.storage.metadata.SQLiteMetadataStore", return_value=mock_metadata),
            patch("gsift.storage.vectors.ChromaVectorStore", return_value=mock_vector),
            patch("gsift.search.Searcher", return_value=mock_searcher),
        ):
            from gsift.server.app import create_app
            app = create_app(profile_name="default", user_email="test@example.com")

        with TestClient(app):
            pass

        assert accessed, "embedding_service.model was never accessed during startup (pre-warm missing)"

    def test_prewarm_failure_is_nonfatal(self, tmp_path, monkeypatch, caplog):
        """If pre-warm raises, the server must still start (no exception propagated)."""
        import logging

        mock_config = GsiftConfig(
            profiles={"default": ProfileConfig(server=ServerConfig())}
        )
        monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

        db_path = tmp_path / "metadata.db"
        db_path.touch()

        mock_embedding = MagicMock()
        type(mock_embedding).model = PropertyMock(side_effect=RuntimeError("model load failed"))

        mock_metadata = MagicMock()
        mock_vector = MagicMock()
        mock_searcher = MagicMock()

        with (
            patch("gsift.embedding.EmbeddingService", return_value=mock_embedding),
            patch("gsift.storage.metadata.SQLiteMetadataStore", return_value=mock_metadata),
            patch("gsift.storage.vectors.ChromaVectorStore", return_value=mock_vector),
            patch("gsift.search.Searcher", return_value=mock_searcher),
        ):
            from gsift.server.app import create_app
            app = create_app(profile_name="default", user_email="test@example.com")

        with caplog.at_level(logging.WARNING, logger="gsift.server"):
            with TestClient(app):
                pass  # if this raises, the test fails — server must continue

        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("pre-warm" in m.lower() or "prewarm" in m.lower() for m in warning_messages), (
            f"Expected a pre-warm warning in logs. Got: {warning_messages}"
        )


# ---------------------------------------------------------------------------
# Test: shutdown handler fires without error
# ---------------------------------------------------------------------------

class TestShutdownHandler:
    def test_shutdown_handler_fires_cleanly(self, tmp_path, monkeypatch, caplog):
        """Shutdown handler must log and complete without raising."""
        import logging

        mock_config = GsiftConfig(
            profiles={"default": ProfileConfig(server=ServerConfig())}
        )
        monkeypatch.setattr("gsift.core.config.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.load_config", lambda *a, **kw: mock_config)
        monkeypatch.setattr("gsift.core.config.ensure_data_dir", lambda *a, **kw: tmp_path)

        db_path = tmp_path / "metadata.db"
        db_path.touch()

        mock_embedding = MagicMock()
        mock_metadata = MagicMock()
        mock_vector = MagicMock()
        mock_searcher = MagicMock()
        mock_searcher.vector_store.collection.count.return_value = 0

        with (
            patch("gsift.embedding.EmbeddingService", return_value=mock_embedding),
            patch("gsift.storage.metadata.SQLiteMetadataStore", return_value=mock_metadata),
            patch("gsift.storage.vectors.ChromaVectorStore", return_value=mock_vector),
            patch("gsift.search.Searcher", return_value=mock_searcher),
        ):
            from gsift.server.app import create_app
            app = create_app(profile_name="default", user_email="test@example.com")

        with caplog.at_level(logging.INFO, logger="gsift.server"):
            with TestClient(app):
                pass  # __exit__ triggers shutdown

        shutdown_messages = [r.message for r in caplog.records]
        assert any(
            "shutting down" in m.lower() or "gracefully" in m.lower()
            for m in shutdown_messages
        ), f"Expected shutdown log message. Got: {shutdown_messages}"


# ---------------------------------------------------------------------------
# Test: timeout_graceful_shutdown=8 in both serve() uvicorn.run() calls
# ---------------------------------------------------------------------------

class TestUvicornTimeout:
    def _get_main_source(self):
        import gsift.cli.main as main_module
        return inspect.getsource(main_module)

    def test_serve_uvicorn_runs_have_timeout(self):
        """Both serve() uvicorn.run() calls must include timeout_graceful_shutdown=8."""
        source = self._get_main_source()
        # Count occurrences of timeout_graceful_shutdown=8 in uvicorn.run calls
        count = source.count("timeout_graceful_shutdown=8")
        assert count >= 2, (
            f"Expected at least 2 occurrences of timeout_graceful_shutdown=8 "
            f"in main.py, found {count}. Both serve() uvicorn.run() calls must include it."
        )
