"""Shared pytest fixtures for gsift test suite.

Provides isolated fixtures for:
- SQLite metadata store (in-memory via temp file)
- ChromaDB vector store (temp directory)
- Mock Google Drive API responses
- Sample Drive file metadata (Docs, Sheets, PDFs, images)
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from gsift.storage.metadata import SQLiteMetadataStore
from gsift.storage.vectors import ChromaVectorStore


# ---------------------------------------------------------------------------
# Storage fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_store(tmp_path: Path) -> SQLiteMetadataStore:
    """Isolated SQLite metadata store per test (temp file, auto-cleaned)."""
    store = SQLiteMetadataStore(tmp_path / "test.db")
    store.initialize()
    yield store
    store.close()


@pytest.fixture
def vector_store(tmp_path: Path) -> ChromaVectorStore:
    """Isolated ChromaDB vector store per test (temp dir, auto-cleaned)."""
    store = ChromaVectorStore(tmp_path / "chroma_data", collection_name="test_collection")
    store.initialize()
    yield store
    store.close()


# ---------------------------------------------------------------------------
# Mock Drive API
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_drive() -> MagicMock:
    """Mock Google Drive API service."""
    return MagicMock()


# ---------------------------------------------------------------------------
# Sample Drive file metadata fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def doc_file_metadata() -> dict:
    """Sample Google Docs file metadata from Drive API."""
    return {
        "id": "doc_file_id_123456789012345678901234",
        "name": "Q4 Report",
        "mimeType": "application/vnd.google-apps.document",
        "parents": ["parent_folder_id_12345678901234"],
        "createdTime": "2024-01-01T00:00:00Z",
        "modifiedTime": "2024-06-01T00:00:00Z",
        "webViewLink": "https://docs.google.com/document/d/doc_file_id_123",
        "permissions": [
            {
                "id": "perm1",
                "type": "user",
                "role": "reader",
                "emailAddress": "alice@example.com",
            },
        ],
    }


@pytest.fixture
def pdf_file_metadata() -> dict:
    """Sample PDF file metadata from Drive API."""
    return {
        "id": "pdf_file_id_123456789012345678901234",
        "name": "spec.pdf",
        "mimeType": "application/pdf",
        "parents": ["parent_folder_id_12345678901234"],
        "createdTime": "2024-02-01T00:00:00Z",
        "modifiedTime": "2024-07-01T00:00:00Z",
        "md5Checksum": "abc123def456abc123def456abc12345",
        "size": "102400",
        "permissions": [
            {"id": "perm2", "type": "anyone", "role": "reader"},
        ],
    }


@pytest.fixture
def sheet_file_metadata() -> dict:
    """Sample Google Sheets file metadata from Drive API."""
    return {
        "id": "sheet_file_id_12345678901234567890123",
        "name": "Budget 2024",
        "mimeType": "application/vnd.google-apps.spreadsheet",
        "parents": ["parent_folder_id_12345678901234"],
        "createdTime": "2024-03-01T00:00:00Z",
        "modifiedTime": "2024-08-01T00:00:00Z",
        "permissions": [
            {"id": "perm3", "type": "domain", "role": "reader", "domain": "company.com"},
        ],
    }


@pytest.fixture
def image_file_metadata() -> dict:
    """Sample image file metadata from Drive API."""
    return {
        "id": "img_file_id_1234567890123456789012345",
        "name": "diagram.png",
        "mimeType": "image/png",
        "parents": ["parent_folder_id_12345678901234"],
        "size": "51200",
        "createdTime": "2024-04-01T00:00:00Z",
        "modifiedTime": "2024-09-01T00:00:00Z",
        "permissions": [],
    }
