"""SQLAlchemy ORM models for gsift metadata storage.

This module defines the database schema using SQLAlchemy 2.0 DeclarativeBase patterns
with Mapped[] and mapped_column() for type-safe model definitions.
"""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


class File(Base):
    """Model for storing Google Drive file metadata.

    This table stores the core file information retrieved from the Google Drive API,
    including name, path, MIME type, and timestamps.
    """

    __tablename__ = "files"

    file_id: Mapped[str] = mapped_column(String(44), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    mime_type: Mapped[str] = mapped_column(String(127))
    path: Mapped[str] = mapped_column(Text)
    parent_id: Mapped[Optional[str]] = mapped_column(String(44), nullable=True)
    drive_id: Mapped[Optional[str]] = mapped_column(String(44), nullable=True)
    size_bytes: Mapped[Optional[int]] = mapped_column(nullable=True)
    created_time: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    modified_time: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    md5_checksum: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    web_view_link: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    indexed_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="drive")
    permissions_refreshed_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    # Relationships
    permissions: Mapped[List["Permission"]] = relationship(
        back_populates="file", cascade="all, delete-orphan"
    )
    processing_status: Mapped[Optional["ProcessingStatus"]] = relationship(
        back_populates="file", cascade="all, delete-orphan", uselist=False
    )


class Permission(Base):
    """Model for storing file permission information.

    Tracks who has access to each file (user, group, domain, or anyone).
    Captures full permission metadata including:
    - "anyone with link" shares (type="anyone")
    - "anyone in domain" shares (type="domain")
    - Inherited permissions from parent folders (inherited=True)
    - Time-limited shares (expiration_time)
    """

    __tablename__ = "permissions"

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[str] = mapped_column(
        ForeignKey("files.file_id", ondelete="CASCADE")
    )
    permission_id: Mapped[str] = mapped_column(String(44))
    type: Mapped[str] = mapped_column(String(16))  # user, group, domain, anyone
    role: Mapped[str] = mapped_column(String(16))  # owner, writer, reader
    email_address: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    domain: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    inherited: Mapped[bool] = mapped_column(default=False)
    inherited_from: Mapped[Optional[str]] = mapped_column(String(44), nullable=True)
    expiration_time: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    deleted: Mapped[bool] = mapped_column(default=False)

    # Relationship back to File
    file: Mapped["File"] = relationship(back_populates="permissions")


class ProcessingStatus(Base):
    """Model for tracking file processing status.

    Used to track which files have been processed for embedding generation,
    including retry tracking for failed attempts.

    Status values:
    - status: Overall processing state (pending, completed, failed)
    - extraction_status: Content extraction state
        - pending: Not yet extracted
        - completed: Text successfully extracted
        - failed: Extraction error occurred
        - unsupported: MIME type not supported for extraction
        - skipped: Skipped (e.g., password protected)
    - summary_status: LLM summarization state
        - pending: Not yet summarized
        - completed: Summary generated
        - failed: LLM error occurred
    - embedding_status: Embedding generation state
        - pending: Not yet embedded
        - completed: Embedding generated
        - failed: Embedding error occurred
    - embedding_error: Error message if embedding failed
    - embedding_hash: SHA256 hash of embedded text (path+name+summary) for change detection
    """

    __tablename__ = "processing_status"

    file_id: Mapped[str] = mapped_column(
        ForeignKey("files.file_id", ondelete="CASCADE"), primary_key=True
    )
    # Overall processing status (backward compatible)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(default=0)
    last_attempt: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    processed_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    # Extraction status tracking
    extraction_status: Mapped[str] = mapped_column(String(16), default="pending")
    extraction_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Summary status tracking
    summary_status: Mapped[str] = mapped_column(String(16), default="pending")
    summary_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Embedding status tracking
    embedding_status: Mapped[str] = mapped_column(String(16), default="pending")
    embedding_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    embedding_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # SHA256 of sorted permission set — triggers re-embed when permissions change
    perm_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # Persisted extracted text (avoids re-extraction on --retry-summaries)
    extracted_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    extracted_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    # Relationship back to File
    file: Mapped["File"] = relationship(back_populates="processing_status")


class CrawlCheckpoint(Base):
    """Track crawl progress for resume capability.

    Uses composite primary key of (crawl_id, folder_id) to track
    the state of each folder within a crawl session.
    """

    __tablename__ = "crawl_checkpoints"

    # Unique identifier for this crawl session (UUID string)
    crawl_id: Mapped[str] = mapped_column(String(36), primary_key=True)

    # Folder being crawled
    folder_id: Mapped[str] = mapped_column(String(44), primary_key=True)

    # Current state: pending, in_progress, completed, failed
    state: Mapped[str] = mapped_column(String(16), default="pending")

    # Pagination token for resume within folder (stored when interrupted mid-pagination)
    page_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Progress tracking
    files_processed: Mapped[int] = mapped_column(default=0)
    started_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)

    # Error tracking
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(default=0)

    # Path info for logging/debugging
    folder_path: Mapped[str] = mapped_column(Text, default="/")
    depth: Mapped[int] = mapped_column(default=0)


class SyncState(Base):
    """Model for storing sync state for incremental updates.

    Single row table (id=1 always) - one sync state per profile.
    Stores the change token from Drive API for tracking changes since last sync.
    """

    __tablename__ = "sync_state"

    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    change_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_sync_time: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    last_full_sync_time: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    indexed_path_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class RetryQueue(Base):
    """Model for tracking failed file operations for retry.

    Tracks files that failed during sync operations, allowing for retry
    with exponential backoff and permanent failure marking after max retries.
    """

    __tablename__ = "retry_queue"

    file_id: Mapped[str] = mapped_column(String(44), primary_key=True)
    operation: Mapped[str] = mapped_column(String(16))  # add, update, delete, reprocess
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(default=0)
    first_failed: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    last_failed: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    file_data_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
