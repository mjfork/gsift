"""SQLite metadata store implementation.

This module provides the SQLite implementation of the MetadataStore protocol
using SQLAlchemy 2.0 ORM patterns.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, joinedload

from gsift.storage.models import Base, File, Permission, ProcessingStatus


def _parse_datetime(value: Optional[str]) -> Optional[datetime]:
    """Parse ISO datetime string from Drive API.

    Args:
        value: ISO format datetime string or None.

    Returns:
        Parsed datetime or None.
    """
    if not value:
        return None
    try:
        # Handle both formats: with and without microseconds
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


class SQLiteMetadataStore:
    """SQLite implementation of metadata storage.

    Uses SQLAlchemy 2.0 with a local SQLite database for storing file metadata,
    permissions, and processing status.

    This class implements the MetadataStore protocol.
    """

    def __init__(self, db_path: Path) -> None:
        """Initialize the SQLite metadata store.

        Args:
            db_path: Path to the SQLite database file.
        """
        self.db_path = db_path
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            echo=False,
            connect_args={"check_same_thread": False},  # Required for SQLite
        )

    def initialize(self) -> None:
        """Create tables if not exists.

        This method is idempotent - safe to call multiple times.
        Creates the parent directory if needed.
        Runs lightweight ADD COLUMN migrations for new columns on existing DBs.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.engine.connect() as conn:
            conn.execute(text("PRAGMA journal_mode=WAL"))
            conn.commit()
        Base.metadata.create_all(self.engine)
        self._migrate()

    def _migrate(self) -> None:
        """Apply additive schema migrations for existing databases.

        Uses try/except on OperationalError so migrations are idempotent —
        safe to run against both new and existing databases.
        """
        import sqlalchemy as sa
        from sqlalchemy.exc import OperationalError

        column_migrations = [
            "ALTER TABLE processing_status ADD COLUMN extracted_text TEXT",
            "ALTER TABLE processing_status ADD COLUMN extracted_at DATETIME",
            "ALTER TABLE processing_status ADD COLUMN perm_hash VARCHAR(64)",
            "ALTER TABLE files ADD COLUMN permissions_refreshed_at DATETIME",
        ]
        with self.engine.connect() as conn:
            for sql in column_migrations:
                try:
                    conn.execute(sa.text(sql))
                    conn.commit()
                except OperationalError:
                    pass  # Column already exists

            # jobs table: tracks async background jobs (reindex, upload processing).
            # CREATE TABLE IF NOT EXISTS is idempotent; no try/except needed.
            conn.execute(sa.text("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL DEFAULT 'reindex',
                    status TEXT NOT NULL DEFAULT 'running',
                    error TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                )
            """))
            conn.commit()

    # ── Job store ─────────────────────────────────────────────────────────────

    def create_job(self, job_id: str, job_type: str = "reindex") -> None:
        """Insert a new job record with status='running'.

        Args:
            job_id: Unique job identifier (UUID string).
            job_type: Type label (e.g. 'reindex', 'upload').
        """
        import sqlalchemy as sa
        from datetime import timezone

        now = datetime.now(timezone.utc).isoformat()
        with self.engine.connect() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO jobs (id, job_type, status, started_at) VALUES (:id, :jt, 'running', :now)"
                ),
                {"id": job_id, "jt": job_type, "now": now},
            )
            conn.commit()

    def update_job(
        self,
        job_id: str,
        status: str,
        error: Optional[str] = None,
        finished_at: Optional[str] = None,
    ) -> None:
        """Update a job's status and optional error/finish time.

        Args:
            job_id: Job identifier to update.
            status: New status ('running', 'done', 'error').
            error: Error message if status is 'error'.
            finished_at: ISO timestamp when the job finished.
        """
        import sqlalchemy as sa

        with self.engine.connect() as conn:
            conn.execute(
                sa.text(
                    "UPDATE jobs SET status=:s, error=:e, finished_at=:f WHERE id=:id"
                ),
                {"s": status, "e": error, "f": finished_at, "id": job_id},
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[dict]:
        """Retrieve a job record by ID.

        Args:
            job_id: Job identifier to look up.

        Returns:
            Dict with keys status, error, started_at, finished_at, job_type.
            None if the job_id is not found.
        """
        import sqlalchemy as sa

        with self.engine.connect() as conn:
            row = conn.execute(
                sa.text("SELECT id, job_type, status, error, started_at, finished_at FROM jobs WHERE id=:id"),
                {"id": job_id},
            ).fetchone()
        if row is None:
            return None
        return {
            "job_id": row[0],
            "job_type": row[1],
            "status": row[2],
            "error": row[3],
            "started_at": row[4],
            "finished_at": row[5],
        }

    def get_file(self, file_id: str) -> Optional[dict]:
        """Retrieve file metadata by Google Drive file ID.

        Args:
            file_id: The Google Drive file ID (44-character string).

        Returns:
            Dictionary containing file metadata if found, None otherwise.
        """
        with Session(self.engine) as session:
            stmt = select(File).where(File.file_id == file_id)
            result = session.scalars(stmt).first()
            if result:
                return {
                    "file_id": result.file_id,
                    "name": result.name,
                    "mime_type": result.mime_type,
                    "path": result.path,
                    "parent_id": result.parent_id,
                    "size_bytes": result.size_bytes,
                    "created_time": result.created_time,
                    "modified_time": result.modified_time,
                    "md5_checksum": result.md5_checksum,
                    "web_view_link": result.web_view_link,
                    "indexed_at": result.indexed_at,
                    "source": result.source,
                }
            return None

    def upsert_file(self, file_id: str, metadata: dict) -> None:
        """Insert or update file metadata.

        Uses SQLAlchemy's merge pattern for upsert behavior.

        Args:
            file_id: The Google Drive file ID.
            metadata: Dictionary of file metadata fields to store.
        """
        with Session(self.engine) as session:
            # Create File object with provided metadata
            file_data = {"file_id": file_id, **metadata}
            file_obj = File(**file_data)
            session.merge(file_obj)
            session.commit()

    def list_pending(self, limit: int = 100) -> List[dict]:
        """Get files pending processing (embedding generation).

        Args:
            limit: Maximum number of files to return.

        Returns:
            List of file metadata dictionaries for files that need processing.
        """
        with Session(self.engine) as session:
            stmt = (
                select(File)
                .join(ProcessingStatus)
                .where(ProcessingStatus.status == "pending")
                .limit(limit)
            )
            results = session.scalars(stmt).all()
            return [{"file_id": f.file_id, "name": f.name} for f in results]

    def delete_file(self, file_id: str) -> None:
        """Remove file metadata by ID.

        Deletion cascades to related permissions and processing status.

        Args:
            file_id: The Google Drive file ID to delete.
        """
        with Session(self.engine) as session:
            stmt = select(File).where(File.file_id == file_id)
            file_obj = session.scalars(stmt).first()
            if file_obj:
                session.delete(file_obj)
                session.commit()

    def upsert_file_with_permissions(
        self,
        file_id: str,
        metadata: dict,
        permissions: list[dict],
    ) -> None:
        """Insert or update file with its permissions atomically.

        Replaces all existing permissions for the file with new ones.
        This ensures permission changes are captured on re-crawl.

        Args:
            file_id: The Google Drive file ID.
            metadata: Dictionary of file metadata fields.
            permissions: List of permission dictionaries from Drive API.
        """
        with Session(self.engine) as session:
            # Upsert file — stamp permissions_refreshed_at since we have fresh permission data
            file_data = {
                "file_id": file_id,
                "permissions_refreshed_at": datetime.utcnow(),
                **metadata,
            }
            file_obj = File(**file_data)
            file_obj = session.merge(file_obj)

            # Delete existing permissions (replaced with fresh data)
            session.query(Permission).filter(
                Permission.file_id == file_id
            ).delete()

            # Insert new permissions
            for perm in permissions:
                # Extract inheritance info from permissionDetails if present
                inherited = False
                inherited_from = None
                perm_details = perm.get("permissionDetails", [])
                for detail in perm_details:
                    if detail.get("inherited"):
                        inherited = True
                        inherited_from = detail.get("inheritedFrom")
                        break

                perm_obj = Permission(
                    file_id=file_id,
                    permission_id=perm.get("id", ""),
                    type=perm.get("type", "unknown"),
                    role=perm.get("role", "reader"),
                    email_address=perm.get("emailAddress"),
                    domain=perm.get("domain"),
                    display_name=perm.get("displayName"),
                    inherited=inherited,
                    inherited_from=inherited_from,
                    expiration_time=_parse_datetime(perm.get("expirationTime")),
                    deleted=perm.get("deleted", False),
                )
                session.add(perm_obj)

            session.commit()

    def get_file_with_permissions(self, file_id: str) -> Optional[dict]:
        """Retrieve file metadata with permissions.

        Args:
            file_id: The Google Drive file ID.

        Returns:
            Dictionary with file metadata and 'permissions' list, or None.
        """
        with Session(self.engine) as session:
            stmt = select(File).where(File.file_id == file_id)
            result = session.scalars(stmt).first()
            if not result:
                return None

            file_dict = {
                "file_id": result.file_id,
                "name": result.name,
                "mime_type": result.mime_type,
                "path": result.path,
                "parent_id": result.parent_id,
                "drive_id": result.drive_id,
                "size_bytes": result.size_bytes,
                "created_time": result.created_time,
                "modified_time": result.modified_time,
                "md5_checksum": result.md5_checksum,
                "web_view_link": result.web_view_link,
                "indexed_at": result.indexed_at,
                "summary": result.summary,
                "source": result.source,
                "permissions": [
                    {
                        "permission_id": p.permission_id,
                        "type": p.type,
                        "role": p.role,
                        "email_address": p.email_address,
                        "domain": p.domain,
                        "display_name": p.display_name,
                        "inherited": p.inherited,
                        "inherited_from": p.inherited_from,
                        "expiration_time": p.expiration_time,
                        "deleted": p.deleted,
                    }
                    for p in result.permissions
                ],
            }
            return file_dict

    def get_files_for_processing(
        self,
        retry_failed: bool = False,
        file_ids: Optional[List[str]] = None,
    ) -> List[File]:
        """Get files that need content extraction and summarization.

        Args:
            retry_failed: Include previously failed files
            file_ids: Specific file IDs to process (optional)

        Returns:
            List of File objects needing processing
        """
        from gsift.extraction import SUPPORTED_MIME_TYPES

        with Session(self.engine) as session:
            query = session.query(File).options(
                joinedload(File.processing_status)
            ).outerjoin(ProcessingStatus)

            if file_ids:
                query = query.filter(File.file_id.in_(file_ids))

            if retry_failed:
                # Get pending OR failed
                query = query.filter(
                    (ProcessingStatus.extraction_status.is_(None))
                    | (ProcessingStatus.extraction_status == "pending")
                    | (ProcessingStatus.extraction_status == "failed")
                )
            else:
                # Only pending (no status or pending)
                query = query.filter(
                    (ProcessingStatus.extraction_status.is_(None))
                    | (ProcessingStatus.extraction_status == "pending")
                )

            # Filter to supported MIME types
            query = query.filter(File.mime_type.in_(SUPPORTED_MIME_TYPES))

            return query.all()

    def get_files_for_summarization(
        self,
        retry_failed: bool = False,
        file_ids: Optional[List[str]] = None,
    ) -> List[File]:
        """Get files that need summarization (extracted but not summarized).

        Args:
            retry_failed: Include previously failed summaries
            file_ids: Specific file IDs to process (optional)

        Returns:
            List of File objects needing summarization
        """
        with Session(self.engine) as session:
            query = session.query(File).options(
                joinedload(File.processing_status)
            ).join(ProcessingStatus)

            if file_ids:
                query = query.filter(File.file_id.in_(file_ids))

            # Must be extracted
            query = query.filter(ProcessingStatus.extraction_status == "completed")

            if retry_failed:
                # Pending or failed summaries
                query = query.filter(
                    (ProcessingStatus.summary_status == "pending")
                    | (ProcessingStatus.summary_status == "failed")
                )
            else:
                # Only pending summaries
                query = query.filter(ProcessingStatus.summary_status == "pending")

            return query.all()

    def get_processing_status(self, file_id: str) -> Optional[dict]:
        """Return processing status for a single file.

        Args:
            file_id: The file ID to look up.

        Returns:
            Dict with extraction_status, summary_status, embedding_status
            and corresponding error fields, or None if no record exists.
        """
        with Session(self.engine) as session:
            ps = session.get(ProcessingStatus, file_id)
            if ps is None:
                return None
            return {
                "file_id": ps.file_id,
                "extraction_status": ps.extraction_status,
                "extraction_error": ps.extraction_error,
                "summary_status": ps.summary_status,
                "summary_error": ps.summary_error,
                "embedding_status": ps.embedding_status,
                "embedding_error": ps.embedding_error,
                "last_attempt": ps.last_attempt.isoformat() if ps.last_attempt else None,
                "attempts": ps.attempts,
            }

    def update_processing_status(
        self,
        file_id: str,
        extraction_status: Optional[str] = None,
        extraction_error: Optional[str] = None,
        summary_status: Optional[str] = None,
        summary_error: Optional[str] = None,
        summary: Optional[str] = None,
    ) -> None:
        """Update processing status for a file.

        Args:
            file_id: The Google Drive file ID.
            extraction_status: New extraction status (pending/completed/failed/unsupported).
            extraction_error: Error message from extraction.
            summary_status: New summary status (pending/completed/failed).
            summary_error: Error message from summarization.
            summary: Generated summary text to store on File.
        """
        from datetime import datetime

        with Session(self.engine) as session:
            # Update File.summary if provided
            if summary is not None:
                file = session.get(File, file_id)
                if file:
                    file.summary = summary

            # Get or create ProcessingStatus
            status = session.get(ProcessingStatus, file_id)
            if not status:
                status = ProcessingStatus(file_id=file_id, attempts=0)
                session.add(status)

            if extraction_status:
                status.extraction_status = extraction_status
            if extraction_error:
                status.extraction_error = extraction_error
            if summary_status:
                status.summary_status = summary_status
            if summary_error:
                status.summary_error = summary_error

            status.last_attempt = datetime.utcnow()
            status.attempts += 1

            session.commit()

    def update_extracted_text(
        self,
        file_id: str,
        extracted_text: str,
        extracted_at: Optional[datetime] = None,
    ) -> None:
        """Persist the extracted text for a file to avoid re-extraction on retry.

        Args:
            file_id: The Google Drive file ID.
            extracted_text: Raw text extracted from the file.
            extracted_at: Timestamp of extraction (defaults to utcnow).
        """
        from datetime import datetime as _datetime

        with Session(self.engine) as session:
            status = session.get(ProcessingStatus, file_id)
            if not status:
                status = ProcessingStatus(file_id=file_id, attempts=0)
                session.add(status)

            status.extracted_text = extracted_text
            status.extracted_at = extracted_at or _datetime.utcnow()
            session.commit()

    def get_files_for_embedding(
        self,
        retry_failed: bool = False,
        force_all: bool = False,
        file_ids: Optional[List[str]] = None,
    ) -> List[File]:
        """Get files that need embedding generation.

        Args:
            retry_failed: Include previously failed files
            force_all: Ignore hash checks, re-embed everything
            file_ids: Specific file IDs to process (optional)

        Returns:
            List of File objects needing embedding (must have summary)
        """
        with Session(self.engine) as session:
            query = session.query(File).options(
                joinedload(File.processing_status),
                joinedload(File.permissions),
            ).outerjoin(ProcessingStatus)

            # Filter to specific file IDs if provided
            if file_ids:
                query = query.filter(File.file_id.in_(file_ids))

            # Must have a summary (summary IS NOT NULL)
            query = query.filter(File.summary.isnot(None))

            # Exclude folders
            query = query.filter(File.mime_type != "application/vnd.google-apps.folder")

            if force_all:
                # Include all files with summaries
                pass
            elif retry_failed:
                # Pending OR failed
                query = query.filter(
                    (ProcessingStatus.embedding_status.is_(None))
                    | (ProcessingStatus.embedding_status == "pending")
                    | (ProcessingStatus.embedding_status == "failed")
                )
            else:
                # Only pending (no status or pending)
                query = query.filter(
                    (ProcessingStatus.embedding_status.is_(None))
                    | (ProcessingStatus.embedding_status == "pending")
                )

            return query.all()

    def update_embedding_status(
        self,
        file_id: str,
        embedding_status: Optional[str] = None,
        embedding_error: Optional[str] = None,
        embedding_hash: Optional[str] = None,
        perm_hash: Optional[str] = None,
    ) -> None:
        """Update embedding status for a file.

        Args:
            file_id: The Google Drive file ID.
            embedding_status: New status (pending/completed/failed).
            embedding_error: Error message if failed.
            embedding_hash: SHA256 hash of embedded content (path+name+summary).
            perm_hash: SHA256 hash of permission set; stored to detect ACL changes
                that require re-embedding even when content is unchanged.
        """
        with Session(self.engine) as session:
            # Get or create ProcessingStatus
            status = session.get(ProcessingStatus, file_id)
            if not status:
                status = ProcessingStatus(file_id=file_id, attempts=0)
                session.add(status)

            if embedding_status:
                status.embedding_status = embedding_status
            if embedding_error:
                status.embedding_error = embedding_error
            if embedding_hash:
                status.embedding_hash = embedding_hash
            if perm_hash:
                status.perm_hash = perm_hash

            session.commit()

    def get_embedded_files(self) -> List[File]:
        """Return all files whose embedding is complete.

        Used by ``gsift embed --migrate-permissions`` to backfill permission
        metadata on existing ChromaDB documents without re-running the LLM.

        Returns:
            List of File objects with eagerly loaded ``processing_status``
            and ``permissions`` relationships.
        """
        with Session(self.engine) as session:
            return (
                session.query(File)
                .options(
                    joinedload(File.processing_status),
                    joinedload(File.permissions),
                )
                .join(ProcessingStatus)
                .filter(ProcessingStatus.embedding_status == "completed")
                .all()
            )

    def get_files_needing_permission_refresh(
        self,
        interval_hours: int = 24,
        batch_size: int = 100,
    ) -> list[str]:
        """Return file IDs whose permissions are stale and need refreshing.

        Selects files where permissions_refreshed_at IS NULL or older than
        interval_hours. Returns at most batch_size file IDs, ordered by
        permissions_refreshed_at ascending (oldest first).

        Args:
            interval_hours: Age threshold in hours. Files last refreshed more
                than this many hours ago are included.
            batch_size: Maximum number of file IDs to return.

        Returns:
            List of file_id strings needing a permission refresh.
        """
        from datetime import timedelta
        from sqlalchemy import or_

        cutoff = datetime.utcnow() - timedelta(hours=interval_hours)

        with Session(self.engine) as session:
            stmt = (
                select(File.file_id)
                .where(
                    or_(
                        File.permissions_refreshed_at.is_(None),
                        File.permissions_refreshed_at < cutoff,
                    )
                )
                .order_by(File.permissions_refreshed_at.asc().nullsfirst())
                .limit(batch_size)
            )
            return list(session.scalars(stmt).all())

    def refresh_file_permissions(
        self,
        file_id: str,
        permissions: list[dict],
    ) -> None:
        """Replace permissions for a file and stamp permissions_refreshed_at.

        Called by the periodic permission refresh batch. Does NOT touch any
        other file metadata fields (unlike upsert_file_with_permissions).

        Args:
            file_id: The Google Drive file ID.
            permissions: Fresh list of permission dicts from Drive API.
                Pass an empty list to clear all permissions (e.g. on 403).
        """
        with Session(self.engine) as session:
            file_obj = session.get(File, file_id)
            if not file_obj:
                return

            # Replace permissions
            session.query(Permission).filter(
                Permission.file_id == file_id
            ).delete()

            for perm in permissions:
                inherited = False
                inherited_from = None
                for detail in perm.get("permissionDetails", []):
                    if detail.get("inherited"):
                        inherited = True
                        inherited_from = detail.get("inheritedFrom")
                        break

                session.add(Permission(
                    file_id=file_id,
                    permission_id=perm.get("id", ""),
                    type=perm.get("type", "unknown"),
                    role=perm.get("role", "reader"),
                    email_address=perm.get("emailAddress"),
                    domain=perm.get("domain"),
                    display_name=perm.get("displayName"),
                    inherited=inherited,
                    inherited_from=inherited_from,
                    expiration_time=_parse_datetime(perm.get("expirationTime")),
                    deleted=perm.get("deleted", False),
                ))

            file_obj.permissions_refreshed_at = datetime.utcnow()
            session.commit()

    def get_status_stats(self) -> dict:
        """Get aggregated index statistics for status command.

        Returns:
            Dictionary with counts and timestamps:
            - files_indexed: Total files in database
            - files_extracted: Files with extraction completed
            - files_summarized: Files with summary completed
            - files_embedded: Files with embedding completed
            - files_failed: Files with any failed status
            - files_unsupported: Files that cannot be processed (folders, shortcuts, etc.)
            - files_pending: Files that can be processed but haven't been
            - extraction_failed: Files with failed extraction
            - summary_failed: Files with failed summarization
            - embedding_failed: Files with failed embedding
            - last_crawl_time: ISO timestamp of most recent indexed_at
            - last_process_time: ISO timestamp of most recent processing attempt
        """
        from sqlalchemy import func, case, or_
        from gsift.extraction import SUPPORTED_MIME_TYPES

        # MIME types that are never processable
        SKIP_MIME_TYPES = {
            "application/vnd.google-apps.folder",
            "application/vnd.google-apps.shortcut",
            "application/vnd.google-apps.form",
            "application/vnd.google-apps.map",
            "application/vnd.google-apps.vid",  # Google Meet recordings (not downloadable)
        }

        with Session(self.engine) as session:
            # Total file count
            file_count = session.query(func.count(File.file_id)).scalar() or 0

            # Processing status counts using outerjoin
            status_query = session.query(
                func.count(case((ProcessingStatus.extraction_status == "completed", 1))),
                func.count(case((ProcessingStatus.summary_status == "completed", 1))),
                func.count(case((ProcessingStatus.embedding_status == "completed", 1))),
                # Individual failure counts
                func.count(case((ProcessingStatus.extraction_status == "failed", 1))),
                func.count(case((ProcessingStatus.summary_status == "failed", 1))),
                func.count(case((ProcessingStatus.embedding_status == "failed", 1))),
                # Unsupported (marked as such)
                func.count(case((ProcessingStatus.extraction_status == "unsupported", 1))),
            ).select_from(File).outerjoin(ProcessingStatus).first()

            # Count unsupported MIME types (folders, shortcuts, etc.)
            unsupported_count = session.query(func.count(File.file_id)).filter(
                File.mime_type.in_(SKIP_MIME_TYPES)
            ).scalar() or 0

            # Count files pending processing (supported MIME type, no extraction status)
            pending_count = session.query(func.count(File.file_id)).filter(
                File.mime_type.in_(SUPPORTED_MIME_TYPES)
            ).outerjoin(ProcessingStatus).filter(
                or_(
                    ProcessingStatus.extraction_status.is_(None),
                    ProcessingStatus.extraction_status == "pending"
                )
            ).scalar() or 0

            # Get timestamps
            last_indexed = session.query(func.max(File.indexed_at)).scalar()
            last_processed = session.query(
                func.max(ProcessingStatus.last_attempt)
            ).scalar()

            extraction_failed = status_query[3] or 0 if status_query else 0
            summary_failed = status_query[4] or 0 if status_query else 0
            embedding_failed = status_query[5] or 0 if status_query else 0
            marked_unsupported = status_query[6] or 0 if status_query else 0

            return {
                "files_indexed": file_count,
                "files_extracted": status_query[0] or 0 if status_query else 0,
                "files_summarized": status_query[1] or 0 if status_query else 0,
                "files_embedded": status_query[2] or 0 if status_query else 0,
                "files_failed": extraction_failed + summary_failed + embedding_failed,
                "files_unsupported": unsupported_count + marked_unsupported,
                "files_pending": pending_count,
                "extraction_failed": extraction_failed,
                "summary_failed": summary_failed,
                "embedding_failed": embedding_failed,
                "last_crawl_time": last_indexed.isoformat() if last_indexed else None,
                "last_process_time": last_processed.isoformat() if last_processed else None,
            }

    def get_corpus_texts(self) -> list[tuple[str, str]]:
        """Get (file_id, text) pairs for building the BM25 index.

        Returns every file that has extracted_text or a summary, concatenating
        both fields so that keyword queries can match either source.

        Returns:
            List of (file_id, document_text) tuples.  Only files with at least
            one non-empty text source are included.
        """
        with Session(self.engine) as session:
            stmt = (
                select(File.file_id, ProcessingStatus.extracted_text, File.summary)
                .outerjoin(ProcessingStatus, File.file_id == ProcessingStatus.file_id)
                .where(
                    (ProcessingStatus.extracted_text.isnot(None))
                    | (File.summary.isnot(None))
                )
            )
            rows = session.execute(stmt).all()

        corpus: list[tuple[str, str]] = []
        for file_id, extracted_text, summary in rows:
            parts = []
            if extracted_text:
                parts.append(extracted_text)
            if summary:
                parts.append(summary)
            if parts:
                corpus.append((file_id, "\n".join(parts)))
        return corpus

    def get_pipeline_breakdown(self) -> dict:
        """Get per-stage processing status counts.

        Returns a dict with keys 'extraction', 'summary', 'embedding', each
        mapping to a dict of {status_value: count} for that stage.
        """
        with Session(self.engine) as session:
            extraction_rows = (
                session.query(ProcessingStatus.extraction_status, __import__("sqlalchemy").func.count(ProcessingStatus.file_id))
                .group_by(ProcessingStatus.extraction_status)
                .all()
            )
            summary_rows = (
                session.query(ProcessingStatus.summary_status, __import__("sqlalchemy").func.count(ProcessingStatus.file_id))
                .group_by(ProcessingStatus.summary_status)
                .all()
            )
            embedding_rows = (
                session.query(ProcessingStatus.embedding_status, __import__("sqlalchemy").func.count(ProcessingStatus.file_id))
                .group_by(ProcessingStatus.embedding_status)
                .all()
            )
            return {
                "extraction": {status: count for status, count in extraction_rows},
                "summary": {status: count for status, count in summary_rows},
                "embedding": {status: count for status, count in embedding_rows},
            }

    def get_failed_files(self, limit: int = 50) -> List[dict]:
        """Get files with any failed processing status, newest attempts first.

        Args:
            limit: Maximum number of files to return.

        Returns:
            List of dicts with file metadata and per-stage error details.
        """
        from sqlalchemy import or_

        with Session(self.engine) as session:
            rows = (
                session.query(File, ProcessingStatus)
                .join(ProcessingStatus, File.file_id == ProcessingStatus.file_id)
                .filter(
                    or_(
                        ProcessingStatus.extraction_status == "failed",
                        ProcessingStatus.summary_status == "failed",
                        ProcessingStatus.embedding_status == "failed",
                    )
                )
                .order_by(ProcessingStatus.last_attempt.desc())
                .limit(limit)
                .all()
            )

            result = []
            for f, ps in rows:
                errors = []
                if ps.extraction_status == "failed":
                    errors.append({"stage": "extraction", "error": ps.extraction_error})
                if ps.summary_status == "failed":
                    errors.append({"stage": "summary", "error": ps.summary_error})
                if ps.embedding_status == "failed":
                    errors.append({"stage": "embedding", "error": ps.embedding_error})
                result.append({
                    "file_id": f.file_id,
                    "name": f.name,
                    "path": f.path,
                    "mime_type": f.mime_type,
                    "errors": errors,
                    "last_attempt": ps.last_attempt.isoformat() if ps.last_attempt else None,
                })
            return result

    def reset_file_for_requeue(self, file_id: str) -> bool:
        """Reset all failed processing stages back to pending.

        Clears error messages alongside the status reset so the file will be
        picked up on the next run of ``gsift process`` / ``gsift embed``.

        Args:
            file_id: The Google Drive file ID.

        Returns:
            True if the file was found and updated, False if not found.
        """
        with Session(self.engine) as session:
            status = session.get(ProcessingStatus, file_id)
            if not status:
                return False

            if status.extraction_status == "failed":
                status.extraction_status = "pending"
                status.extraction_error = None
            if status.summary_status == "failed":
                status.summary_status = "pending"
                status.summary_error = None
            if status.embedding_status == "failed":
                status.embedding_status = "pending"
                status.embedding_error = None

            session.commit()
            return True

    def close(self) -> None:
        """Clean up resources (dispose of engine).

        Should be called when the store is no longer needed.
        """
        self.engine.dispose()

    def get_sync_state(self) -> Optional[dict]:
        """Get current sync state.

        Returns:
            Dict with change_token, last_sync_time, last_full_sync_time, indexed_path_hash
            or None if no sync state exists.
        """
        from gsift.storage.models import SyncState

        with Session(self.engine) as session:
            state = session.get(SyncState, 1)
            if not state:
                return None
            return {
                "change_token": state.change_token,
                "last_sync_time": state.last_sync_time,
                "last_full_sync_time": state.last_full_sync_time,
                "indexed_path_hash": state.indexed_path_hash,
            }

    def update_sync_state(
        self,
        change_token: Optional[str] = None,
        last_sync_time: Optional[datetime] = None,
        last_full_sync_time: Optional[datetime] = None,
        indexed_path_hash: Optional[str] = None,
    ) -> None:
        """Update sync state (upsert).

        Args:
            change_token: New change token from Drive API.
            last_sync_time: Timestamp of this sync.
            last_full_sync_time: Timestamp if this was a full sync.
            indexed_path_hash: Hash of indexed paths.
        """
        from gsift.storage.models import SyncState

        with Session(self.engine) as session:
            state = session.get(SyncState, 1)
            if not state:
                state = SyncState(id=1)
                session.add(state)

            if change_token is not None:
                state.change_token = change_token
            if last_sync_time is not None:
                state.last_sync_time = last_sync_time
            if last_full_sync_time is not None:
                state.last_full_sync_time = last_full_sync_time
            if indexed_path_hash is not None:
                state.indexed_path_hash = indexed_path_hash

            session.commit()

    def clear_sync_state(self) -> None:
        """Clear sync state to force full re-index."""
        from gsift.storage.models import SyncState

        with Session(self.engine) as session:
            state = session.get(SyncState, 1)
            if state:
                session.delete(state)
                session.commit()

    def add_to_retry_queue(
        self,
        file_id: str,
        operation: str,
        error_message: str,
        file_data: Optional[dict] = None,
    ) -> None:
        """Add or update file in retry queue.

        Args:
            file_id: Google Drive file ID.
            operation: What failed (add, update, delete, reprocess).
            error_message: Error details.
            file_data: Optional file metadata to cache for retry.
        """
        from gsift.storage.models import RetryQueue

        with Session(self.engine) as session:
            entry = session.get(RetryQueue, file_id)
            if entry:
                entry.retry_count += 1
                entry.last_failed = datetime.utcnow()
                entry.error_message = error_message
            else:
                entry = RetryQueue(
                    file_id=file_id,
                    operation=operation,
                    error_message=error_message,
                    file_data_json=json.dumps(file_data) if file_data else None,
                )
                session.add(entry)
            session.commit()

    def get_retry_queue(self, max_retries: int = 5) -> List[dict]:
        """Get files that need retry (under max retry count).

        Args:
            max_retries: Skip files with this many failed attempts.

        Returns:
            List of dicts with file_id, operation, file_data_json.
        """
        from gsift.storage.models import RetryQueue

        with Session(self.engine) as session:
            entries = session.query(RetryQueue).filter(
                RetryQueue.retry_count < max_retries
            ).all()
            return [
                {
                    "file_id": e.file_id,
                    "operation": e.operation,
                    "file_data": json.loads(e.file_data_json) if e.file_data_json else None,
                    "retry_count": e.retry_count,
                }
                for e in entries
            ]

    def remove_from_retry_queue(self, file_id: str) -> None:
        """Remove file from retry queue after successful processing."""
        from gsift.storage.models import RetryQueue

        with Session(self.engine) as session:
            entry = session.get(RetryQueue, file_id)
            if entry:
                session.delete(entry)
                session.commit()

    def list_files(
        self,
        folder: Optional[str] = None,
        mime_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[dict]:
        """List files with optional folder and type filters.

        Args:
            folder: Filter by folder path prefix (e.g., "/Finance").
            mime_type: Filter by MIME type.
            limit: Maximum files to return.
            offset: Skip first N files.

        Returns:
            List of file dicts with permissions included.
        """
        with Session(self.engine) as session:
            query = session.query(File).options(joinedload(File.permissions))

            # Exclude folders from listing
            query = query.filter(File.mime_type != "application/vnd.google-apps.folder")

            if folder:
                # Match folder path prefix
                query = query.filter(File.path.like(f"{folder}%"))

            if mime_type:
                query = query.filter(File.mime_type == mime_type)

            # Order by path for consistent results
            query = query.order_by(File.path, File.name)

            # Apply pagination
            query = query.offset(offset).limit(limit)

            results = []
            for f in query.all():
                results.append({
                    "file_id": f.file_id,
                    "name": f.name,
                    "mime_type": f.mime_type,
                    "path": f.path,
                    "size_bytes": f.size_bytes,
                    "created_time": f.created_time,
                    "modified_time": f.modified_time,
                    "web_view_link": f.web_view_link,
                    "summary": f.summary,
                    "source": f.source,
                    "permissions": [
                        {
                            "type": p.type,
                            "role": p.role,
                            "email_address": p.email_address,
                            "domain": p.domain,
                        }
                        for p in f.permissions
                    ],
                })
            return results

    def count_files(
        self,
        folder: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> int:
        """Count files matching filters.

        Args:
            folder: Filter by folder path prefix.
            mime_type: Filter by MIME type.

        Returns:
            Count of matching files.
        """
        from sqlalchemy import func

        with Session(self.engine) as session:
            query = session.query(func.count(File.file_id))

            # Exclude folders
            query = query.filter(File.mime_type != "application/vnd.google-apps.folder")

            if folder:
                query = query.filter(File.path.like(f"{folder}%"))

            if mime_type:
                query = query.filter(File.mime_type == mime_type)

            return query.scalar() or 0
