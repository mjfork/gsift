"""FastAPI application for gsift server.

Provides semantic search API with configurable auth, CORS, and binding.
"""

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Optional

_VALID_PROFILE_RE = re.compile(r'^[a-zA-Z0-9_-]+$')

import psutil


def get_tailscale_ip() -> Optional[str]:
    """Find the Tailscale interface IP address."""
    for iface_name, addrs in psutil.net_if_addrs().items():
        for addr in addrs:
            if addr.family == socket.AF_INET:
                ip = addr.address
                try:
                    ip_obj = ipaddress.ip_address(ip)
                    if ip_obj in ipaddress.ip_network("100.64.0.0/10"):
                        return ip
                except ValueError:
                    continue
    return None


@dataclass
class SearchRequest:
    """Search request parameters."""

    query: str
    limit: int = 25
    offset: int = 0
    folder: Optional[str] = None
    include_summary: bool = False
    type_filter: Optional[str] = None


@dataclass
class SearchResult:
    """Single search result."""

    file_id: str
    name: str
    path: str
    mime_type: str
    web_view_link: Optional[str]
    score: float
    summary: Optional[str] = None
    created_time: Optional[str] = None
    modified_time: Optional[str] = None
    size_bytes: Optional[int] = None


def create_app(
    profile_name: str = "default",
    user_email: Optional[str] = None,
):
    """Create FastAPI application for gsift server.

    Args:
        profile_name: gsift profile to use
        user_email: Email for permission filtering (from server's OAuth)

    Returns:
        FastAPI application instance
    """
    if not _VALID_PROFILE_RE.match(profile_name):
        raise ValueError(
            f"Invalid profile name: {profile_name!r}. Must match [a-zA-Z0-9_-]+"
        )

    import hashlib
    import mimetypes
    import uuid
    from datetime import datetime
    from pathlib import Path

    from fastapi import BackgroundTasks, Depends, FastAPI, File as FastAPIFile, HTTPException, Query, Request, Security, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel, Field

    from gsift.core import load_config
    from gsift.core.config import ServerConfig, ensure_data_dir
    from gsift.embedding import EmbeddingService
    from gsift.search import Searcher
    from gsift.storage.metadata import SQLiteMetadataStore
    from gsift.storage.vectors import ChromaVectorStore

    config = load_config()
    profile_config = config.profiles.get(profile_name)
    server_config = profile_config.server if profile_config else ServerConfig()

    app = FastAPI(
        title="gsift",
        description="Semantic search API for Google Drive",
        version="1.0.0",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=server_config.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Auth
    security = HTTPBearer(auto_error=False)

    async def verify_api_key(
        credentials: Optional[HTTPAuthorizationCredentials] = Security(security),
    ):
        if not server_config.api_key:
            return
        if not credentials or credentials.credentials != server_config.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    # Admin auth (separate key from search auth)
    async def verify_admin_key(
        credentials: Optional[HTTPAuthorizationCredentials] = Security(security),
    ):
        if not server_config.admin_api_key:
            # No admin key configured — admin endpoints are inaccessible.
            # Reject even if api_key is set; admin requires its own key.
            raise HTTPException(
                status_code=503,
                detail=(
                    "Admin endpoints require admin_api_key to be configured. "
                    "Set server.admin_api_key in config.yaml or GSIFT_ADMIN_API_KEY env var."
                ),
            )
        if not credentials or credentials.credentials != server_config.admin_api_key:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing admin API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    # Store state
    app.state.profile_name = profile_name
    app.state.user_email = user_email
    app.state.searcher = None
    app.state.metadata_store = None
    app.state._started_at = None
    app.state.init_error = None  # Set on startup failure; causes 503 on all data routes

    @app.on_event("startup")
    async def startup():
        """Initialize search services.

        On failure, sets app.state.init_error and returns without raising so
        that uvicorn continues running and can serve /health (503) instead of
        crashing with an unformatted traceback.
        """
        import logging as _logging
        _log = _logging.getLogger("gsift.server")

        if not server_config.api_key:
            _log.warning(
                "api_key is not configured; server accepts unauthenticated requests. "
                "Set server.api_key in config.yaml or use GSIFT_API_KEY env var."
            )
        if not server_config.admin_api_key:
            _log.warning(
                "admin_api_key is not configured; admin endpoints are inaccessible. "
                "Set server.admin_api_key in config.yaml or use GSIFT_ADMIN_API_KEY env var."
            )

        try:
            if not profile_config:
                raise RuntimeError(f"Profile '{profile_name}' not found in config")

            data_dir = ensure_data_dir(profile_name)
            db_path = data_dir / "metadata.db"

            if not db_path.exists():
                raise RuntimeError(
                    f"No index found at {db_path}. Run 'gsift index' first."
                )

            metadata_store = SQLiteMetadataStore(db_path)
            # Run schema migrations (including jobs table) on startup.
            metadata_store.initialize()
            vector_store = ChromaVectorStore(data_dir)
            vector_store.initialize()
            embedding_service = EmbeddingService(profile_config.embedding)

            try:
                _ = embedding_service.model  # triggers SentenceTransformer load
                _log.info("Embedding model pre-warmed")
            except Exception as e:
                _log.warning("Embedding model pre-warm failed (non-fatal): %s", e)

            app.state.metadata_store = metadata_store
            app.state.searcher = Searcher(
                embedding_service=embedding_service,
                vector_store=vector_store,
                metadata_store=metadata_store,
            )
            app.state._started_at = datetime.utcnow()

        except Exception as exc:
            _log.error("Server startup failed: %s", exc)
            app.state.init_error = str(exc)
            # Do NOT re-raise: let uvicorn keep running so /health can report
            # the degraded state instead of showing an unformatted traceback.

    @app.on_event("shutdown")
    async def shutdown():
        import logging as _logging
        _log = _logging.getLogger("gsift.server")
        _log.info("Server shutting down gracefully")

    def _require_ready():
        """Raise HTTP 503 with a helpful message if startup failed."""
        err = getattr(app.state, "init_error", None)
        if err:
            from fastapi import HTTPException
            raise HTTPException(
                status_code=503,
                detail=f"Server not ready: {err}",
            )

    @app.get("/health")
    async def health():
        """Health check endpoint.

        Returns 200 with status='ok' when ready, or 503 with status='degraded'
        and an error description when startup failed.  Callers should inspect
        the 'status' field; container healthchecks can use the HTTP status code
        to distinguish healthy from degraded.
        """
        err = getattr(app.state, "init_error", None)
        if err:
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "error": err, "profile": profile_name},
            )
        return {"status": "ok", "profile": profile_name}

    @app.get("/search", dependencies=[Depends(verify_api_key)])
    async def search_get(
        q: str = Query(..., description="Search query"),
        limit: int = Query(25, ge=1, le=100, description="Max results"),
        offset: int = Query(0, ge=0, description="Skip N results"),
        folder: Optional[str] = Query(None, description="Limit to folder path"),
        include_summary: bool = Query(False, description="Include summaries"),
        type: Optional[str] = Query(None, description="Filter by type"),
    ):
        """Search indexed files (GET)."""
        return _do_search(
            app, q, limit, offset, folder, include_summary, type
        )

    class SearchBody(BaseModel):
        query: str = Field(..., description="Search query")
        limit: int = Field(25, ge=1, le=100, description="Max results")
        offset: int = Field(0, ge=0, description="Skip N results")
        folder: Optional[str] = Field(None, description="Limit to folder path")
        include_summary: bool = Field(False, description="Include summaries")
        type: Optional[str] = Field(None, description="Filter by type")

    @app.post("/search", dependencies=[Depends(verify_api_key)])
    async def search_post(body: SearchBody):
        """Search indexed files (POST with JSON body)."""
        return _do_search(
            app, body.query, body.limit, body.offset,
            body.folder, body.include_summary, body.type,
        )

    @app.get("/documents/{file_id}", dependencies=[Depends(verify_api_key)])
    async def get_document(file_id: str):
        """Get full metadata and summary for a document."""
        _require_ready()
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        file_data = app.state.metadata_store.get_file_with_permissions(file_id)
        if not file_data:
            raise HTTPException(status_code=404, detail=f"Document not found: {file_id}")

        return {
            "file_id": file_data["file_id"],
            "name": file_data["name"],
            "path": file_data["path"],
            "mime_type": file_data["mime_type"],
            "web_view_link": file_data.get("web_view_link"),
            "size_bytes": file_data.get("size_bytes"),
            "created_time": file_data["created_time"].isoformat() if file_data.get("created_time") else None,
            "modified_time": file_data["modified_time"].isoformat() if file_data.get("modified_time") else None,
            "summary": file_data.get("summary"),
        }

    @app.get("/sources", dependencies=[Depends(verify_api_key)])
    async def list_sources():
        """List indexed sources/folders."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        stats = app.state.metadata_store.get_status_stats()
        return {
            "files_indexed": stats["files_indexed"],
            "files_embedded": stats["files_embedded"],
            "files_summarized": stats["files_summarized"],
            "files_pending": stats["files_pending"],
            "files_failed": stats["files_failed"],
            "last_crawl_time": stats["last_crawl_time"],
            "last_process_time": stats["last_process_time"],
        }

    @app.get("/stats", dependencies=[Depends(verify_api_key)])
    async def get_stats():
        """Get full index statistics."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        return app.state.metadata_store.get_status_stats()

    @app.post("/upload", dependencies=[Depends(verify_api_key)])
    async def upload_file(
        background_tasks: BackgroundTasks,
        file: UploadFile = FastAPIFile(...),
    ):
        """Upload a file for indexing through the extraction pipeline.

        Accepts multipart file upload, stores the bytes, and immediately
        returns a job handle.  Extraction → summarisation → embedding runs
        in the background.  Poll /documents/{file_id}/status for progress.
        """
        _require_ready()
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        from gsift.extraction import SUPPORTED_MIME_TYPES

        content_type = file.content_type
        if not content_type:
            guessed, _ = mimetypes.guess_type(file.filename or "")
            content_type = guessed or "application/octet-stream"

        if content_type not in SUPPORTED_MIME_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type: {content_type}",
            )

        data_dir = ensure_data_dir(profile_name)
        uploads_dir = data_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)

        file_id = str(uuid.uuid4())
        raw_name = Path(file.filename).name if file.filename else file_id
        # Strip everything except alphanumerics, dots, hyphens, and underscores.
        safe_name = re.sub(r'[^a-zA-Z0-9._\-]', '_', raw_name) or file_id
        dest = uploads_dir / f"{file_id}_{safe_name}"

        content_bytes = await file.read()
        dest.write_bytes(content_bytes)

        md5 = hashlib.md5(content_bytes).hexdigest()
        now = datetime.utcnow()

        app.state.metadata_store.upsert_file(file_id, {
            "name": safe_name,
            "mime_type": content_type,
            "path": f"/uploads/{safe_name}",
            "parent_id": None,
            "drive_id": None,
            "size_bytes": len(content_bytes),
            "created_time": now,
            "modified_time": now,
            "md5_checksum": md5,
            "web_view_link": None,
            "indexed_at": now,
            "source": "upload",
        })

        app.state.metadata_store.update_processing_status(
            file_id, extraction_status="pending",
        )

        # Capture references before the response is sent so the background
        # task has everything it needs without touching app.state again.
        _metadata_store = app.state.metadata_store
        _searcher = app.state.searcher

        def _process_upload_bg():
            """Run extraction → summarisation → embedding in background thread."""
            import logging as _logging
            from gsift.extraction import LocalExtractor
            from gsift.extraction.summarizer import create_summarizer

            try:
                extractor = LocalExtractor()
                if not extractor.can_extract(content_type):
                    _metadata_store.update_processing_status(
                        file_id, extraction_status="not_extractable"
                    )
                    return

                extraction = extractor.extract(file_id, content_type, dest)
                if not extraction.success:
                    _metadata_store.update_processing_status(
                        file_id,
                        extraction_status="failed",
                        extraction_error=extraction.error,
                    )
                    return

                _metadata_store.update_processing_status(
                    file_id, extraction_status="completed", summary_status="pending",
                )

                summarizer = create_summarizer(profile_config.llm)
                summary_result = summarizer.summarize(file_id, extraction.content)
                if not summary_result.success:
                    _metadata_store.update_processing_status(
                        file_id,
                        summary_status="failed",
                        summary_error=summary_result.error,
                    )
                    return

                _metadata_store.update_processing_status(
                    file_id,
                    summary_status="completed",
                    summary=summary_result.summary,
                )

                embed_result = _searcher.embedding_service.embed_one(
                    file_id=file_id,
                    path=f"/uploads/{safe_name}",
                    name=safe_name,
                    summary=summary_result.summary,
                )
                if embed_result.success:
                    _searcher.vector_store.add(
                        file_id=file_id,
                        embedding=embed_result.embedding,
                        metadata={"path": f"/uploads/{safe_name}", "name": safe_name},
                    )
                    _metadata_store.update_embedding_status(
                        file_id,
                        embedding_status="completed",
                        embedding_hash=embed_result.content_hash,
                    )
                else:
                    _metadata_store.update_embedding_status(
                        file_id,
                        embedding_status="failed",
                        embedding_error=embed_result.error,
                    )
            except Exception as exc:
                _logging.getLogger("gsift.server").error(
                    "Upload pipeline failed for %s: %s", file_id, exc
                )
                _metadata_store.update_processing_status(
                    file_id,
                    extraction_status="failed",
                    extraction_error=f"Unexpected error: {exc}",
                )

        background_tasks.add_task(_process_upload_bg)

        return JSONResponse(
            status_code=202,
            content={
                "file_id": file_id,
                "name": safe_name,
                "status": "processing",
                "poll": f"/documents/{file_id}/status",
            },
        )

    @app.get("/documents/{file_id}/status", dependencies=[Depends(verify_api_key)])
    async def get_upload_status(file_id: str):
        """Poll the processing status of an uploaded document.

        Returns a per-stage breakdown so clients know exactly where the
        pipeline is without needing to re-upload.
        """
        _require_ready()
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        status = app.state.metadata_store.get_processing_status(file_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"No processing record for: {file_id}")

        # Derive an overall status from the per-stage values.
        stages = {
            "extraction": status.get("extraction_status", "pending"),
            "summary": status.get("summary_status", "pending"),
            "embedding": status.get("embedding_status", "pending"),
        }
        if any(v == "failed" for v in stages.values()):
            overall = "failed"
        elif stages.get("extraction") == "not_extractable":
            overall = "done"  # file stored, pipeline complete (nothing to extract)
        elif all(v == "completed" for v in stages.values()):
            overall = "done"
        else:
            overall = "processing"

        return {"file_id": file_id, "status": overall, "stages": stages}

    # ── Admin endpoints ────────────────────────────────────────────────────
    # All routes require Authorization: Bearer <admin_api_key>.
    # The admin key is configured separately from the search key so that
    # search access can be granted without exposing pipeline control.

    @app.get("/admin/status", dependencies=[Depends(verify_admin_key)])
    async def admin_status():
        """Full pipeline status: file counts, sync time, model, DB size, uptime."""
        import importlib.metadata as _imeta
        import os

        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        stats = app.state.metadata_store.get_status_stats()
        sync_state = app.state.metadata_store.get_sync_state()

        try:
            version = _imeta.version("gsift")
        except _imeta.PackageNotFoundError:
            version = "unknown"

        data_dir = ensure_data_dir(profile_name)
        db_path = data_dir / "metadata.db"
        db_size_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2) if db_path.exists() else 0.0

        vector_count = 0
        try:
            vector_count = app.state.searcher.vector_store.collection.count()
        except Exception:
            pass

        uptime = 0
        if app.state._started_at:
            uptime = int((datetime.utcnow() - app.state._started_at).total_seconds())

        last_sync = None
        sync_mode = "incremental"
        if sync_state and sync_state.get("last_sync_time"):
            last_sync = sync_state["last_sync_time"].isoformat()

        return {
            "version": version,
            "profile": profile_name,
            "index": {
                "total_files": stats["files_indexed"],
                "last_sync": last_sync,
                "sync_mode": sync_mode,
            },
            "pipeline": {
                "extracted": stats["files_extracted"],
                "summarized": stats["files_summarized"],
                "embedded": stats["files_embedded"],
                "failed": stats["files_failed"],
            },
            "storage": {
                "db_size_mb": db_size_mb,
                "vector_count": vector_count,
                "model": profile_config.embedding.model if profile_config else "unknown",
            },
            "uptime_seconds": uptime,
        }

    @app.get("/admin/pipeline", dependencies=[Depends(verify_admin_key)])
    async def admin_pipeline():
        """Per-stage status breakdown: extraction, summary, and embedding counts."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        return app.state.metadata_store.get_pipeline_breakdown()

    @app.get("/admin/errors", dependencies=[Depends(verify_admin_key)])
    async def admin_errors():
        """Last 50 failed files with error messages."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        failed = app.state.metadata_store.get_failed_files(limit=50)
        return {"count": len(failed), "errors": failed}

    @app.post("/admin/reindex", dependencies=[Depends(verify_admin_key)])
    async def admin_reindex(background_tasks: BackgroundTasks):
        """Trigger incremental sync in the background; returns job_id to poll."""
        import asyncio
        import sys
        import uuid as _uuid

        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        job_id = str(_uuid.uuid4())
        app.state.metadata_store.create_job(job_id, job_type="reindex")

        _metadata_store = app.state.metadata_store

        async def _run_sync():
            cmds = [
                [sys.executable, "-m", "gsift", "--profile", profile_name, "--cron", "index"],
                [sys.executable, "-m", "gsift", "--profile", profile_name, "--cron", "process"],
                [sys.executable, "-m", "gsift", "--profile", profile_name, "--cron", "embed"],
            ]
            try:
                for cmd in cmds:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                    _, stderr = await proc.communicate()
                    if proc.returncode != 0:
                        raise RuntimeError(stderr.decode().strip() or f"Command failed: {cmd}")
                _metadata_store.update_job(
                    job_id, status="done", finished_at=datetime.utcnow().isoformat()
                )
            except Exception as exc:
                _metadata_store.update_job(
                    job_id,
                    status="error",
                    error=str(exc),
                    finished_at=datetime.utcnow().isoformat(),
                )

        background_tasks.add_task(_run_sync)
        return {"job_id": job_id, "status": "running"}

    @app.get("/admin/jobs/{job_id}", dependencies=[Depends(verify_admin_key)])
    async def admin_job_status(job_id: str):
        """Poll the status of a reindex or upload-processing job."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        job = app.state.metadata_store.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job

    @app.delete("/admin/errors/{file_id}", dependencies=[Depends(verify_admin_key)])
    async def admin_clear_error(file_id: str):
        """Clear error state for a file and re-queue it for processing."""
        if not app.state.metadata_store:
            raise HTTPException(status_code=503, detail="Server not initialized")

        file_data = app.state.metadata_store.get_file(file_id)
        if not file_data:
            raise HTTPException(status_code=404, detail=f"File not found: {file_id}")

        updated = app.state.metadata_store.reset_file_for_requeue(file_id)
        if not updated:
            raise HTTPException(status_code=404, detail=f"No processing status for file: {file_id}")

        return {"file_id": file_id, "status": "re-queued"}

    return app


def _do_search(app, q, limit, offset, folder, include_summary, type_filter):
    """Shared search logic for GET and POST endpoints."""
    from fastapi import HTTPException

    if not app.state.searcher:
        raise HTTPException(status_code=503, detail="Server not initialized")

    if not app.state.user_email:
        raise HTTPException(
            status_code=503,
            detail=(
                "Search unavailable: server started without a user identity. "
                "Set GSIFT_USER_EMAIL env var or run gsift auth login and restart."
            ),
        )

    filters = {}
    if type_filter:
        filters["type"] = type_filter

    try:
        results = app.state.searcher.search(
            query=q,
            user_email=app.state.user_email,
            limit=limit,
            offset=offset,
            folder=folder,
            include_summary=include_summary,
            filters=filters if filters else None,
        )

        return {
            "query": q,
            "count": len(results),
            "results": [
                {
                    "file_id": r.file_id,
                    "name": r.name,
                    "path": r.path,
                    "mime_type": r.mime_type,
                    "web_view_link": r.web_view_link,
                    "score": round(r.score, 4),
                    "created_time": r.created_time.isoformat() if r.created_time else None,
                    "modified_time": r.modified_time.isoformat() if r.modified_time else None,
                    "size_bytes": r.size_bytes,
                    **({"summary": r.summary} if r.summary else {}),
                }
                for r in results
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
