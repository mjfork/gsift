# Changelog

All notable changes to gsift are documented here.

## Phase 3 — Launch Readiness & First Users

### SIF-36 — Embedding Pre-warm & Graceful Shutdown
- **Embedding pre-warm**: `startup()` eagerly loads the SentenceTransformer model
  so the first query doesn't pay the cold-load penalty; failure is non-fatal
- **Graceful shutdown**: `timeout_graceful_shutdown=8` on both `uvicorn.run()`
  calls ensures in-flight requests drain before the process exits
- **Shutdown handler**: logs a clean "shutting down" message on SIGTERM

### M3.5 — Documentation
- Rewrote README: Docker quickstart, API key setup, MCP setup, full admin
  endpoint table, env var reference table, `gsift init` / `--copy-url` tips
- Created `CHANGELOG.md`

### M3.4 — Reliability & Graceful Degradation
- **Graceful startup**: `startup()` no longer crashes uvicorn when the index
  DB is missing; sets `app.state.init_error` and serves HTTP 503 instead of
  an unformatted traceback
- **Persistent job store**: background jobs (reindex, upload) now persist in a
  `jobs` SQLite table in `metadata.db`; survive server restarts
- **Async upload**: `/upload` returns 202 immediately and runs
  extraction → summarization → embedding in a `BackgroundTask`
- **Upload status polling**: new `GET /documents/{file_id}/status` endpoint

### M3.3 — Onboarding Flow
- **`gsift init`** wizard: interactive prompts for auth method, credential path,
  Drive folder, API key; writes `config.yaml` in one step
- **`--copy-url` flag**: headless OAuth for `auth login` and `auth login-index`;
  prints auth URL, accepts full callback URL, extracts `code` automatically
- **API key generation**: `gsift auth generate-api-key` and `gsift serve
  --generate-key` generate a 256-bit hex key and write it to config
- **First-run hint**: if `config.yaml` is missing, a one-line hint to run
  `gsift init` is printed to stderr

### M3.2 — Security Hardening
- Loud warnings when `api_key` or `admin_api_key` is not configured
- `gsift serve --require-api-key`: hard fail if no key is set
- Default `cors_origins` changed from `["*"]` to `["http://localhost",
  "http://127.0.0.1"]`
- Admin endpoints (`/admin/*`) require a separate `admin_api_key`
- Profile name validated against `[a-zA-Z0-9_-]+` before subprocess use
- Upload filenames sanitised with `re.sub` to strip non-safe characters
- `GSIFT_API_KEY` and `GSIFT_ADMIN_API_KEY` env vars supported
- JSON structured logging with `--json-logs` flag on `gsift serve`
- Structured logging helper (`gsift.core.log_config`) for uvicorn

### M3.1 — Docker Packaging
- Multi-stage `Dockerfile` (builder → runtime): installs `gsift[server,mcp]`
  into `/opt/venv`; runtime image copies venv, declares `VOLUME [/data
  /config]`, defaults `CMD ["serve", "--require-api-key"]`
- `STOPSIGNAL SIGTERM` for clean `docker stop` shutdown
- `docker-compose.yml` with `./config:/config:ro`, named volume
  `gsift-data:/data`, 30 s healthcheck, `restart: unless-stopped`
- `.env.example` documents all six env vars
- New env vars: `GSIFT_CONFIG_FILE`, `GSIFT_DATA_DIR`, `GSIFT_CORS_ORIGINS`

---

## Phase 2 — Production Pipeline

### M2.5 — Admin API
- `GET /admin/status`: pipeline summary, uptime, DB size, vector count
- `GET /admin/pipeline`: per-stage file counts
- `GET /admin/errors`: last 50 failed files
- `POST /admin/reindex`: background incremental sync trigger
- `GET /admin/jobs/{job_id}`: poll reindex status
- `DELETE /admin/errors/{file_id}`: re-queue a failed file

### M2.4 — Permission Refresh
- Periodic ACL refresh via `gsift.crawler.perm_refresh`
- Configurable `permission_refresh_interval_hours` and batch size
- Runs automatically during `gsift index`

### M2.3 — Google Drive Shortcut Resolution
- `DriveIndexer` resolves shortcuts (`application/vnd.google-apps.shortcut`)
  to their targets during BFS traversal

### M2.2 — Hybrid Search
- BM25 sparse index alongside ChromaDB dense embeddings
- Reciprocal Rank Fusion combines scores; no `alpha` to tune

### M2.1 — Server Mode
- FastAPI server with Bearer token auth, CORS middleware
- Systemd service install/uninstall via `gsift serve --install`
- Remote search via `--remote` flag and `gsift-client` bash script

---

## Phase 1 — Core Pipeline

### M1.3 — Search
- Semantic search with permission-aware filtering
- Folder and MIME-type filters

### M1.2 — Extraction & Embedding
- Docling for Office/PDF documents
- Whisper for audio/video transcription
- Vision LLM for image descriptions
- Sentence-transformers embeddings in ChromaDB

### M1.1 — Indexing
- Google Drive BFS crawler with change-token incremental sync
- Checkpoint/resume for large crawls
- Service account and OAuth authentication modes
- SQLite metadata store with permission tracking
