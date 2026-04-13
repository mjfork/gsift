# Changelog

All notable changes to gsift are documented here.

## [0.2.0] - 2026-04-13

### Features
- **Multi-format extraction**: audio/video transcription via Whisper, image descriptions via vision LLM, Office/PDF via Docling
- **LLM summarization**: per-chunk summarization via LiteLLM for improved semantic recall
- **HTTP server** (`gsift serve`): FastAPI with Bearer token auth, CORS, admin API, background jobs, async upload, upload status polling
- **MCP server**: semantic search, document retrieval, and sources tools for AI assistant integration
- **Docker support**: multi-stage Dockerfile, docker-compose with named volumes, healthcheck, SIGTERM-safe shutdown
- **Profile support**: multi-profile config with per-profile Google Drive credentials and embedding settings
- **Hybrid search**: BM25 sparse index + ChromaDB dense embeddings fused via Reciprocal Rank Fusion
- **Cron mode** (`--cron`): timestamped one-liner output for scheduled sync jobs
- **Onboarding wizard** (`gsift init`): interactive setup for auth, credentials, folder, and API key
- **Security hardening**: API key enforcement, CORS lockdown, admin key separation, input sanitisation
- **Embedding pre-warm**: SentenceTransformer model loaded on startup to eliminate cold-query latency
- **Graceful shutdown**: `timeout_graceful_shutdown=8` ensures in-flight requests drain on SIGTERM

### Bug Fixes
- Auto-create default profile when env vars are set but no profiles exist ([SIF-32](https://github.com/mjfork/gsift/issues))
- Embedding pre-warm failure is non-fatal; server continues serving requests ([SIF-33](https://github.com/mjfork/gsift/issues))
- Graceful OAuth degradation in `gsift serve` when credentials are unavailable
- `GSIFT_USER_EMAIL` env var bypass for headless server deployments
- Terminal upload status for `not_extractable` files in status polling endpoint

### Infrastructure
- GitHub Actions CI: test matrix on Python 3.11/3.12 with coverage gate
- GitHub Actions PyPI publish: triggers on `v*` tags via `pypa/gh-action-pypi-publish`
- GitHub Actions Docker build: validates image on every push to master and on version tags

---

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
