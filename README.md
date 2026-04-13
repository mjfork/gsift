# gsift

**Semantic search for your Google Drive — index once, search with natural language from your terminal or any AI agent.**

[![PyPI version](https://img.shields.io/pypi/v/gsift.svg)](https://pypi.org/project/gsift/)
[![Python versions](https://img.shields.io/pypi/pyversions/gsift.svg)](https://pypi.org/project/gsift/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<!-- TODO: add demo GIF -->

## Quickstart

```bash
pip install gsift[server]

gsift init              # interactive wizard: config, credentials, API key

gsift search "quarterly report"
```

That's it. `gsift init` walks you through OAuth, picks your Drive folders, and drops a ready-to-use `config.yaml`. Run `gsift index && gsift process && gsift embed` once to build the index, then search instantly.

## Features

- **Incremental indexing** — Change-token sync; only fetches what's new
- **Multi-format extraction** — Documents (Docling), audio/video (Whisper), images (vision LLM)
- **LLM summarization** — Automatic summaries via litellm or Claude CLI
- **Vector search** — ChromaDB with sentence-transformers embeddings
- **Permission-aware** — Respects Drive sharing permissions in search results
- **HTTP server** — FastAPI server with Bearer token auth and CORS lockdown
- **Docker-ready** — Multi-stage image; `docker-compose up` works out of the box
- **MCP server** — Expose search as MCP tools for AI agent integration
- **Profile support** — Multiple configurations for different Drive accounts
- **Cron-friendly** — One-line output mode for scheduled syncs

## MCP Setup

gsift exposes a Model Context Protocol (MCP) server so AI agents (Claude Desktop, Cursor, Windsurf, etc.) can search your Drive directly.

**Tools exposed:** `search_documents`, `get_document`, `list_sources`

### Claude Desktop (stdio)

Add to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or `%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "gsift": {
      "command": "gsift",
      "args": ["mcp"],
      "env": {}
    }
  }
}
```

### Claude Desktop (SSE — for remote/Docker installs)

First start the SSE server:

```bash
gsift mcp --transport sse   # listens on localhost:8081
```

Then point Claude Desktop at it:

```json
{
  "mcpServers": {
    "gsift": {
      "type": "sse",
      "url": "http://localhost:8081/sse"
    }
  }
}
```

### Cursor

Add to `~/.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "gsift": {
      "command": "gsift",
      "args": ["mcp"],
      "env": {}
    }
  }
}
```

See [`examples/mcp/`](https://github.com/mjfork/gsift/tree/master/examples/mcp) for Windsurf and additional transport configs.

## API Reference

Interactive docs available at `http://localhost:8080/docs` when the server is running.

Full HTTP API: see [`docs/`](https://github.com/mjfork/gsift/tree/master/docs) or [Server API](#server-api) below.

## Contributing

1. Fork and clone the repo
2. `pip install -e ".[dev]"`
3. `pytest` to run tests; `ruff check src/` and `mypy src/` to lint
4. Open a PR — please include tests for new behaviour

---

## Full Reference

### Installation

```bash
pip install gsift

# Optional extras
pip install gsift[ocr]      # EasyOCR for scanned documents
pip install gsift[raw]      # RAW photo format support
pip install gsift[server]   # FastAPI HTTP server
pip install gsift[mcp]      # MCP server for AI agent integration
pip install gsift[client]   # httpx client library
```

### Configuration

Config file: `~/.config/gsift/config.yaml`  
(or the path in `GSIFT_CONFIG_FILE` — useful for Docker volume mounts)

```yaml
require_profile: false
default_profile: default

profiles:
  default:
    # Authentication (choose one)
    service_account: ~/.config/gsift/service-account.json   # shared drives
    oauth_client_secret: ~/.config/gsift/client_secret.json # personal Drive

    index:
      paths:
        - path: "root"                    # My Drive root
        - path: "1ABC123..."              # Folder ID
        - path: "https://drive.google.com/drive/folders/1ABC..."
          label: "Shared Projects"

    llm:
      provider: litellm
      model: claude-sonnet-4-20250514
      temperature: 0.3

    embedding:
      model: sentence-transformers/all-MiniLM-L6-v2
      batch_size: 32
      device: null   # auto-detect: cuda / mps / cpu

    media:
      enabled: true
      whisper_model: base
      max_video_duration: 3600
      vision:
        provider: litellm
        model: claude-sonnet-4-20250514

    server:
      api_key: "your-api-key-here"
      admin_api_key: "your-admin-key"
      host: "127.0.0.1"
      cors_origins:
        - "http://localhost"
        - "http://127.0.0.1"
```

#### Environment Variables

| Variable | Maps to | Notes |
|----------|---------|-------|
| `GSIFT_API_KEY` | `server.api_key` | Required for authenticated deployments |
| `GSIFT_ADMIN_API_KEY` | `server.admin_api_key` | Required for admin endpoints |
| `GSIFT_CONFIG_FILE` | config file path | Default: `~/.config/gsift/config.yaml` |
| `GSIFT_DATA_DIR` | data directory base | Default: `~/.local/share/gsift` |
| `GSIFT_CORS_ORIGINS` | `server.cors_origins` | Comma-separated list |
| `GSIFT_EMBEDDING_MODEL` | `embedding.model` | Override model without editing config |

#### API Key Setup

```bash
gsift auth generate-api-key     # generate and write to config.yaml
gsift serve --generate-key      # generate, save, and exit (useful in bootstrap scripts)
gsift serve --require-api-key   # hard fail on startup if no key configured
```

### Commands

#### Setup

```bash
gsift init                      # interactive wizard (recommended for new users)
```

#### Indexing

```bash
gsift index                     # incremental sync (change token)
gsift index --full              # full re-index from scratch
gsift index --dry-run           # preview changes without modifying
gsift index --resume            # resume interrupted full crawl
```

#### Processing

```bash
gsift process                   # extract text from pending files
gsift process --retry-failed    # retry previously failed extractions
```

#### Embedding

```bash
gsift embed                     # generate embeddings for processed files
gsift embed --retry-failed      # retry previously failed embeddings
```

#### Search

```bash
gsift search "query"
gsift search "query" --limit 50
gsift search "query" --folder "/Projects"
gsift search "query" --type pdf
gsift search "query" --summary
gsift search "query" --json
```

#### Authentication

```bash
gsift auth                          # show current auth status
gsift auth login                    # OAuth for search (opens browser)
gsift auth login --copy-url         # OAuth for search (headless / SSH)
gsift auth login-index              # OAuth for indexing (opens browser)
gsift auth login-index --copy-url   # OAuth for indexing (headless / SSH)
gsift auth generate-api-key         # generate and save a server API key
gsift auth logout                   # remove stored credentials
```

#### Server

```bash
gsift serve                         # start HTTP server on localhost:8080
gsift serve --port 9000             # custom port
gsift serve --require-api-key       # hard fail if no API key configured
gsift serve --generate-key          # generate a new API key, save, and exit
gsift serve --json-logs             # structured JSON log output
gsift serve --install               # install as systemd user service
gsift serve --uninstall             # remove systemd service
gsift serve --status                # show service status
```

#### MCP Server

```bash
gsift mcp                           # stdio (for Claude Desktop)
gsift mcp --transport sse           # SSE on localhost:8081
gsift mcp -t sse --port 9000        # SSE on custom port
```

#### Status & Info

```bash
gsift status                        # index statistics
gsift doctor                        # health check
gsift info <file_id>                # details for specific file
gsift list                          # list indexed files
gsift list --folder "/path"         # list files in folder
```

#### Global Flags

```bash
gsift --profile work ...            # use specific profile
gsift --json ...                    # JSON output
gsift --verbose ...                 # debug logging
gsift --cron ...                    # cron mode (one-line output)
gsift --remote http://... ...       # use remote server
gsift --version                     # show version
```

### Docker Quick Start

```bash
mkdir config
cp ~/Downloads/client_secret.json config/

cat > config/config.yaml <<'EOF'
default_profile: default
profiles:
  default:
    oauth_client_secret: /config/client_secret.json
    index:
      paths:
        - path: "root"
EOF

cp .env.example .env
# Edit .env: set GSIFT_API_KEY and GSIFT_ADMIN_API_KEY

docker compose build
docker compose up -d

docker compose exec gsift gsift auth login --copy-url
docker compose exec gsift gsift auth login-index --copy-url

docker compose exec gsift gsift index
docker compose exec gsift gsift process
docker compose exec gsift gsift embed
```

### Server API

Interactive docs at `http://localhost:8080/docs`.

All endpoints (except `/health`) require a Bearer token:

```bash
curl -H "Authorization: Bearer $GSIFT_API_KEY" http://localhost:8080/search?q=budget
```

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/health` | none | `{"status":"ok"}` or `{"status":"degraded","error":"..."}` |
| `GET` | `/search` | api_key | Search by natural language query |
| `POST` | `/search` | api_key | Search with JSON body |
| `GET` | `/documents/{file_id}` | api_key | Metadata and summary for a file |
| `GET` | `/documents/{file_id}/status` | api_key | Poll upload processing status |
| `GET` | `/sources` | api_key | List indexed sources with counts |
| `GET` | `/stats` | api_key | Full index statistics |
| `POST` | `/upload` | api_key | Upload a file for indexing (returns 202) |
| `GET` | `/admin/status` | admin_api_key | Full pipeline status |
| `GET` | `/admin/pipeline` | admin_api_key | Per-stage file counts |
| `GET` | `/admin/errors` | admin_api_key | Last 50 failed files |
| `POST` | `/admin/reindex` | admin_api_key | Trigger incremental sync (background) |
| `GET` | `/admin/jobs/{job_id}` | admin_api_key | Poll a background job |
| `DELETE` | `/admin/errors/{file_id}` | admin_api_key | Re-queue a failed file |

#### Search Parameters

```
GET /search?q=query&limit=25&offset=0&folder=/path&type=pdf&include_summary=true
```

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `q` | string | required | Search query |
| `limit` | int | 25 | Max results (1–100) |
| `offset` | int | 0 | Skip N results |
| `folder` | string | — | Limit to folder path |
| `type` | string | — | Filter by MIME type / extension |
| `include_summary` | bool | false | Include LLM summaries |

### Scheduled Sync

```bash
# Add to crontab — every 15 minutes
*/15 * * * * /path/to/gsift --cron index && /path/to/gsift --cron process && /path/to/gsift --cron embed >> ~/.local/share/gsift/cron.log 2>&1
```

`--cron` produces one-line summaries without progress bars.

### Data Locations

```
~/.config/gsift/
├── config.yaml
├── client_secret.json
└── service-account.json

~/.local/share/gsift/<profile>/
├── metadata.db
├── chroma/
├── uploads/
├── oauth_token.json
└── oauth_drive_token.json
```

### Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Google    │────▶│    Index    │────▶│   Process   │────▶│    Embed    │
│    Drive    │     │  (crawl)    │     │  (extract)  │     │  (vectors)  │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                   │                   │
                           ▼                   ▼                   ▼
                    ┌─────────────────────────────────────────────────────┐
                    │                    metadata.db                       │
                    │  files, extracted_text, summaries, permissions,      │
                    │  processing_status, jobs                             │
                    └─────────────────────────────────────────────────────┘
                                              │
                    ┌─────────────────────────┴─────────────────────────┐
                    │                     chroma/                        │
                    │              vector embeddings                     │
                    └───────────────────────────────────────────────────┘
                                              │
                                              ▼
                                      ┌─────────────┐
                                      │   Search    │
                                      │  (query)    │
                                      └─────────────┘
```

1. **Index** — Crawls Drive, stores file metadata in SQLite
2. **Process** — Downloads files, extracts text (Docling for docs, Whisper for audio/video, vision LLM for images), generates summaries
3. **Embed** — Creates vector embeddings with sentence-transformers, stores in ChromaDB
4. **Search** — Encodes query, finds similar vectors, filters by permissions, returns results

#### Supported File Types

| Category | Types |
|----------|-------|
| Documents | Google Docs, PDF, DOCX, PPTX, TXT, MD, HTML |
| Spreadsheets | Google Sheets, XLSX, CSV |
| Images | JPEG, PNG, GIF, WebP, HEIC, RAW (with `[raw]` extra) |
| Audio | MP3, WAV, M4A, OGG, FLAC |
| Video | MP4, MOV, AVI, MKV, WebM |

## License

MIT
