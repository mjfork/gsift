# gsift

Semantic search for Google Drive. Index your Drive files, extract text, generate embeddings, and search with natural language.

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

## Quick Start (interactive)

```bash
pip install gsift[server]

# Interactive wizard: sets up config.yaml, copies credentials, generates API key
gsift init

# Authenticate with Google
gsift auth login          # OAuth for search (user identity)
gsift auth login-index    # OAuth for Drive indexing

# Build index
gsift index               # Crawl Drive
gsift process             # Extract text
gsift embed               # Generate embeddings

# Search locally
gsift search "quarterly report"

# Start HTTP server (requires API key)
gsift serve
```

> **Headless / SSH?** Use `--copy-url` to authenticate without a browser:
> ```bash
> gsift auth login --copy-url       # prints URL, paste full callback URL back
> gsift auth login-index --copy-url
> ```

## Examples

Ready-to-run examples are in the [`examples/`](examples/) directory:

| Example | Description |
|---------|-------------|
| [`examples/mcp/`](examples/mcp/) | MCP config snippets for Claude Desktop, Cursor, and Windsurf |
| [`examples/python_sdk/`](examples/python_sdk/) | Query the HTTP API directly from Python |
| [`examples/agent_integration/`](examples/agent_integration/) | Claude and OpenAI agents with gsift as a tool |

## Docker Quick Start

```bash
# 1. Copy your client_secret.json to ./config/
mkdir config
cp ~/Downloads/client_secret.json config/

# 2. Create a minimal config.yaml
cat > config/config.yaml <<'EOF'
default_profile: default
profiles:
  default:
    oauth_client_secret: /config/client_secret.json
    index:
      paths:
        - path: "root"
EOF

# 3. Set secrets
cp .env.example .env
# Edit .env: set GSIFT_API_KEY and GSIFT_ADMIN_API_KEY

# 4. Build and start
docker compose build
docker compose up -d

# 5. Authenticate (headless — container has no browser)
docker compose exec gsift gsift auth login --copy-url
docker compose exec gsift gsift auth login-index --copy-url

# 6. Build index
docker compose exec gsift gsift index
docker compose exec gsift gsift process
docker compose exec gsift gsift embed
```

## Installation

```bash
pip install gsift

# Optional extras
pip install gsift[ocr]      # EasyOCR for scanned documents
pip install gsift[raw]      # RAW photo format support
pip install gsift[server]   # FastAPI server
pip install gsift[mcp]      # MCP server for AI agent integration
pip install gsift[client]   # httpx client library
```

## Configuration

Config file: `~/.config/gsift/config.yaml`  
(or the path in `GSIFT_CONFIG_FILE` — useful for Docker volume mounts)

```yaml
# Require explicit --profile flag (default: false)
require_profile: false

# Default profile when --profile not specified
default_profile: default

profiles:
  default:
    # Authentication (choose one)
    service_account: ~/.config/gsift/service-account.json  # For shared drives
    oauth_client_secret: ~/.config/gsift/client_secret.json  # For personal Drive

    # Folders to index
    index:
      paths:
        - path: "root"                    # My Drive root
        - path: "1ABC123..."              # Folder ID
        - path: "https://drive.google.com/drive/folders/1ABC..."
          label: "Shared Projects"        # Optional label

    # LLM for summarization
    llm:
      provider: litellm                   # or "claude-cli"
      model: claude-sonnet-4-20250514
      temperature: 0.3

    # Embedding model
    embedding:
      model: sentence-transformers/all-MiniLM-L6-v2
      batch_size: 32                      # 32 for GPU, 8-16 for CPU
      device: null                        # null = auto-detect (cuda/mps/cpu)

    # Media processing
    media:
      enabled: true
      whisper_model: base                 # tiny/base/small/medium/large/turbo
      max_video_duration: 3600            # seconds
      vision:
        provider: litellm
        model: claude-sonnet-4-20250514

    # Server
    server:
      api_key: "your-api-key-here"        # Bearer token for /search and other routes
      admin_api_key: "your-admin-key"     # Bearer token for /admin/* routes
      host: "127.0.0.1"                   # Bind address (0.0.0.0 = all interfaces)
      cors_origins:
        - "http://localhost"
        - "http://127.0.0.1"
```

### Environment Variables

All secrets can be injected without writing them to `config.yaml`:

| Variable | Maps to | Notes |
|----------|---------|-------|
| `GSIFT_API_KEY` | `server.api_key` | Required for authenticated deployments |
| `GSIFT_ADMIN_API_KEY` | `server.admin_api_key` | Required for admin endpoints |
| `GSIFT_CONFIG_FILE` | config file path | Default: `~/.config/gsift/config.yaml` |
| `GSIFT_DATA_DIR` | data directory base | Default: `~/.local/share/gsift` |
| `GSIFT_CORS_ORIGINS` | `server.cors_origins` | Comma-separated list |
| `GSIFT_EMBEDDING_MODEL` | `embedding.model` | Override model without editing config |

### API Key Setup

```bash
# Generate a key and write it to config.yaml automatically
gsift auth generate-api-key

# Or via serve command (generates key then exits — useful in bootstrap scripts)
gsift serve --generate-key

# Require an API key at startup (hard fails if none configured — for production)
gsift serve --require-api-key
```

## Commands

### Setup

```bash
gsift init                          # Interactive wizard (recommended for new users)
```

### Indexing

```bash
gsift index                         # Incremental sync (uses change token)
gsift index --full                  # Full re-index from scratch
gsift index --dry-run               # Preview changes without modifying
gsift index --resume                # Resume interrupted full crawl
```

### Processing

```bash
gsift process                       # Extract text from pending files
gsift process --retry-failed        # Retry previously failed extractions
```

### Embedding

```bash
gsift embed                         # Generate embeddings for processed files
gsift embed --retry-failed          # Retry previously failed embeddings
```

### Search

```bash
gsift search "query"                        # Basic search
gsift search "query" --limit 50             # More results
gsift search "query" --folder "/Projects"   # Limit to folder
gsift search "query" --type pdf             # Filter by type
gsift search "query" --summary              # Include summaries
gsift search "query" --json                 # JSON output
```

### Authentication

```bash
gsift auth                          # Show current auth status
gsift auth login                    # OAuth for search (opens browser)
gsift auth login --copy-url         # OAuth for search (headless / SSH)
gsift auth login-index              # OAuth for indexing (opens browser)
gsift auth login-index --copy-url   # OAuth for indexing (headless / SSH)
gsift auth generate-api-key         # Generate and save a server API key
gsift auth logout                   # Remove stored credentials
```

### Server

```bash
gsift serve                         # Start HTTP server on localhost:8080
gsift serve --port 9000             # Custom port
gsift serve --require-api-key       # Hard fail if no API key configured
gsift serve --generate-key          # Generate a new API key, save, and exit
gsift serve --json-logs             # Structured JSON log output
gsift serve --install               # Install as systemd user service
gsift serve --uninstall             # Remove systemd service
gsift serve --status                # Show service status
```

### MCP Server

```bash
gsift mcp                           # Start MCP stdio server (for Claude Desktop)
gsift mcp --transport sse           # SSE transport on localhost:8081
gsift mcp -t sse --port 9000        # SSE on custom port
```

Add to `claude_desktop_config.json`:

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

The MCP server exposes: `search_documents`, `get_document`, `list_sources`.

### Status & Info

```bash
gsift status                        # Index statistics
gsift doctor                        # Health check
gsift info <file_id>                # Details for specific file
gsift list                          # List indexed files
gsift list --folder "/path"         # List files in folder
```

### Global Flags

```bash
gsift --profile work ...            # Use specific profile
gsift --json ...                    # JSON output
gsift --verbose ...                 # Debug logging
gsift --cron ...                    # Cron mode (one-line output)
gsift --remote http://... ...       # Use remote server
gsift --version                     # Show version
```

## Server API

Interactive API documentation is available at `http://localhost:8080/docs` when the server is running.

### Authentication

All endpoints (except `/health`) require a Bearer token:

```bash
curl -H "Authorization: Bearer $GSIFT_API_KEY" http://localhost:8080/search?q=budget
```

### Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/health` | none | Health check; `{"status":"ok"}` or `{"status":"degraded","error":"..."}` |
| `GET` | `/search` | api_key | Search files by natural language query |
| `POST` | `/search` | api_key | Search with JSON body |
| `GET` | `/documents/{file_id}` | api_key | Get metadata and summary for a file |
| `GET` | `/documents/{file_id}/status` | api_key | Poll upload processing status |
| `GET` | `/sources` | api_key | List indexed sources with counts |
| `GET` | `/stats` | api_key | Full index statistics |
| `POST` | `/upload` | api_key | Upload a file for indexing (returns 202 immediately) |
| `GET` | `/admin/status` | admin_api_key | Full pipeline status with uptime, DB size, model |
| `GET` | `/admin/pipeline` | admin_api_key | Per-stage file counts |
| `GET` | `/admin/errors` | admin_api_key | Last 50 failed files with error messages |
| `POST` | `/admin/reindex` | admin_api_key | Trigger incremental sync (background job) |
| `GET` | `/admin/jobs/{job_id}` | admin_api_key | Poll a background job |
| `DELETE` | `/admin/errors/{file_id}` | admin_api_key | Re-queue a failed file |

### Search Parameters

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
| `include_summary` | bool | false | Include LLM summaries in results |

### Examples

```bash
# Search
curl -H "Authorization: Bearer $GSIFT_API_KEY" \
  "http://localhost:8080/search?q=budget+report&limit=10"

# Admin: check pipeline status
curl -H "Authorization: Bearer $GSIFT_ADMIN_API_KEY" \
  http://localhost:8080/admin/status

# Admin: trigger reindex and poll result
JOB=$(curl -s -X POST -H "Authorization: Bearer $GSIFT_ADMIN_API_KEY" \
  http://localhost:8080/admin/reindex | jq -r .job_id)
curl -H "Authorization: Bearer $GSIFT_ADMIN_API_KEY" \
  "http://localhost:8080/admin/jobs/$JOB"

# Upload a file (processing is async; poll /documents/{id}/status)
FILE_ID=$(curl -s -X POST -H "Authorization: Bearer $GSIFT_API_KEY" \
  -F "file=@report.pdf" http://localhost:8080/upload | jq -r .file_id)
curl -H "Authorization: Bearer $GSIFT_API_KEY" \
  "http://localhost:8080/documents/$FILE_ID/status"
```

## Remote Client

After installing with the curl installer:

```bash
# Set server URL
export GSIFT_SERVER="http://localhost:8080"
export GSIFT_API_KEY="your-api-key-here"

# Search
gsift-client "quarterly report"
gsearch "budget"  # Alias

# With options
gsift-client --folder "/Finance" --type pdf "contracts"
gsift-client --json "invoices" | jq '.results[].name'
```

## Data Locations

```
~/.config/gsift/
├── config.yaml              # Configuration
├── client_secret.json       # OAuth client credentials
└── service-account.json     # Service account (if used)

~/.local/share/gsift/<profile>/
├── metadata.db              # SQLite file index + job history
├── chroma/                  # Vector embeddings
├── uploads/                 # Files uploaded via /upload
├── oauth_token.json         # OAuth token for search identity
└── oauth_drive_token.json   # OAuth token for Drive indexing
```

## Scheduled Sync

Add to crontab for automatic updates:

```bash
# Every 15 minutes
*/15 * * * * /path/to/gsift --cron index && /path/to/gsift --cron process && /path/to/gsift --cron embed >> ~/.local/share/gsift/cron.log 2>&1
```

The `--cron` flag produces one-line summaries without progress bars.

## Architecture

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

### Pipeline

1. **Index** — Crawls Drive, stores file metadata in SQLite
2. **Process** — Downloads files, extracts text (Docling for docs, Whisper for audio/video, vision LLM for images), generates summaries
3. **Embed** — Creates vector embeddings with sentence-transformers, stores in ChromaDB
4. **Search** — Encodes query, finds similar vectors, filters by permissions, returns results

### Supported File Types

| Category | Types |
|----------|-------|
| Documents | Google Docs, PDF, DOCX, PPTX, TXT, MD, HTML |
| Spreadsheets | Google Sheets, XLSX, CSV |
| Images | JPEG, PNG, GIF, WebP, HEIC, RAW (with `[raw]` extra) |
| Audio | MP3, WAV, M4A, OGG, FLAC |
| Video | MP4, MOV, AVI, MKV, WebM |

## Development

```bash
git clone https://github.com/mjfork/gsift.git
cd gsift
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check src/
mypy src/
```

## License

MIT
