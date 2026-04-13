# Python SDK Example

Query the gsift HTTP API directly from Python — no MCP required.

## Setup

```bash
pip install gsift[server,client]

# Start the server
export GSIFT_API_KEY="your-api-key-here"
gsift serve

# In another terminal
export GSIFT_API_KEY="your-api-key-here"
python search_example.py
```

## What it demonstrates

- `search()` — natural language search with optional folder scoping and summaries
- `get_document()` — fetch full metadata for a specific file by Drive ID
- `list_sources()` — list indexed Drive folders with document counts
- `get_stats()` — index-wide counts for monitoring

## Remote server

Point at a remote or Docker-deployed gsift instance:

```bash
export GSIFT_SERVER="https://gsift.yourcompany.com"
export GSIFT_API_KEY="your-api-key-here"
python search_example.py
```

## API reference

Full API docs are at `http://localhost:8080/docs` when the server is running.
