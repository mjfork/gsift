# MCP Configuration Examples

These configuration snippets add gsift as an MCP tool in AI coding assistants and Claude Desktop.

## Prerequisites

```bash
pip install gsift[mcp]
gsift init          # first-time setup
gsift index         # build the Drive index
gsift process
gsift embed
```

## Claude Desktop

**Config file location:**
- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

### stdio transport (recommended — no extra server needed)

Copy `claude_desktop_config.json` into place, or merge it with your existing config:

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

Restart Claude Desktop. You should see gsift tools available in the tools panel.

### SSE transport (for remote/Docker deployments)

Start the MCP SSE server first:

```bash
gsift mcp --transport sse --port 8081
```

Then use `claude_desktop_config_sse.json`:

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

## Cursor

**Config file location:** `~/.cursor/mcp.json`

Copy `cursor_mcp.json` to `~/.cursor/mcp.json`. Cursor will auto-detect the MCP server on next launch.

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

## Windsurf

**Config file location:** `~/.codeium/windsurf/mcp_config.json`

Copy `windsurf_mcp.json` to `~/.codeium/windsurf/mcp_config.json`.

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

## Available Tools

Once connected, the AI assistant has access to four tools:

| Tool | Description |
|------|-------------|
| `search_documents` | Semantic search across indexed Drive files |
| `get_document` | Fetch full metadata and summary by file ID |
| `list_sources` | Index statistics (files indexed, embedded, pending) |
| `get_pipeline_status` | Full pipeline health check |

## Multi-Profile Setup

If you use multiple gsift profiles (e.g., personal and work Drive accounts):

```json
{
  "mcpServers": {
    "gsift-personal": {
      "command": "gsift",
      "args": ["--profile", "personal", "mcp"],
      "env": {}
    },
    "gsift-work": {
      "command": "gsift",
      "args": ["--profile", "work", "mcp"],
      "env": {}
    }
  }
}
```
