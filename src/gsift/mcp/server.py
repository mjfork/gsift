"""MCP server exposing gsift search as tools for AI agents.

Supports stdio transport (Claude Desktop) and SSE transport (remote).
"""

from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.types import TextContent, Tool

from gsift.core import load_config
from gsift.core.config import ensure_data_dir
from gsift.embedding import EmbeddingService
from gsift.search import Searcher
from gsift.storage.metadata import SQLiteMetadataStore
from gsift.storage.vectors import ChromaVectorStore

SEARCH_DOCUMENTS_TOOL = Tool(
    name="search_documents",
    description=(
        "Search indexed Google Drive documents using semantic search. "
        "Returns ranked results with file metadata, relevance scores, and optional summaries."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural language search query. Supports inline filters like type:pdf, folder:Finance.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results (1-50, default 10).",
                "default": 10,
                "minimum": 1,
                "maximum": 50,
            },
            "folder": {
                "type": "string",
                "description": "Filter results to a specific folder path prefix.",
            },
            "include_summary": {
                "type": "boolean",
                "description": "Include LLM-generated summaries in results.",
                "default": False,
            },
        },
        "required": ["query"],
    },
)

GET_DOCUMENT_TOOL = Tool(
    name="get_document",
    description=(
        "Get full metadata and summary for a specific document by its Google Drive file ID."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "file_id": {
                "type": "string",
                "description": "Google Drive file ID.",
            },
        },
        "required": ["file_id"],
    },
)

LIST_SOURCES_TOOL = Tool(
    name="list_sources",
    description=(
        "List indexed sources with statistics. "
        "Shows how many documents are indexed, embedded, and any processing errors."
    ),
    inputSchema={
        "type": "object",
        "properties": {},
    },
)

GET_PIPELINE_STATUS_TOOL = Tool(
    name="get_pipeline_status",
    description=(
        "Get full pipeline status including per-stage processing counts (extraction, "
        "summarization, embedding), failure counts by stage, last sync time, "
        "database size, and vector count. Use this to monitor the health of the "
        "gsift indexing pipeline."
    ),
    inputSchema={
        "type": "object",
        "properties": {},
    },
)


def create_mcp_server(
    profile_name: str = "default",
    user_email: str | None = None,
) -> Server:
    config = load_config()
    profile_config = config.profiles.get(profile_name)
    if not profile_config:
        raise RuntimeError(f"Profile '{profile_name}' not found in config")

    data_dir = ensure_data_dir(profile_name)
    db_path = data_dir / "metadata.db"
    if not db_path.exists():
        raise RuntimeError(f"No index found at {db_path}. Run 'gsift index' first.")

    metadata_store = SQLiteMetadataStore(db_path)
    vector_store = ChromaVectorStore(data_dir)
    vector_store.initialize()
    embedding_service = EmbeddingService(profile_config.embedding)

    searcher = Searcher(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )

    server = Server("gsift")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [SEARCH_DOCUMENTS_TOOL, GET_DOCUMENT_TOOL, LIST_SOURCES_TOOL, GET_PIPELINE_STATUS_TOOL]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        if name == "search_documents":
            return _handle_search(searcher, user_email, arguments)
        elif name == "get_document":
            return _handle_get_document(metadata_store, arguments)
        elif name == "list_sources":
            return _handle_list_sources(metadata_store)
        elif name == "get_pipeline_status":
            return _handle_get_pipeline_status(metadata_store, data_dir)
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    return server


def _handle_search(
    searcher: Searcher,
    user_email: str | None,
    arguments: dict[str, Any],
) -> list[TextContent]:
    import json

    query = arguments.get("query", "")
    if not query:
        return [TextContent(type="text", text="Error: query is required")]

    limit = min(max(arguments.get("limit", 10), 1), 50)
    folder = arguments.get("folder")
    include_summary = arguments.get("include_summary", False)

    effective_email = user_email or "anonymous@local"

    results = searcher.search(
        query=query,
        user_email=effective_email,
        limit=limit,
        folder=folder,
        include_summary=include_summary,
    )

    if not results:
        return [TextContent(type="text", text=f"No results found for: {query}")]

    output = []
    for r in results:
        entry: dict[str, Any] = {
            "file_id": r.file_id,
            "name": r.name,
            "path": r.path,
            "mime_type": r.mime_type,
            "score": round(r.score, 4),
        }
        if r.web_view_link:
            entry["web_view_link"] = r.web_view_link
        if r.size_bytes is not None:
            entry["size_bytes"] = r.size_bytes
        if r.modified_time:
            entry["modified_time"] = r.modified_time.isoformat()
        if include_summary and r.summary:
            entry["summary"] = r.summary
        output.append(entry)

    return [TextContent(
        type="text",
        text=json.dumps({"count": len(output), "results": output}, indent=2),
    )]


def _handle_get_document(
    metadata_store: SQLiteMetadataStore,
    arguments: dict[str, Any],
) -> list[TextContent]:
    import json

    file_id = arguments.get("file_id", "")
    if not file_id:
        return [TextContent(type="text", text="Error: file_id is required")]

    file_data = metadata_store.get_file_with_permissions(file_id)
    if not file_data:
        return [TextContent(type="text", text=f"Document not found: {file_id}")]

    doc: dict[str, Any] = {
        "file_id": file_data["file_id"],
        "name": file_data["name"],
        "path": file_data["path"],
        "mime_type": file_data["mime_type"],
    }
    if file_data.get("web_view_link"):
        doc["web_view_link"] = file_data["web_view_link"]
    if file_data.get("size_bytes") is not None:
        doc["size_bytes"] = file_data["size_bytes"]
    if file_data.get("created_time"):
        doc["created_time"] = file_data["created_time"].isoformat()
    if file_data.get("modified_time"):
        doc["modified_time"] = file_data["modified_time"].isoformat()
    if file_data.get("summary"):
        doc["summary"] = file_data["summary"]

    return [TextContent(type="text", text=json.dumps(doc, indent=2))]


def _handle_list_sources(
    metadata_store: SQLiteMetadataStore,
) -> list[TextContent]:
    import json

    stats = metadata_store.get_status_stats()

    output = {
        "files_indexed": stats["files_indexed"],
        "files_embedded": stats["files_embedded"],
        "files_summarized": stats["files_summarized"],
        "files_pending": stats["files_pending"],
        "files_failed": stats["files_failed"],
        "last_crawl_time": stats["last_crawl_time"],
        "last_process_time": stats["last_process_time"],
    }

    return [TextContent(type="text", text=json.dumps(output, indent=2))]


def _handle_get_pipeline_status(
    metadata_store: SQLiteMetadataStore,
    data_dir: Path,
) -> list[TextContent]:
    import json
    import os

    stats = metadata_store.get_status_stats()
    breakdown = metadata_store.get_pipeline_breakdown()
    sync_state = metadata_store.get_sync_state()

    db_path = data_dir / "metadata.db"
    db_size_mb = round(os.path.getsize(db_path) / (1024 * 1024), 2) if db_path.exists() else 0.0

    last_sync = None
    if sync_state and sync_state.get("last_sync_time"):
        last_sync = sync_state["last_sync_time"].isoformat()

    output = {
        "summary": {
            "files_indexed": stats["files_indexed"],
            "files_extracted": stats["files_extracted"],
            "files_summarized": stats["files_summarized"],
            "files_embedded": stats["files_embedded"],
            "files_failed": stats["files_failed"],
            "files_pending": stats["files_pending"],
            "last_crawl_time": stats["last_crawl_time"],
            "last_process_time": stats["last_process_time"],
        },
        "breakdown": breakdown,
        "storage": {
            "db_size_mb": db_size_mb,
            "last_sync": last_sync,
        },
    }

    return [TextContent(type="text", text=json.dumps(output, indent=2))]
