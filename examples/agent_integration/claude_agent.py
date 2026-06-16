#!/usr/bin/env python3
"""Claude agent with gsift as a search tool.

The agent has access to your indexed Google Drive via three tools:
  - search_documents  — semantic search
  - get_document      — fetch document metadata/summary by file ID
  - list_sources      — list indexed sources

Requirements:
    pip install anthropic httpx gsift[client]

Setup:
    export ANTHROPIC_API_KEY="sk-ant-..."
    export GSIFT_API_KEY="your-gsift-api-key"
    gsift serve          # gsift HTTP server must be running

Usage:
    python claude_agent.py "What are our key findings from last quarter's reviews?"
    python claude_agent.py  # interactive mode
"""

import json
import os
import sys

import anthropic
import httpx

# ── Configuration ──────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GSIFT_SERVER = os.environ.get("GSIFT_SERVER", "http://localhost:8080")
GSIFT_API_KEY = os.environ.get("GSIFT_API_KEY", "")
MODEL = "claude-sonnet-4-6"

if not ANTHROPIC_API_KEY:
    print("Error: set ANTHROPIC_API_KEY environment variable", file=sys.stderr)
    sys.exit(1)

if not GSIFT_API_KEY:
    print("Error: set GSIFT_API_KEY environment variable", file=sys.stderr)
    sys.exit(1)

# ── gsift tool definitions ─────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "search_documents",
        "description": (
            "Search indexed Google Drive documents using semantic search. "
            "Returns ranked results with file name, path, Drive link, relevance score, "
            "and optional LLM summaries. Use this whenever the user asks about documents, "
            "files, reports, or organizational knowledge."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language search query.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results to return (1–50). Default 10.",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 50,
                },
                "folder": {
                    "type": "string",
                    "description": "Optional folder path prefix to restrict search (e.g. '/Finance').",
                },
                "include_summary": {
                    "type": "boolean",
                    "description": "Include LLM summaries in results. Default false.",
                    "default": False,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_document",
        "description": (
            "Fetch full metadata and summary for a specific document by its Google Drive file ID. "
            "Use this after search to get more detail about a specific result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Google Drive file ID from a search result.",
                },
            },
            "required": ["file_id"],
        },
    },
    {
        "name": "list_sources",
        "description": (
            "List indexed Drive sources with document counts and processing stats. "
            "Use this to answer questions about what's in the index."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
]

# ── gsift HTTP client ──────────────────────────────────────────────────────────

_http = httpx.Client(
    base_url=GSIFT_SERVER,
    headers={"Authorization": f"Bearer {GSIFT_API_KEY}"},
    timeout=30.0,
)


def call_gsift_tool(name: str, inputs: dict) -> str:
    """Dispatch a tool call to the gsift HTTP API and return a JSON string."""
    try:
        if name == "search_documents":
            params: dict = {"q": inputs["query"]}
            if "limit" in inputs:
                params["limit"] = inputs["limit"]
            if inputs.get("folder"):
                params["folder"] = inputs["folder"]
            if inputs.get("include_summary"):
                params["include_summary"] = "true"
            resp = _http.get("/search", params=params)
            resp.raise_for_status()
            return resp.text

        elif name == "get_document":
            file_id = inputs["file_id"]
            resp = _http.get(f"/documents/{file_id}")
            resp.raise_for_status()
            return resp.text

        elif name == "list_sources":
            resp = _http.get("/sources")
            resp.raise_for_status()
            return resp.text

        else:
            return json.dumps({"error": f"Unknown tool: {name}"})

    except httpx.HTTPStatusError as e:
        return json.dumps({"error": f"HTTP {e.response.status_code}: {e.response.text}"})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ── Agent loop ─────────────────────────────────────────────────────────────────

def run_agent(user_message: str) -> str:
    """Run the agent with a single user message; return the final text response."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    messages = [{"role": "user", "content": user_message}]

    system = (
        "You are a helpful assistant with access to the user's indexed Google Drive. "
        "Use the search_documents tool liberally to find relevant documents. "
        "When referencing files, include the Drive link when available. "
        "Be concise and cite your sources."
    )

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=messages,
        )

        # Append assistant turn
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Extract final text
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return ""

        if response.stop_reason != "tool_use":
            break

        # Process all tool calls in this turn
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  [tool] {block.name}({json.dumps(block.input, separators=(',', ':'))})", flush=True)
            result = call_gsift_tool(block.name, block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
            })

        messages.append({"role": "user", "content": tool_results})

    return ""


def interactive_loop():
    """Simple REPL for multi-turn chat."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system = (
        "You are a helpful assistant with access to the user's indexed Google Drive. "
        "Use the search_documents tool liberally to find relevant documents. "
        "When referencing files, include the Drive link when available. "
        "Be concise and cite your sources."
    )

    messages: list = []
    print("gsift agent ready. Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        while True:
            response = client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=system,
                tools=TOOLS,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                for block in response.content:
                    if hasattr(block, "text"):
                        print(f"\nAssistant: {block.text}\n")
                break

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"  [tool] {block.name}({json.dumps(block.input, separators=(',', ':'))})", flush=True)
                result = call_gsift_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

            messages.append({"role": "user", "content": tool_results})


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"Query: {query}\n")
        answer = run_agent(query)
        print(answer)
    else:
        interactive_loop()
