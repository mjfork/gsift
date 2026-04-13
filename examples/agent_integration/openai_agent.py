#!/usr/bin/env python3
"""OpenAI agent with gsift as a search tool.

Requirements:
    pip install openai httpx

Setup:
    export OPENAI_API_KEY="sk-..."
    export GSIFT_API_KEY="your-gsift-api-key"
    gsift serve          # gsift HTTP server must be running

Usage:
    python openai_agent.py "Summarise our onboarding documents"
    python openai_agent.py  # interactive mode
"""

import json
import os
import sys

import httpx

try:
    from openai import OpenAI
except ImportError:
    print("Error: pip install openai", file=sys.stderr)
    sys.exit(1)

# ── Configuration ──────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GSIFT_SERVER = os.environ.get("GSIFT_SERVER", "http://localhost:8080")
GSIFT_API_KEY = os.environ.get("GSIFT_API_KEY", "")
MODEL = "gpt-4o"

if not OPENAI_API_KEY:
    print("Error: set OPENAI_API_KEY environment variable", file=sys.stderr)
    sys.exit(1)

if not GSIFT_API_KEY:
    print("Error: set GSIFT_API_KEY environment variable", file=sys.stderr)
    sys.exit(1)

# ── Tool definitions (OpenAI format) ──────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search indexed Google Drive documents using semantic search. "
                "Returns ranked results with file name, path, Drive link, and relevance score."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language search query."},
                    "limit": {
                        "type": "integer",
                        "description": "Max results (1–50). Default 10.",
                        "default": 10,
                    },
                    "folder": {
                        "type": "string",
                        "description": "Optional folder path prefix (e.g. '/Finance').",
                    },
                    "include_summary": {
                        "type": "boolean",
                        "description": "Include LLM summaries. Default false.",
                        "default": False,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "Get full metadata and summary for a document by its Drive file ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_id": {"type": "string", "description": "Google Drive file ID."},
                },
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "List indexed Drive sources with document counts.",
            "parameters": {"type": "object", "properties": {}},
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
            resp = _http.get(f"/documents/{inputs['file_id']}")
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

SYSTEM = (
    "You are a helpful assistant with access to the user's indexed Google Drive. "
    "Use the search_documents function liberally to find relevant documents. "
    "When referencing files, include the Drive link when available. "
    "Be concise and cite your sources."
)


def run_agent(user_message: str) -> str:
    client = OpenAI(api_key=OPENAI_API_KEY)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message},
    ]

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            tools=TOOLS,
            messages=messages,
        )

        msg = response.choices[0].message
        messages.append(msg)

        if response.choices[0].finish_reason == "stop":
            return msg.content or ""

        if response.choices[0].finish_reason != "tool_calls":
            break

        for tc in msg.tool_calls or []:
            inputs = json.loads(tc.function.arguments)
            print(f"  [tool] {tc.function.name}({json.dumps(inputs, separators=(',', ':'))})", flush=True)
            result = call_gsift_tool(tc.function.name, inputs)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return ""


def interactive_loop():
    client = OpenAI(api_key=OPENAI_API_KEY)
    messages: list = [{"role": "system", "content": SYSTEM}]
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
            response = client.chat.completions.create(
                model=MODEL,
                tools=TOOLS,
                messages=messages,
            )

            msg = response.choices[0].message
            messages.append(msg)

            if response.choices[0].finish_reason == "stop":
                print(f"\nAssistant: {msg.content}\n")
                break

            if response.choices[0].finish_reason != "tool_calls":
                break

            for tc in msg.tool_calls or []:
                inputs = json.loads(tc.function.arguments)
                print(f"  [tool] {tc.function.name}({json.dumps(inputs, separators=(',', ':'))})", flush=True)
                result = call_gsift_tool(tc.function.name, inputs)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"Query: {query}\n")
        print(run_agent(query))
    else:
        interactive_loop()
