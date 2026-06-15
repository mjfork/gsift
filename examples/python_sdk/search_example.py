#!/usr/bin/env python3
"""gsift Python SDK example — query the HTTP API programmatically.

Requirements:
    pip install gsift[server,client]   # httpx is included in [client]

Setup:
    export GSIFT_API_KEY="your-api-key-here"
    gsift serve                        # start the HTTP server
"""

import os
import sys

import httpx

BASE_URL = os.environ.get("GSIFT_SERVER", "http://localhost:8080")
API_KEY = os.environ.get("GSIFT_API_KEY", "")

if not API_KEY:
    print("Error: set GSIFT_API_KEY environment variable", file=sys.stderr)
    sys.exit(1)

HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def search(query: str, limit: int = 10, folder: str | None = None, include_summary: bool = False) -> dict:
    """Search indexed Drive files by natural language query."""
    params: dict = {"q": query, "limit": limit}
    if folder:
        params["folder"] = folder
    if include_summary:
        params["include_summary"] = "true"

    response = httpx.get(f"{BASE_URL}/search", headers=HEADERS, params=params)
    response.raise_for_status()
    return response.json()


def get_document(file_id: str) -> dict:
    """Get metadata and summary for a specific file."""
    response = httpx.get(f"{BASE_URL}/documents/{file_id}", headers=HEADERS)
    response.raise_for_status()
    return response.json()


def list_sources() -> dict:
    """List indexed sources with document counts."""
    response = httpx.get(f"{BASE_URL}/sources", headers=HEADERS)
    response.raise_for_status()
    return response.json()


def get_stats() -> dict:
    """Get full index statistics."""
    response = httpx.get(f"{BASE_URL}/stats", headers=HEADERS)
    response.raise_for_status()
    return response.json()


def main():
    # 1. Check index stats
    print("=== Index Stats ===")
    stats = get_stats()
    print(f"Files indexed:  {stats.get('files_indexed', 0)}")
    print(f"Files embedded: {stats.get('files_embedded', 0)}")
    print()

    # 2. Basic search
    print("=== Search: 'quarterly report' ===")
    results = search("quarterly report", limit=5)
    for r in results.get("results", []):
        print(f"  [{r['score']:.3f}] {r['name']}  —  {r['path']}")
        if r.get("web_view_link"):
            print(f"          {r['web_view_link']}")
    print()

    # 3. Folder-scoped search
    print("=== Search: 'budget' in /Finance ===")
    results = search("budget", limit=5, folder="/Finance")
    if results.get("results"):
        for r in results["results"]:
            print(f"  [{r['score']:.3f}] {r['name']}")
    else:
        print("  (no results — folder may not exist in your index)")
    print()

    # 4. Search with summaries
    print("=== Search with summaries: 'product roadmap' ===")
    results = search("product roadmap", limit=3, include_summary=True)
    for r in results.get("results", []):
        print(f"  {r['name']}")
        if r.get("summary"):
            # Trim to first 200 chars for display
            summary_preview = r["summary"][:200].replace("\n", " ")
            print(f"    Summary: {summary_preview}...")
    print()

    # 5. Get a specific document (uses first result from previous search)
    top_results = results.get("results", [])
    if top_results:
        file_id = top_results[0]["file_id"]
        print(f"=== Get Document: {file_id} ===")
        doc = get_document(file_id)
        print(f"  Name:     {doc['name']}")
        print(f"  Path:     {doc['path']}")
        print(f"  Type:     {doc['mime_type']}")
        if doc.get("modified_time"):
            print(f"  Modified: {doc['modified_time']}")
        print()

    # 6. List sources
    print("=== Sources ===")
    sources = list_sources()
    for source in sources.get("sources", [])[:5]:
        print(f"  {source.get('label') or source.get('path', '?')}: {source.get('file_count', 0)} files")


if __name__ == "__main__":
    main()
