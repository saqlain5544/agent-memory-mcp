"""GET /api/sources — sources list with metadata + search.

v3.0 sources endpoint. Mirrors the existing list/search patterns
from skills/bookmarks. Returns metadata only — use /api/source/:uri
for full content (similar to skill_view).
"""

import urllib.parse

from ov_mcp.systems.sources import list_all, search, view as source_view


def handle_list(req, params):
    """List sources, newest first. Metadata only (no content)."""
    return list_all(
        limit=int(req["query"].get("limit", 50)),
        include_archived=req["query"].get("include_archived", "false") == "true",
    )


def handle_view(req, params):
    """Get a single source by URI. Returns full content."""
    uri = urllib.parse.unquote(params.get("uri", ""))
    return source_view(uri)


def register(router):
    router.get("/api/sources", handle_list)
    router.get("/api/source/:uri", handle_view)
