"""GET /api/memory-links — typed edge queries.

v3.1 dashboard endpoints for the typed-link graph (MAGMA-style).
"""

from urllib.parse import unquote

from ov_mcp.systems.auto_link import list_links


def handle(req, params):
    uri = unquote(params.get("uri", ""))
    return list_links(
        uri,
        relation_type=req["query"].get("relation_type"),
        direction=req["query"].get("direction", "both"),
        limit=int(req["query"].get("limit", 50)),
    )


def register(router):
    router.get("/api/memory/:uri/links", handle)
