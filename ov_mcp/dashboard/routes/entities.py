"""GET /api/entities — entities list + search.

v3.1 dashboard endpoints for the entity system.
"""

from urllib.parse import unquote

from ov_mcp.systems.entities import (
    list_for_memory,
    list_memories_for_entity,
    search_entities,
)


def handle_list(req, params):
    """List entities with their memory counts."""
    q = req["query"].get("q", "")
    limit = int(req["query"].get("limit", 50))
    if q:
        return search_entities(q, limit=limit)
    # No query — return top entities by memory count
    from ov_mcp.core.db import conn

    rows = (
        conn()
        .execute(
            "SELECT e.uri, e.name, e.type, e.created_at, "
            "COUNT(me.memory_uri) AS memory_count "
            "FROM entities e "
            "LEFT JOIN memory_entities me ON me.entity_uri = e.uri "
            "GROUP BY e.uri "
            "ORDER BY memory_count DESC, e.name "
            "LIMIT ?",
            (limit,),
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "name": r["name"],
            "type": r["type"],
            "created_at": r["created_at"],
            "memory_count": r["memory_count"],
        }
        for r in rows
    ]
    return {"items": items, "total": len(items)}


def handle_for_memory(req, params):
    """List entities linked to a specific memory."""
    uri = unquote(params.get("uri", ""))
    return list_for_memory(uri)


def handle_memories(req, params):
    """List memories mentioning a specific entity."""
    uri = unquote(params.get("uri", ""))
    limit = int(req["query"].get("limit", 50))
    return list_memories_for_entity(uri, limit=limit)


def register(router):
    router.get("/api/entities", handle_list)
    router.get("/api/memory/:uri/entities", handle_for_memory)
    router.get("/api/entity/:uri/memories", handle_memories)
