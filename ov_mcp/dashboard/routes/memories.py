"""GET /api/memories — paginated memory list with search.
GET /api/memory/<uri> — single memory detail."""

from urllib.parse import unquote

from ov_mcp.dashboard.db import conn, safe_json


def handle_list(req, params):
    q = req["query"].get("q", "")
    category = req["query"].get("category", "")
    offset = int(req["query"].get("offset", 0))
    limit = int(req["query"].get("limit", 50))

    c = conn()
    where = ["COALESCE(mc.archived, 0) = 0"]
    sql_params = []
    if category:
        where.append("m.category = ?")
        sql_params.append(category)
    if q:
        where.append("(m.content LIKE ? OR m.excerpt LIKE ?)")
        sql_params.extend([f"%{q}%", f"%{q}%"])

    where_clause = " AND ".join(where)
    try:
        total = c.execute(
            f"SELECT COUNT(*) FROM memories m LEFT JOIN memory_confidence mc ON mc.uri = m.uri WHERE {where_clause}",
            sql_params,
        ).fetchone()[0]
        rows = c.execute(
            f"SELECT m.uri, m.category, m.excerpt, m.content, m.tags, m.created_at, "
            f"m.epistemic_state, "
            f"COALESCE(mc.confidence, 0.6) AS confidence, COALESCE(mc.recall_count, 0) AS recall_count "
            f"FROM memories m LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
            f"WHERE {where_clause} ORDER BY m.created_at DESC LIMIT ? OFFSET ?",
            sql_params + [limit, offset],
        ).fetchall()
        items = [
            {
                "uri": r["uri"],
                "category": r["category"],
                "excerpt": r["excerpt"],
                "content": (r["content"] or "")[:200],
                "tags": safe_json(r["tags"]),
                "confidence": r["confidence"],
                "recall_count": r["recall_count"],
                "created_at": r["created_at"],
                "epistemic_state": r["epistemic_state"] or "verified_inference",
            }
            for r in rows
        ]
    except Exception:
        items, total = [], 0
    finally:
        c.close()
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def handle_detail(req, params):
    uri = unquote(params.get("uri", ""))
    c = conn()
    try:
        r = c.execute(
            "SELECT m.*, COALESCE(mc.confidence,0.6) as confidence, "
            "COALESCE(mc.recall_count,0) as recall_count, mc.last_recalled_at "
            "FROM memories m LEFT JOIN memory_confidence mc ON mc.uri=m.uri WHERE m.uri=?",
            (uri,),
        ).fetchone()
        if r:
            return {
                "uri": r["uri"],
                "category": r["category"],
                "content": r["content"],
                "excerpt": r["excerpt"],
                "tags": safe_json(r["tags"]),
                "confidence": r["confidence"],
                "recall_count": r["recall_count"],
                "last_recalled_at": r["last_recalled_at"],
                "created_at": r["created_at"],
                "source": r["source"],
                "epistemic_state": r["epistemic_state"]
                if "epistemic_state" in r.keys()
                else "verified_inference",
            }
        return {"error": "not_found", "uri": uri}
    except Exception as e:
        return {"error": "db_error", "detail": str(e)[:200], "uri": uri}
    finally:
        c.close()


def handle_sources(req, params):
    """List sources cited by a memory. v3.0 endpoint."""
    from urllib.parse import unquote
    from ov_mcp.systems.sources import for_memory

    uri = unquote(params.get("uri", ""))
    return for_memory(uri)


def register(router):
    # Order matters: more specific routes FIRST. The router uses greedy
    # path-param matching (`(.+?)` followed by `/?$`), so `/api/memory/:uri`
    # would match `/api/memory/foo/sources` if registered first and
    # capture `foo/sources` as the URI. Register `/sources` BEFORE
    # the bare detail endpoint to avoid that.
    router.get("/api/memory/:uri/sources", handle_sources)
    router.get("/api/memory/:uri", handle_detail)
    router.get("/api/memories", handle_list)
