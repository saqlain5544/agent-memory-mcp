"""GET /api/bookmarks — bookmarks list."""

from ov_mcp.dashboard.db import conn, safe_json


def handle(req, params):
    c = conn()
    try:
        rows = c.execute(
            "SELECT uri, title, url, description, tags, created_at "
            "FROM bookmarks WHERE COALESCE(archived,0)=0 ORDER BY created_at DESC"
        ).fetchall()
        items = [
            {
                "uri": r["uri"],
                "title": r["title"],
                "url": r["url"],
                "description": r["description"],
                "tags": safe_json(r["tags"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    except Exception:
        items = []
    finally:
        c.close()
    return {"items": items, "total": len(items)}


def register(router):
    router.get("/api/bookmarks", handle)
