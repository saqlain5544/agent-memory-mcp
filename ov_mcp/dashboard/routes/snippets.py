"""GET /api/snippets — snippets list."""

from ov_mcp.dashboard.db import conn, safe_json


def handle(req, params):
    c = conn()
    try:
        rows = c.execute(
            "SELECT uri, title, language, description, code, tags, created_at "
            "FROM snippets WHERE COALESCE(archived,0)=0 ORDER BY created_at DESC"
        ).fetchall()
        items = [
            {
                "uri": r["uri"],
                "title": r["title"],
                "language": r["language"],
                "description": r["description"],
                "code": (r["code"] or "")[:300],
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
    router.get("/api/snippets", handle)
