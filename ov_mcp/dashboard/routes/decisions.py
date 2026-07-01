"""GET /api/decisions — decisions list."""

from ov_mcp.dashboard.db import conn, safe_json


def handle(req, params):
    c = conn()
    try:
        rows = c.execute(
            "SELECT uri, title, choice, context, rationale, options, status, owner, tags, created_at "
            "FROM decisions WHERE COALESCE(archived,0)=0 ORDER BY created_at DESC LIMIT 100"
        ).fetchall()
        items = [
            {
                "uri": r["uri"],
                "title": r["title"],
                "choice": r["choice"],
                "context": r["context"],
                "rationale": r["rationale"],
                "options": safe_json(r["options"]),
                "status": r["status"],
                "owner": r["owner"],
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
    router.get("/api/decisions", handle)
