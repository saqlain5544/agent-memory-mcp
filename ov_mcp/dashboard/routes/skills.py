"""GET /api/skills — skills list with last-used ordering."""

from ov_mcp.dashboard.db import conn, safe_json


def handle(req, params):
    c = conn()
    try:
        rows = c.execute(
            "SELECT name, triggers, created_at, last_used_at, content "
            "FROM skills WHERE COALESCE(archived,0)=0 ORDER BY last_used_at DESC"
        ).fetchall()
        items = [
            {
                "name": r["name"],
                "triggers": safe_json(r["triggers"]),
                "created_at": r["created_at"],
                "last_used_at": r["last_used_at"],
                "content": (r["content"] or "")[:200],
            }
            for r in rows
        ]
    except Exception:
        items = []
    finally:
        c.close()
    return {"items": items, "total": len(items)}


def register(router):
    router.get("/api/skills", handle)
