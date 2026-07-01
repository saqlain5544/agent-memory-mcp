"""GET /api/tasks — tasks list with status/priority filters."""

import time
from ov_mcp.dashboard.db import conn, safe_json


def handle(req, params):
    now = int(time.time())
    due_soon_ts = now + 7 * 86400
    status = req["query"].get("status", "")
    priority = req["query"].get("priority", "")
    q = req["query"].get("q", "").strip()

    c = conn()
    where = ["COALESCE(archived,0)=0"]
    sql_params = []
    if status:
        where.append("status = ?")
        sql_params.append(status)
    if priority:
        where.append("priority = ?")
        sql_params.append(priority)
    if q:
        where.append("(title LIKE ? OR description LIKE ?)")
        like = f"%{q}%"
        sql_params.extend([like, like])
    where_clause = " AND ".join(where)

    try:
        rows = c.execute(
            f"SELECT uri, title, description, priority, status, due_at, owner, tags, created_at "
            f"FROM tasks WHERE {where_clause} "
            f"ORDER BY CASE priority WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, "
            f"due_at ASC, created_at DESC LIMIT 200",
            sql_params,
        ).fetchall()
        items = [
            {
                "uri": r["uri"],
                "title": r["title"],
                "description": r["description"],
                "priority": r["priority"],
                "status": r["status"],
                "due_at": r["due_at"],
                "owner": r["owner"],
                "tags": safe_json(r["tags"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    except Exception:
        items = []

    # Overdue + due-soon banners (only when no filters applied)
    overdue = []
    due_soon = []
    if not status and not priority:
        try:
            overdue_rows = c.execute(
                "SELECT uri, title, priority, status, due_at FROM tasks "
                "WHERE due_at IS NOT NULL AND due_at < ? "
                "AND status NOT IN ('done','cancelled') AND COALESCE(archived,0)=0 "
                "ORDER BY due_at ASC LIMIT 20",
                (now,),
            ).fetchall()
            overdue = [
                {
                    "uri": r["uri"],
                    "title": r["title"],
                    "priority": r["priority"],
                    "status": r["status"],
                    "due_at": r["due_at"],
                }
                for r in overdue_rows
            ]

            soon_rows = c.execute(
                "SELECT uri, title, priority, status, due_at FROM tasks "
                "WHERE due_at IS NOT NULL AND due_at >= ? AND due_at <= ? "
                "AND status NOT IN ('done','cancelled') AND COALESCE(archived,0)=0 "
                "ORDER BY due_at ASC LIMIT 20",
                (now, due_soon_ts),
            ).fetchall()
            due_soon = [
                {
                    "uri": r["uri"],
                    "title": r["title"],
                    "priority": r["priority"],
                    "status": r["status"],
                    "due_at": r["due_at"],
                }
                for r in soon_rows
            ]
        except Exception:
            pass

    c.close()
    return {
        "items": items,
        "total": len(items),
        "overdue": overdue,
        "due_soon": due_soon,
    }


def register(router):
    router.get("/api/tasks", handle)
