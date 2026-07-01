"""GET /api/metadata — memory access patterns and recall stats."""

from ov_mcp.dashboard.db import conn


def handle(req, params):
    c = conn()
    data = {}
    try:
        r = c.execute(
            "SELECT COUNT(*) as cnt, SUM(recall_count) as total_recalls FROM memory_confidence WHERE archived=0"
        ).fetchone()
        data["total_recalls"] = r["total_recalls"] or 0
        data["memories_with_recalls"] = r["cnt"] or 0
    except Exception:
        pass
    try:
        rows = c.execute(
            "SELECT uri, recall_count, last_recalled_at FROM memory_confidence WHERE recall_count > 0 AND archived=0 ORDER BY recall_count DESC LIMIT 20"
        ).fetchall()
        data["top_recalled"] = [
            {
                "uri": r["uri"],
                "recalls": r["recall_count"],
                "last": r["last_recalled_at"],
            }
            for r in rows
        ]
    except Exception:
        pass
    finally:
        c.close()
    return data


def register(router):
    router.get("/api/metadata", handle)
