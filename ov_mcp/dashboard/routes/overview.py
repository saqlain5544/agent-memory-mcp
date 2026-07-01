"""GET /api/overview — system-wide counts and health."""

import os
import time
from ov_mcp.dashboard.db import conn, safe_json


def _db_path():
    return os.path.expanduser("~/.agentic-engineering/memory.sqlite3")


def _wal_size():
    wal = _db_path() + "-wal"
    try:
        return (
            round(os.path.getsize(wal) / (1024 * 1024), 2) if os.path.exists(wal) else 0
        )
    except OSError:
        return 0


def _uptime():
    try:
        from ov_mcp.dashboard.server import _started_at

        if not _started_at:
            return "0s"
        secs = int(time.time() - _started_at)
    except Exception:
        return "0s"
    if secs < 60:
        return f"{secs}s"
    mins, secs = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {secs}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins}m"


def _task_stats(c: "sqlite3.Connection", now: int) -> dict:
    window_7d = now - 7 * 86400
    window_30d = now - 30 * 86400
    due_soon_ts = now + 7 * 86400

    stats = {}
    try:
        # by_priority
        bp = {}
        for row in c.execute(
            "SELECT priority, COUNT(*) as cnt FROM tasks WHERE COALESCE(archived,0)=0 GROUP BY priority"
        ).fetchall():
            bp[row["priority"] or "none"] = row["cnt"]
        stats["by_priority"] = bp

        # by_status
        bs = {}
        for row in c.execute(
            "SELECT status, COUNT(*) as cnt FROM tasks WHERE COALESCE(archived,0)=0 GROUP BY status"
        ).fetchall():
            bs[row["status"] or "none"] = row["cnt"]
        stats["by_status"] = bs

        # overdue + due_soon
        stats["overdue"] = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE due_at IS NOT NULL AND due_at < ? "
            "AND status NOT IN ('done','cancelled') AND COALESCE(archived,0)=0",
            (now,),
        ).fetchone()[0]
        stats["due_soon"] = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE due_at IS NOT NULL AND due_at >= ? AND due_at <= ? "
            "AND status NOT IN ('done','cancelled') AND COALESCE(archived,0)=0",
            (now, due_soon_ts),
        ).fetchone()[0]

        # completion rates
        completed_7d = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE completed_at IS NOT NULL AND completed_at >= ? AND COALESCE(archived,0)=0",
            (window_7d,),
        ).fetchone()[0]
        created_7d = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE created_at >= ? AND COALESCE(archived,0)=0",
            (window_7d,),
        ).fetchone()[0]
        completed_30d = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE completed_at IS NOT NULL AND completed_at >= ? AND COALESCE(archived,0)=0",
            (window_30d,),
        ).fetchone()[0]
        created_30d = c.execute(
            "SELECT COUNT(*) FROM tasks WHERE created_at >= ? AND COALESCE(archived,0)=0",
            (window_30d,),
        ).fetchone()[0]

        stats["completion_rate_7d"] = (
            round(completed_7d / created_7d * 100) if created_7d > 0 else 0
        )
        stats["completion_rate_30d"] = (
            round(completed_30d / created_30d * 100) if created_30d > 0 else 0
        )
        stats["created_7d"] = created_7d
        stats["completed_7d"] = completed_7d
        stats["created_30d"] = created_30d
        stats["completed_30d"] = completed_30d

        # 14-day sparkline (oldest first)
        per_day = []
        for i in range(13, -1, -1):
            day_start = now - (i + 1) * 86400
            day_end = now - i * 86400
            cnt = c.execute(
                "SELECT COUNT(*) FROM tasks WHERE created_at >= ? AND created_at < ? AND COALESCE(archived,0)=0",
                (day_start, day_end),
            ).fetchone()[0]
            per_day.append(cnt)
        stats["created_per_day"] = per_day

        # top tags
        tag_counts = {}
        for row in c.execute(
            "SELECT tags FROM tasks WHERE COALESCE(archived,0)=0 AND tags IS NOT NULL"
        ).fetchall():
            tags = safe_json(row["tags"])
            for tag in tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        stats["top_tags"] = sorted(tag_counts.items(), key=lambda x: -x[1])[:10]

        # activity for last 7 days (memories created per day, for sparkline)
        mem_per_day = []
        for i in range(6, -1, -1):
            day_start = now - (i + 1) * 86400
            day_end = now - i * 86400
            cnt = c.execute(
                "SELECT COUNT(*) FROM memories m LEFT JOIN memory_confidence mc ON mc.uri=m.uri "
                "WHERE m.created_at >= ? AND m.created_at < ? AND COALESCE(mc.archived,0)=0",
                (day_start, day_end),
            ).fetchone()[0]
            mem_per_day.append(cnt)
        stats["memories_per_day"] = mem_per_day

    except Exception as e:
        stats = {"error": str(e)}

    return stats


def handle(req, params):
    now = int(time.time())
    c = conn()
    try:
        counts = {}
        try:
            counts["memories"] = c.execute(
                "SELECT COUNT(*) FROM memories m LEFT JOIN memory_confidence mc ON mc.uri=m.uri WHERE COALESCE(mc.archived,0)=0"
            ).fetchone()[0]
        except Exception:
            counts["memories"] = 0
        counts["memories_active"] = counts["memories"]

        for table in ["skills", "bookmarks", "snippets", "decisions", "tasks"]:
            try:
                counts[table] = c.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE COALESCE(archived,0)=0"
                ).fetchone()[0]
            except Exception:
                counts[table] = 0

        try:
            counts["tasks_pending"] = c.execute(
                "SELECT COUNT(*) FROM tasks WHERE status IN ('pending','in_progress') AND COALESCE(archived,0)=0"
            ).fetchone()[0]
        except Exception:
            counts["tasks_pending"] = 0

        # Memory categories
        categories = []
        try:
            rows = c.execute(
                "SELECT m.category, COUNT(*) as cnt FROM memories m "
                "LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
                "WHERE COALESCE(mc.archived, 0) = 0 "
                "GROUP BY m.category ORDER BY cnt DESC"
            ).fetchall()
            categories = [{"category": r["category"], "count": r["cnt"]} for r in rows]
        except Exception:
            pass

        schema_version = "?"
        try:
            sv = c.execute(
                "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if sv:
                schema_version = sv[0]
        except Exception:
            pass

        counts["task_stats"] = _task_stats(c, now)
    finally:
        c.close()

    try:
        db_size = os.path.getsize(_db_path()) if os.path.exists(_db_path()) else 0
    except OSError:
        db_size = 0

    from ov_mcp.dashboard.routes.llm import handle as llm_health

    try:
        llm_data = llm_health(req, params)
    except Exception:
        llm_data = {"model": "unavailable", "available": False}

    return {
        "counts": counts,
        "categories": categories,
        "db_size_mb": round(db_size / (1024 * 1024), 2),
        "wal_size_mb": _wal_size(),
        "schema_version": schema_version,
        "uptime": _uptime(),
        "health": "ok",
        "llm": llm_data,
        "embedding": {
            "model": os.environ.get("MEMORY_EMBED_MODEL", "bge-m3"),
            "dim": 1024,
        },
    }


def register(router):
    router.get("/api/overview", handle)
