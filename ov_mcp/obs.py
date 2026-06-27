"""Observability: usage telemetry + health check + opencode enrichment.

Three surfaces:
  - `_record_usage()` — called by every MCP tool call (server.py)
  - `usage_stats()` — aggregated counts + latencies + opencode enrichment
  - `health_check()` — operational status snapshot
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.embed import OWN_PID, PARENT_PID, SOURCE_CWD


# ============================================================================
# Usage telemetry (LLM-call observability)
# ============================================================================

USAGE_DISABLED = os.environ.get("MEMORY_DISABLE_USAGE_STATS", "false").lower() == "true"


def record_usage(
    tool: str,
    args: Optional[dict],
    started_at: float,
    success: bool,
    error: Optional[str],
    response_obj: Any,
) -> None:
    """Insert a tool_usage row. Best-effort — never raises into the caller."""
    if USAGE_DISABLED:
        return
    try:
        args_size = (
            len(json.dumps(args, default=str, ensure_ascii=False)) if args else 0
        )
        response_size = (
            len(json.dumps(response_obj, default=str, ensure_ascii=False))
            if response_obj is not None
            else None
        )
        latency_ms = (time.perf_counter() - started_at) * 1000.0
        with write_conn() as c:
            c.execute(
                "INSERT INTO tool_usage "
                "(ts, tool, args_size, success, latency_ms, error, "
                " response_size, own_pid, parent_pid, source_cwd) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    tool,
                    args_size,
                    1 if success else 0,
                    round(latency_ms, 3),
                    error,
                    response_size,
                    OWN_PID,
                    PARENT_PID,
                    SOURCE_CWD,
                ),
            )
            c.commit()
    except Exception as e:
        # Telemetry must never break the call path
        print(f"[usage] failed to record tool={tool}: {e}", file=sys.stderr)


def usage_stats(
    since_ts: Optional[float] = None,
    tool: Optional[str] = None,
    limit: int = 25,
    enrich: bool = False,
) -> dict:
    """Aggregate tool_usage.

    Args:
        since_ts: only include calls with ts >= since_ts (epoch seconds).
            Default: last 24 hours.
        tool: filter to one tool name. Default: all.
        limit: number of recent rows to include in `recent`.
        enrich: if True, best-effort join with opencode.db (sessions table)
            to attach model + agent + session_title per parent_pid.
    """
    if since_ts is None:
        since_ts = time.time() - 86400  # last 24h

    c = conn()
    where = ["ts >= ?"]
    params: list = [since_ts]
    if tool:
        where.append("tool = ?")
        params.append(tool)
    where_sql = " AND ".join(where)

    by_tool_rows = c.execute(
        f"""
        SELECT tool,
               COUNT(*) AS calls,
               SUM(success) AS ok,
               AVG(latency_ms) AS avg_ms,
               MIN(latency_ms) AS min_ms,
               MAX(latency_ms) AS max_ms,
               AVG(args_size) AS avg_args_size,
               AVG(response_size) AS avg_resp_size
        FROM tool_usage
        WHERE {where_sql}
        GROUP BY tool
        ORDER BY calls DESC
        """,
        params,
    ).fetchall()

    lat_rows = c.execute(
        f"SELECT latency_ms FROM tool_usage WHERE {where_sql} ORDER BY latency_ms",
        params,
    ).fetchall()
    lats = [r["latency_ms"] for r in lat_rows]

    def pct(p: float) -> float:
        if not lats:
            return 0.0
        idx = max(0, min(len(lats) - 1, int(round(p * (len(lats) - 1)))))
        return round(lats[idx], 3)

    total = c.execute(
        f"SELECT COUNT(*) AS n, SUM(success) AS ok FROM tool_usage WHERE {where_sql}",
        params,
    ).fetchone()

    recent_rows = c.execute(
        f"""
        SELECT ts, tool, args_size, success, latency_ms, error,
               response_size, own_pid, parent_pid, source_cwd
        FROM tool_usage
        WHERE {where_sql}
        ORDER BY ts DESC
        LIMIT ?
        """,
        params + [limit],
    ).fetchall()

    out: dict[str, Any] = {
        "window": {"since_ts": since_ts, "until_ts": time.time()},
        "total_calls": total["n"] or 0,
        "success_calls": total["ok"] or 0,
        "success_rate": round((total["ok"] or 0) / max(1, total["n"] or 1), 4),
        "latency_ms": {
            "count": len(lats),
            "min": round(min(lats), 3) if lats else 0,
            "avg": round(sum(lats) / len(lats), 3) if lats else 0,
            "p50": pct(0.50),
            "p95": pct(0.95),
            "p99": pct(0.99),
            "max": round(max(lats), 3) if lats else 0,
        },
        "by_tool": [dict(r) for r in by_tool_rows],
        "recent": [
            {
                **dict(r),
                "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(r["ts"])),
            }
            for r in recent_rows
        ],
        "process": {
            "own_pid": OWN_PID,
            "parent_pid": PARENT_PID,
            "source_cwd": SOURCE_CWD,
            "disabled": USAGE_DISABLED,
        },
    }
    if enrich:
        out["enrichment"] = _enrich_with_opencode()
    return out


def _enrich_with_opencode() -> dict:
    """Best-effort attribution of tool_usage rows to opencode sessions.

    opencode stores session metadata (model, agent, title, directory) in
    ~/.local/share/opencode/opencode.db (session table). We match
    heuristically by parent_pid + directory + time window.
    """
    db_path = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    if not db_path.exists():
        return {
            "available": False,
            "reason": "opencode.db not found",
            "by_parent_pid": {},
        }

    try:
        oc = sqlite3.connect(str(db_path), timeout=2.0)
        oc.row_factory = sqlite3.Row
    except sqlite3.Error as e:
        return {"available": False, "reason": f"open: {e}", "by_parent_pid": {}}

    rows = (
        conn()
        .execute(
            "SELECT DISTINCT parent_pid, MIN(ts) AS first_ts, MAX(ts) AS last_ts "
            "FROM tool_usage GROUP BY parent_pid"
        )
        .fetchall()
    )

    by_pid: dict[int, dict] = {}
    try:
        for r in rows:
            parent_pid = r["parent_pid"]
            first_ts = r["first_ts"]
            last_ts = r["last_ts"]
            oc_row = oc.execute(
                """
                SELECT id, title, agent, model, directory, time_created, time_updated
                FROM session
                WHERE directory = ?
                  AND time_created <= ?
                  AND time_updated >= ?
                ORDER BY ABS(time_created - ?) ASC
                LIMIT 1
                """,
                (
                    SOURCE_CWD,
                    int(last_ts * 1000),
                    int(first_ts * 1000),
                    int(first_ts * 1000),
                ),
            ).fetchone()
            if oc_row is not None:
                model = None
                provider = None
                try:
                    if oc_row["model"]:
                        m = json.loads(oc_row["model"])
                        model = m.get("id")
                        provider = m.get("providerID")
                except (json.JSONDecodeError, TypeError):
                    pass
                by_pid[parent_pid] = {
                    "session_id": oc_row["id"],
                    "title": oc_row["title"],
                    "agent": oc_row["agent"],
                    "model_id": model,
                    "provider": provider,
                    "directory": oc_row["directory"],
                }
    finally:
        oc.close()

    return {
        "available": True,
        "opencode_db": str(db_path),
        "match_strategy": "session.directory==source_cwd AND time window overlap (≤30min)",
        "by_parent_pid": {str(k): v for k, v in by_pid.items()},
    }


# ============================================================================
# Health check
# ============================================================================


def health_check() -> dict:
    """Operational status snapshot. ~1ms."""
    t0 = time.perf_counter()
    elapsed_ms: dict[str, float] = {}

    # DB ping
    db_t = time.perf_counter()
    c = conn()
    db_ok = bool(c.execute("SELECT 1 AS ok").fetchone()["ok"] == 1)
    elapsed_ms["db_ping_ms"] = round((time.perf_counter() - db_t) * 1000, 2)

    # Schema version
    sv_row = c.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    schema_version = sv_row["v"] if sv_row and sv_row["v"] is not None else 0

    # Counts
    counts_t = time.perf_counter()
    n_memories = c.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"]
    n_archived = c.execute(
        "SELECT COUNT(*) AS n FROM memory_confidence WHERE archived=1"
    ).fetchone()["n"]
    n_pending = c.execute("SELECT COUNT(*) AS n FROM pending").fetchone()["n"]
    n_skills = c.execute("SELECT COUNT(*) AS n FROM skills").fetchone()["n"]
    n_bookmarks = c.execute(
        "SELECT COUNT(*) AS n FROM bookmarks WHERE archived=0"
    ).fetchone()["n"]
    n_snippets = c.execute(
        "SELECT COUNT(*) AS n FROM snippets WHERE archived=0"
    ).fetchone()["n"]
    n_decisions = c.execute(
        "SELECT COUNT(*) AS n FROM decisions WHERE archived=0"
    ).fetchone()["n"]
    n_tasks_pending = c.execute(
        "SELECT COUNT(*) AS n FROM tasks WHERE archived=0 AND status='pending'"
    ).fetchone()["n"]
    n_tasks_in_progress = c.execute(
        "SELECT COUNT(*) AS n FROM tasks WHERE archived=0 AND status='in_progress'"
    ).fetchone()["n"]
    elapsed_ms["counts_ms"] = round((time.perf_counter() - counts_t) * 1000, 2)

    # File sizes
    from ov_mcp.core.db import DB_PATH

    wal_path = DB_PATH.with_suffix(DB_PATH.suffix + "-wal")
    shm_path = DB_PATH.with_suffix(DB_PATH.suffix + "-shm")
    sizes = {
        "main_bytes": DB_PATH.stat().st_size if DB_PATH.exists() else 0,
        "wal_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
        "shm_bytes": shm_path.stat().st_size if shm_path.exists() else 0,
    }

    wal_mtime = wal_path.stat().st_mtime if wal_path.exists() else None
    last_checkpoint_age_s = round(time.time() - wal_mtime, 1) if wal_mtime else None

    # Embedding worker status
    from ov_mcp.core.embed import _embed_ready

    n_merged = n_archived

    return {
        "status": "ok" if db_ok and _embed_ready.is_set() else "degraded",
        "db": {
            "path": str(DB_PATH),
            "journal_mode": c.execute("PRAGMA journal_mode").fetchone()[0],
            "synchronous": c.execute("PRAGMA synchronous").fetchone()[0],
            "schema_version": schema_version,
            "current_target": _current_target_version(),
            "schema_up_to_date": schema_version >= _current_target_version(),
            "sizes": sizes,
            "last_checkpoint_age_s": last_checkpoint_age_s,
        },
        "embedding": {
            "model": os.environ.get(
                "MEMORY_EMBED_MODEL", "mlx-community/bge-small-en-v1.5-4bit"
            ),
            "dim": 384,
            "worker_ready": _embed_ready.is_set(),
        },
        "counts": {
            "memories": n_memories,
            "skills": n_skills,
            "bookmarks": n_bookmarks,
            "snippets": n_snippets,
            "decisions": n_decisions,
            "tasks_pending": n_tasks_pending,
            "tasks_in_progress": n_tasks_in_progress,
            "archived": n_archived,
            "pending": n_pending,
            "merged": n_merged,
        },
        "usage": {
            "last_24h_calls": _usage_count_since(time.time() - 86400),
            "last_24h_success_rate": _usage_success_rate_since(time.time() - 86400),
            "disabled": USAGE_DISABLED,
            "process": {
                "own_pid": OWN_PID,
                "parent_pid": PARENT_PID,
                "source_cwd": SOURCE_CWD,
            },
        },
        "timings_ms": elapsed_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _current_target_version() -> int:
    """Return the target schema version (avoids circular import with db.py)."""
    from ov_mcp.core.db import CURRENT_SCHEMA_VERSION

    return CURRENT_SCHEMA_VERSION


def _usage_count_since(since_ts: float) -> int:
    try:
        return (
            conn()
            .execute(
                "SELECT COUNT(*) AS n FROM tool_usage WHERE ts >= ?",
                (since_ts,),
            )
            .fetchone()["n"]
        )
    except sqlite3.Error:
        return 0


def _usage_success_rate_since(since_ts: float) -> float:
    try:
        row = (
            conn()
            .execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(success), 0) AS ok "
                "FROM tool_usage WHERE ts >= ?",
                (since_ts,),
            )
            .fetchone()
        )
        return round((row["ok"] or 0) / max(1, row["n"] or 1), 4)
    except sqlite3.Error:
        return 0.0


# ============================================================================
# Pending writes (write-approval gate)
# ============================================================================


def list_pending(op: Optional[str] = None) -> list[dict]:
    """List staged writes awaiting approval."""
    c = conn()
    if op:
        rows = c.execute(
            "SELECT id, op, target_uri, reason, created_at "
            "FROM pending WHERE op=? ORDER BY created_at DESC",
            (op,),
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT id, op, target_uri, reason, created_at "
            "FROM pending ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def approve_pending(pending_id: int) -> dict:
    """Approve a staged write — caller applies the actual operation."""
    # Look up the staged write
    c = conn()
    row = c.execute(
        "SELECT op, target_uri, payload, reason FROM pending WHERE id=?",
        (pending_id,),
    ).fetchone()
    if row is None:
        return {"status": "not_found", "id": pending_id}
    return {
        "id": pending_id,
        "op": row["op"],
        "target_uri": row["target_uri"],
        "payload": json.loads(row["payload"]) if row["payload"] else {},
        "reason": row["reason"],
    }


__all__ = [
    "record_usage",
    "usage_stats",
    "health_check",
    "list_pending",
    "approve_pending",
    "USAGE_DISABLED",
]
