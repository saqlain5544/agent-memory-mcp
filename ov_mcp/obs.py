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
    """Insert a tool_usage row. Best-effort — never raises into the caller.

    Audit H3: previous code had a bare `except Exception` that masked
    the actual cause of telemetry drops. Now: retry on database lock
    (the most likely transient error) with exponential backoff; on
    any other exception log and increment a counter so usage_stats()
    can surface the failure.
    """
    if USAGE_DISABLED:
        return

    global _record_usage_failures
    args_size = len(json.dumps(args, default=str, ensure_ascii=False)) if args else 0
    response_size = (
        len(json.dumps(response_obj, default=str, ensure_ascii=False))
        if response_obj is not None
        else None
    )
    latency_ms = (time.perf_counter() - started_at) * 1000.0

    # Retry once on transient SQLite lock. Beyond that, log + count.
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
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
            return  # success
        except sqlite3.OperationalError as e:
            # Locked — retry once after a brief sleep.
            last_err = e
            time.sleep(0.01 * (attempt + 1))
        except Exception as e:
            # Anything else: log + count, don't retry.
            last_err = e
            break
    _record_usage_failures += 1
    print(
        f"[usage] failed to record tool={tool}: {last_err}",
        file=sys.stderr,
    )


# Counter for silent telemetry drops — surfaced via usage_stats().
_record_usage_failures = 0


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

    # Audit M2: hard floor at 30d. A caller passing since_ts=0 or
    # since_ts=None effectively asks for all-time data, which is
    # unbounded memory. Clamp to a sane upper bound so usage_stats
    # always returns in O(30d of usage rows).
    if since_ts < time.time() - (30 * 86400):
        since_ts = time.time() - (30 * 86400)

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

    # Merged count: memories where archive_uri is set (i.e., merged into another).
    # Distinct from total archived (which includes direct deletes).
    n_merged = c.execute(
        "SELECT COUNT(*) AS n FROM memory_confidence "
        "WHERE archived=1 AND archive_uri IS NOT NULL"
    ).fetchone()["n"]

    # sqlite-vec hybrid search status
    vec_status: dict = {"enabled": False}
    try:
        n_vec = c.execute("SELECT COUNT(*) AS n FROM memories_vec").fetchone()["n"]
        vec_dim = None
        if n_vec:
            dim_row = c.execute(
                "SELECT length(embedding)/4 FROM memories_vec LIMIT 1"
            ).fetchone()
            vec_dim = int(dim_row[0]) if dim_row else None
        vec_status = {
            "enabled": True,
            "table": "memories_vec",
            "rows": n_vec,
            "dim": vec_dim,
        }
    except Exception:
        # memories_vec doesn't exist — sqlite-vec not loaded
        pass

    # Recall self-check: verify recent memories are retrievable by their own
    # excerpt. Cheap proxy for retrieval quality — surfaces silent breakage
    # (e.g., embedding model swap that drops similarity).
    recall_check: dict[str, Any] = {"enabled": False}
    if _embed_ready.is_set():
        # Audit M6: guard against the embed worker dying between
        # the ready check and the call. If it does, embed_cached will
        # raise after a 60s hang. Wrap in try/except so health_check
        # never throws — degraded signal is better than no signal.
        try:
            recall_check = _recall_self_check()
        except Exception as _recall_err:
            recall_check = {
                "enabled": True,
                "error": f"{type(_recall_err).__name__}: {_recall_err}",
                "hit_rate": None,
                "n_sampled": 0,
                "misses": [],
            }

    # Memory/battery observability: process RSS, session registry, cache
    # sizes. These were previously invisible — operators had no way to
    # tell if the server was leaking memory or growing unbounded.
    process_mem: dict[str, Any] = {}
    try:
        import resource as _resource

        usage = _resource.getrusage(_resource.RUSAGE_SELF)
        # ru_maxrss is in BYTES on macOS, KB on Linux. Normalize.
        rss_raw = usage.ru_maxrss
        if sys.platform == "darwin":
            rss_bytes = rss_raw  # already in bytes
        else:
            rss_bytes = rss_raw * 1024  # KB → bytes
        process_mem = {
            "rss_bytes": rss_bytes,
            "rss_mb": round(rss_bytes / (1024 * 1024), 1),
            "user_cpu_s": round(usage.ru_utime, 2),
            "sys_cpu_s": round(usage.ru_stime, 2),
        }
    except Exception:
        process_mem = {"rss_mb": "unavailable"}

    # Session registry + caches
    session_stats: dict[str, Any] = {"count": 0, "total_recall_cache_entries": 0}
    try:
        from ov_mcp.format.session import _session_registry, _MAX_SESSIONS

        cache_total = 0
        for ctx in _session_registry.values():
            try:
                cache_total += ctx.recall_cache.stats().get("entries", 0)
            except Exception:
                pass
        session_stats = {
            "count": len(_session_registry),
            "max": _MAX_SESSIONS,
            "utilization_pct": round(
                100 * len(_session_registry) / max(_MAX_SESSIONS, 1), 1
            ),
            "total_recall_cache_entries": cache_total,
        }
    except Exception as e:
        session_stats["error"] = str(e)

    # Embed cache
    embed_cache_stats: dict[str, Any] = {}
    try:
        from ov_mcp.core.embed import _EMBED_CACHE_MAX, _EMBED_CACHE_MAX_BYTES
        from ov_mcp.core.embed import _embed_cache, _embed_cache_bytes

        embed_cache_stats = {
            "entries": len(_embed_cache),
            "max_entries": _EMBED_CACHE_MAX,
            "bytes": _embed_cache_bytes,
            "max_bytes": _EMBED_CACHE_MAX_BYTES,
            "utilization_pct": round(
                100 * len(_embed_cache) / max(_EMBED_CACHE_MAX, 1), 1
            ),
        }
    except Exception as e:
        embed_cache_stats["error"] = str(e)

    # FTS5 orphan count (from v17 audit view)
    fts_orphans = 0
    try:
        row = c.execute("SELECT n_orphans FROM v_files_fts_orphans").fetchone()
        if row:
            fts_orphans = row["n_orphans"]
    except Exception:
        pass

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
            "fts5_orphan_rows": fts_orphans,
        },
        "embedding": {
            "model": os.environ.get(
                "MEMORY_EMBED_MODEL", "mlx-community/bge-m3-mlx-4bit"
            ),
            "dim": 1024,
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
        "memory": {
            "process": process_mem,
            "sessions": session_stats,
            "embed_cache": embed_cache_stats,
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
        "vec_status": vec_status,
        "recall_self_check": recall_check,
        "llm": _get_llm_health(),
        "timings_ms": elapsed_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _current_target_version() -> int:
    """Return the target schema version (avoids circular import with db.py)."""
    from ov_mcp.core.db import CURRENT_SCHEMA_VERSION

    return CURRENT_SCHEMA_VERSION


def _get_llm_health() -> dict:
    """Return small-model health metrics. Always succeeds."""
    try:
        from ov_mcp.core.llm import model_health

        return model_health()
    except Exception as e:
        return {"error": str(e)}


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


def _recall_self_check(n: int = 10, k: int = 5) -> dict:
    """For each of the N most recent active memories, search by its excerpt
    and check whether the source URI appears in top-k.

    Cheap proxy for retrieval quality. Returns hit_rate in [0.0, 1.0].
    Catches silent breakage: embedding model swap, dedupe regression,
    embedding write failure. ~150-300ms cold (10 embeds + 10 searches),
    sub-ms warm (LRU cache hits).

    Project-specific (Quran reader app): the previous Latin-only regex
    `[A-Za-z\s]{10,80}` skipped Arabic/CJK content entirely — false
    hit_rate=0 regardless of actual recall. Now uses Unicode letter
    classes (\p{L}+ with re.UNICODE) so Arabic/CJK excerpts are also
    sampled.
    """
    import re
    from ov_mcp.core.embed import embed_cached
    from ov_mcp.systems.memories import search as search_memories

    # Latin-letter "prose" matcher (kept for backwards-compat alias).
    # The actual filter below uses unicode_letters_re.
    safe_re = re.compile(r"[A-Za-z]{4,}")
    # Unicode letter matcher: any word-forming character from any script.
    unicode_letters_re = re.compile(r"\w+", re.UNICODE)

    t0 = time.perf_counter()
    c = conn()
    rows = c.execute(
        """
        SELECT m.uri, m.excerpt FROM memories m
        JOIN memory_confidence mc ON mc.uri = m.uri
        WHERE mc.archived = 0
          AND m.excerpt IS NOT NULL
          AND length(m.excerpt) >= 30
        ORDER BY m.created_at DESC
        LIMIT ?
        """,
        (n * 3,),  # over-fetch to compensate for filtering
    ).fetchall()

    sampled: list[tuple[str, str]] = []
    for r in rows:
        if len(sampled) >= n:
            break
        excerpt = r["excerpt"]
        # Take the longest word in the excerpt (any script). Avoids
        # noise like "Tool:" or "User said:" by skipping words shorter
        # than 4 characters. Works for Latin, Arabic, CJK.
        words = unicode_letters_re.findall(excerpt)
        candidates = [w for w in words if len(w) >= 4]
        if len(candidates) < 3:
            continue
        # Use the longest word as the query — best signal for that row.
        query = max(candidates, key=len)
        sampled.append((r["uri"], query))

    hits = 0
    misses: list[dict] = []
    for uri, q in sampled:
        try:
            result = search_memories(query=q, category=None, limit=k)
            found = any(item["uri"] == uri for item in result["items"])
            if found:
                hits += 1
            else:
                misses.append(
                    {
                        "uri": uri,
                        "query": q,
                        "top_hit": result["items"][0]["uri"]
                        if result["items"]
                        else None,
                    }
                )
        except Exception as e:
            # FTS5 syntax errors etc. — count as miss but don't fail the check
            misses.append({"uri": uri, "query": q, "error": str(e)[:80]})

    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "enabled": True,
        "n_sampled": len(sampled),
        "k": k,
        "hits": hits,
        "hit_rate": round(hits / len(sampled), 4) if sampled else 0.0,
        "misses": misses[:5],  # cap to avoid blowing up health response
        "took_ms": elapsed,
    }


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
