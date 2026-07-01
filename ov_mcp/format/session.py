"""Per-session context dedup + measurement logging.

Tracks which records have been injected this session to prevent
re-injection, and persists per-call telemetry to the format_injections
table for measurement.

Use:
    ctx = SessionContext(session_id)
    new_records = ctx.dedup(records)   # filters out already-shown
    ctx.mark_shown(new_records)        # marks them as shown
    ctx.log_injection(...)             # persists to DB for measurement

The dedup is in-memory only — survives only within a single session.
Persistence is intentional: cross-session dedup is decay's job, not
session context's job.

Also caches fully-rendered recall results so repeated lookups in the
same session are sub-millisecond. Cache is keyed by (query, limit,
scope, mode, compact). 256-entry LRU, 1-hour TTL.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from ov_mcp.format.record import Record


def _persist_injection(
    *,
    session_id: str,
    uri: str,
    system: str,
    format: str,
    tier: str,
    tokens_estimate: int,
    was_shown: bool,
    budget: int,
    query: Optional[str],
) -> None:
    """Best-effort: write one row to format_injections. Failures don't break caller."""
    try:
        from ov_mcp.core.db import write_conn

        with write_conn() as c:
            c.execute(
                """
                INSERT INTO format_injections
                    (session_id, uri, system, format, tier,
                     tokens_estimate, was_shown, budget, query)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    uri,
                    system,
                    format,
                    tier,
                    tokens_estimate,
                    1 if was_shown else 0,
                    budget,
                    query,
                ),
            )
            c.commit()
    except Exception:
        pass  # measurement must never break the data path


def read_injection_stats(
    session_id: Optional[str] = None,
    *,
    format: Optional[str] = None,
    limit: int = 100,
) -> dict:
    """Aggregate stats from format_injections. Powers the 8 measurements."""
    from ov_mcp.core.db import conn

    where = []
    params: list = []
    if session_id:
        where.append("session_id = ?")
        params.append(session_id)
    if format:
        where.append("format = ?")
        params.append(format)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    row = (
        conn()
        .execute(
            f"""
        SELECT
            COUNT(*) AS total_injections,
            COUNT(DISTINCT session_id) AS n_sessions,
            COUNT(DISTINCT uri) AS n_distinct_uris,
            SUM(was_shown) AS n_shown,
            SUM(CASE WHEN was_shown = 0 THEN 1 ELSE 0 END) AS n_deduped,
            COALESCE(SUM(tokens_estimate), 0) AS total_tokens,
            COALESCE(AVG(tokens_estimate), 0) AS avg_tokens,
            COALESCE(MAX(tokens_estimate), 0) AS max_tokens,
            COUNT(CASE WHEN format = 'markdown' THEN 1 END) AS n_markdown,
            COUNT(CASE WHEN format = 'json' THEN 1 END) AS n_json,
            COUNT(CASE WHEN tier = 't1_always' THEN 1 END) AS n_t1,
            COUNT(CASE WHEN tier = 't2_recall' THEN 1 END) AS n_t2,
            COUNT(CASE WHEN tier = 't3_deep' THEN 1 END) AS n_t3
        FROM format_injections
        {where_sql}
        """,
            params,
        )
        .fetchone()
    )
    return dict(row)


@dataclass
class SessionContext:
    """Per-session dedup tracker.

    Thread-safe via internal lock. Bounded by max_size to prevent
    unbounded memory growth in long sessions.
    """

    session_id: str
    """Identifier for this session (opencode session ID, process pid, etc.)."""

    shown_uris: set = field(default_factory=set)
    """URIs already injected this session."""

    shown_entities: set = field(default_factory=set)
    """Entities already mentioned (for cross-record dedup at the entity level)."""

    shown_titles: set = field(default_factory=set)
    """Normalized titles already shown (for near-duplicate detection)."""

    injection_log: list = field(default_factory=list)
    """Append-only log of (timestamp, uri, tokens) for measurement."""

    created_at: float = field(default_factory=time.time)
    max_size: int = 5000

    recall_cache: "SessionRecallCache" = field(default=None)
    """Per-session LRU cache for fully-rendered memory_recall results."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def dedup(
        self,
        records: list,
        *,
        dedup_by_entity: bool = True,
        dedup_by_title: bool = True,
    ) -> list:
        """Return records NOT yet shown this session.

        Order preserved from input.
        """
        with self._lock:
            result = []
            for r in records:
                if r.uri in self.shown_uris:
                    continue
                if (
                    dedup_by_entity
                    and r.entities
                    and any(e in self.shown_entities for e in r.entities)
                ):
                    # Record shares at least one entity with already-shown
                    # Still include if it's high-quality (rank ≤ 2) — top hits
                    # should always appear even if a related entity was cited
                    if r.rank is not None and r.rank > 2:
                        continue
                if dedup_by_title and r.title:
                    norm = r.title.lower().strip()[:80]
                    if norm in self.shown_titles:
                        continue
                result.append(r)
            return result

    def mark_shown(self, records: list) -> None:
        """Mark records as injected (so future calls dedup them)."""
        with self._lock:
            for r in records:
                self.shown_uris.add(r.uri)
                if r.entities:
                    self.shown_entities.update(r.entities)
                if r.title:
                    self.shown_titles.add(r.title.lower().strip()[:80])
            self._enforce_max_size()

    def log_injection(
        self,
        records: list,
        tokens: int,
        *,
        format: str = "markdown",
        tier: str = "t2_recall",
        budget: int = 0,
        query: Optional[str] = None,
    ) -> None:
        """Append to the injection log + persist to format_injections table."""
        with self._lock:
            per_record_tokens = tokens // max(1, len(records)) if records else 0
            for r in records:
                self.injection_log.append(
                    {
                        "ts": time.time(),
                        "uri": r.uri,
                        "system": r.system,
                        "tokens": per_record_tokens,
                    }
                )
                _persist_injection(
                    session_id=self.session_id,
                    uri=r.uri,
                    system=r.system,
                    format=format,
                    tier=tier,
                    tokens_estimate=per_record_tokens,
                    was_shown=True,
                    budget=budget,
                    query=query,
                )
            # Also log deduped records (was_shown=0) for measurement
            self._enforce_max_size()

    def _enforce_max_size(self) -> None:
        """Bounded growth — drop oldest entries when over cap.

        Uses an OrderedDict-like approach: since Python sets don't
        preserve insertion order, we can't reliably drop "oldest N".
        Instead, we convert to an insertion-ordered collection or
        simply drop ALL oldest across all three trackers proportionally.
        For now: clear the entire oldest half of shown_uris. The other
        two sets (shown_entities, shown_titles) are pruned alongside.
        """
        if len(self.injection_log) > self.max_size:
            self.injection_log = self.injection_log[-self.max_size :]
        if len(self.shown_uris) > self.max_size:
            # Convert to list and keep the last max_size entries.
            # Since Python 3.7+ dicts preserve order but sets don't,
            # we accept the order as "whatever Python gives us" and
            # just truncate. This is imperfect but prevents unbounded
            # growth in long sessions.
            uris_list = list(self.shown_uris)
            self.shown_uris = set(uris_list[-self.max_size :])
        # Prune shown_entities and shown_titles as they grow unbounded
        # (previously never pruned). Use the same cap.
        if len(self.shown_entities) > self.max_size:
            self.shown_entities = set(list(self.shown_entities)[-self.max_size :])
        if len(self.shown_titles) > self.max_size:
            self.shown_titles = set(list(self.shown_titles)[-self.max_size :])

    def stats(self) -> dict:
        with self._lock:
            cache_stats = self.recall_cache.stats() if self.recall_cache else None
            return {
                "session_id": self.session_id,
                "shown_uris": len(self.shown_uris),
                "shown_entities": len(self.shown_entities),
                "shown_titles": len(self.shown_titles),
                "injection_log_size": len(self.injection_log),
                "age_seconds": time.time() - self.created_at,
                "recall_cache": cache_stats,
            }

    def __post_init__(self):
        """Initialize the per-session recall cache if not provided."""
        if self.recall_cache is None:
            self.recall_cache = SessionRecallCache()


# ============================================================================
# Session registry (per-process, with TTL eviction)
# ============================================================================

# Critical memory/battery fix: the previous registry was process-lifetime
# and grew unbounded. Each new opencode session added a SessionContext
# (with its own recall_cache + injection_log); long-running servers
# leaked memory linearly. Now: hard cap at MAX_SESSIONS, with LRU
# eviction on insert, plus periodic TTL-based cleanup of idle sessions.
import time as _time

_MAX_SESSIONS = int(os.environ.get("AGENT_MEMORY_MAX_SESSIONS", "256"))
_SESSION_TTL_S = int(os.environ.get("AGENT_MEMORY_SESSION_TTL_S", "3600"))  # 1h
_SESSION_LAST_ACCESS: dict[str, float] = {}

_session_registry: dict[str, SessionContext] = {}
_registry_lock = threading.Lock()


def _touch(session_id: str) -> None:
    """Update the last-access timestamp for LRU tracking."""
    _SESSION_LAST_ACCESS[session_id] = _time.time()


def _evict_idle_sessions() -> None:
    """Drop sessions that haven't been touched in SESSION_TTL_S seconds.

    Called opportunistically from get_or_create_session. Bounded work
    because we cap the registry at MAX_SESSIONS — any session still in
    the registry past TTL is likely already-dead, so removing it is
    safe.
    """
    now = _time.time()
    expired = [
        sid for sid, last in _SESSION_LAST_ACCESS.items() if now - last > _SESSION_TTL_S
    ]
    for sid in expired:
        _session_registry.pop(sid, None)
        _SESSION_LAST_ACCESS.pop(sid, None)


def _evict_lru() -> None:
    """Drop the oldest-accessed session to make room for a new one."""
    if not _SESSION_LAST_ACCESS:
        return
    oldest = min(_SESSION_LAST_ACCESS, key=_SESSION_LAST_ACCESS.get)
    _session_registry.pop(oldest, None)
    _SESSION_LAST_ACCESS.pop(oldest, None)


def get_or_create_session(session_id: str) -> SessionContext:
    """Get-or-create a session context for the given ID.

    Thread-safe. Sessions are cached in-memory with two eviction
    strategies: (1) LRU when at MAX_SESSIONS cap; (2) TTL-based
    cleanup of idle sessions (older than SESSION_TTL_S).
    """
    with _registry_lock:
        _touch(session_id)
        if session_id in _session_registry:
            return _session_registry[session_id]
        # Periodic TTL cleanup — cheap, bounded by MAX_SESSIONS.
        _evict_idle_sessions()
        # LRU eviction if at cap.
        if len(_session_registry) >= _MAX_SESSIONS:
            _evict_lru()
        ctx = SessionContext(session_id=session_id)
        _session_registry[session_id] = ctx
        return ctx


def drop_session(session_id: str) -> None:
    """Forget a session (e.g., on process exit)."""
    with _registry_lock:
        _session_registry.pop(session_id, None)
        _SESSION_LAST_ACCESS.pop(session_id, None)


def active_sessions() -> list:
    with _registry_lock:
        return [ctx.stats() for ctx in _session_registry.values()]


# ----- per-session result cache for memory_recall -----
#
# Repeated recalls with the same params inside one session are common
# (subagents often re-look-up the same context). Caching the rendered
# result avoids the FTS5 + vector + RRF pipeline (~10-30ms each).
#
# Key: sha256(query|limit|scope|mode|compact|rewritten)
# Value: rendered result dict + timestamp
# TTL: 3600s (1h). Newer memories don't appear until cache expires.
# Cap: 256 entries per session — LRU eviction.

_RECALL_CACHE_TTL_S = 3600
_RECALL_CACHE_MAX = 256


def _recall_cache_key(
    *,
    query: str,
    limit: int,
    scope: Optional[str],
    mode: str,
    compact: bool,
    rewritten: bool,
    tier: str = "t2_recall",
    intent: str = "semantic",
) -> str:
    """Stable hash of all recall-affecting params.

    Includes `tier` because different tiers produce different renderings
    (different token budgets == different content trimmed/kept).
    Includes `intent` so future improvements to the classifier don't
    return stale cached results with a different intent.
    """
    raw = f"{query}|{limit}|{scope}|{mode}|{int(compact)}|{int(rewritten)}|{tier}|{intent}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class _RecallCacheEntry:
    result: dict
    expires_at: float


class SessionRecallCache:
    """LRU + TTL cache for memory_recall results.

    Lives on the SessionContext so it auto-cleans with the session.
    """

    def __init__(
        self, max_entries: int = _RECALL_CACHE_MAX, ttl_s: int = _RECALL_CACHE_TTL_S
    ):
        self._lock = threading.Lock()
        self._store: OrderedDict[str, _RecallCacheEntry] = OrderedDict()
        self._max = max_entries
        self._ttl = ttl_s
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            if entry.expires_at < time.time():
                del self._store[key]
                self.misses += 1
                return None
            # Mark as recently used
            self._store.move_to_end(key)
            self.hits += 1
            return entry.result

    def put(self, key: str, result: dict) -> None:
        with self._lock:
            # Evict expired first (cheap O(n) but only on insert)
            now = time.time()
            expired = [k for k, e in self._store.items() if e.expires_at < now]
            for k in expired:
                del self._store[k]
                self.evictions += 1

            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _RecallCacheEntry(
                result=result, expires_at=now + self._ttl
            )
            # Cap
            while len(self._store) > self._max:
                self._store.popitem(last=False)
                self.evictions += 1

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0,
                "evictions": self.evictions,
                "max_entries": self._max,
                "ttl_s": self._ttl,
            }

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


__all__ = [
    "SessionContext",
    "SessionRecallCache",
    "get_or_create_session",
    "drop_session",
    "active_sessions",
    "_recall_cache_key",
]
