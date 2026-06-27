"""SQLite connection, schema, migrations, WAL checkpoint.

This module owns the SQLite database file and all of its schema. Other
modules import `conn()`, `write_conn()`, `DB_PATH`, `CURRENT_SCHEMA_VERSION`.

Schema is built incrementally via `_run_migrations()` — each migration
is added to the `MIGRATIONS` list with a version number. Migrations are
idempotent (CREATE IF NOT EXISTS, ADD COLUMN with default).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# Database location & constants
# ----------------------------------------------------------------------------

DB_PATH = Path(
    os.environ.get(
        "MEMORY_DB_PATH",
        str(Path.home() / ".agentic-engineering" / "memory.sqlite3"),
    )
)

# ----------------------------------------------------------------------------
# Schema migrations
# ----------------------------------------------------------------------------
# Add new entries in order. Each runs once when its version > current
# schema_version. Migrations are idempotent (CREATE IF NOT EXISTS, ADD
# COLUMN with default) so re-running is safe.

CURRENT_SCHEMA_VERSION = 5

MIGRATIONS: list[tuple[int, str, str]] = [
    # v1 — initial schema (created via CREATE TABLE IF NOT EXISTS in
    # `_init_db` below).
    (
        2,
        """
        CREATE TABLE IF NOT EXISTS tool_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            tool TEXT NOT NULL,
            args_size INTEGER NOT NULL,
            success INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            error TEXT,
            response_size INTEGER,
            own_pid INTEGER NOT NULL,
            parent_pid INTEGER NOT NULL,
            source_cwd TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_tool_usage_ts ON tool_usage(ts DESC);
        CREATE INDEX IF NOT EXISTS idx_tool_usage_tool ON tool_usage(tool, ts DESC);
        CREATE INDEX IF NOT EXISTS idx_tool_usage_parent_pid ON tool_usage(parent_pid, ts DESC);
        """,
        "tool_usage table for LLM-driven call telemetry",
    ),
    (
        3,
        """
        -- Bookmarks: indexical URLs (no embedding).
        CREATE TABLE IF NOT EXISTS bookmarks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_bookmarks_created_at ON bookmarks(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_bookmarks_url ON bookmarks(url);
        """,
        "bookmarks table (URL + title + description + tags)",
    ),
    (
        4,
        """
        CREATE TABLE IF NOT EXISTS snippets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            language TEXT NOT NULL DEFAULT 'text',
            code TEXT NOT NULL,
            description TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_snippets_language ON snippets(language, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_snippets_created_at ON snippets(created_at DESC);

        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            context TEXT,
            options TEXT NOT NULL DEFAULT '[]',
            choice TEXT NOT NULL,
            rationale TEXT,
            owner TEXT,
            status TEXT NOT NULL DEFAULT 'accepted',
            tags TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_decisions_status ON decisions(status, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_decisions_created_at ON decisions(created_at DESC);

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            owner TEXT,
            due_at REAL,
            priority TEXT NOT NULL DEFAULT 'medium',
            status TEXT NOT NULL DEFAULT 'pending',
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            completed_at REAL,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, priority, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_tasks_due_at ON tasks(due_at) WHERE due_at IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_tasks_owner ON tasks(owner, status);
        """,
        "snippets + decisions + tasks tables (memory systems #3, #4, #5)",
    ),
    (
        5,
        """
        ALTER TABLE memories ADD COLUMN content_hash TEXT;
        CREATE INDEX IF NOT EXISTS idx_memories_content_hash
            ON memories(category, content_hash)
            WHERE content_hash IS NOT NULL;
        """,
        "content_hash column + index for cheap dedupe-before-embed",
    ),
]


# ----------------------------------------------------------------------------
# Connection management (per-thread)
# ----------------------------------------------------------------------------

# SQLite is thread-safe with check_same_thread=False, but we serialize
# writes via a lock to keep the simple life.
_write_lock = threading.Lock()

# WAL auto-checkpoint: every N writes, run PRAGMA wal_checkpoint(TRUNCATE).
# Bounds the WAL file size; without it, the -wal file grows indefinitely
# under sustained write load (industry standard: periodic checkpoint).
_WRITE_COUNT_FOR_CHECKPOINT = 100
_write_count = 0

_thread_local = threading.local()


def conn() -> sqlite3.Connection:
    """Get a connection for the current thread."""
    c = getattr(_thread_local, "conn", None)
    if c is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        c.row_factory = sqlite3.Row
        _init_db(c)
        _run_migrations(c)
        _thread_local.conn = c
    return c


@contextmanager
def write_conn():
    """Acquire the write lock + a connection (serializes writes)."""
    with _write_lock:
        c = conn()
        yield c
        # After every write, maybe run a WAL checkpoint.
        try:
            _maybe_checkpoint_wal(c)
        except Exception:
            pass


def _maybe_checkpoint_wal(c: sqlite3.Connection) -> None:
    """Truncate WAL after every N writes (industry-standard hygiene)."""
    global _write_count
    _write_count += 1
    if _write_count >= _WRITE_COUNT_FOR_CHECKPOINT:
        try:
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass  # non-fatal; checkpoint will be retried next round
        else:
            _write_count = 0


def _init_db(c: sqlite3.Connection) -> None:
    """Create v1 tables if they don't exist. Idempotent."""
    c.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            note TEXT
        );

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            excerpt TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            content_hash TEXT
        );
        CREATE TABLE IF NOT EXISTS embeddings (
            uri TEXT PRIMARY KEY,
            vector BLOB NOT NULL,
            dim INTEGER NOT NULL,
            model TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS memory_confidence (
            uri TEXT PRIMARY KEY,
            category TEXT,
            confidence REAL NOT NULL DEFAULT 0.6,
            last_recalled_at REAL,
            recall_count INTEGER NOT NULL DEFAULT 0,
            last_decay_at REAL,
            archived INTEGER NOT NULL DEFAULT 0,
            archive_uri TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
        CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            excerpt,
            tags,
            category UNINDEXED,
            content='memories',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, excerpt, tags, category)
            VALUES (new.id, new.content, new.excerpt, new.tags, new.category);
        END;
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, excerpt, tags, category)
            VALUES ('delete', old.id, old.content, old.excerpt, old.tags, old.category);
        END;
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, excerpt, tags, category)
            VALUES ('delete', old.id, old.content, old.excerpt, old.tags, old.category);
            INSERT INTO memories_fts(rowid, content, excerpt, tags, category)
            VALUES (new.id, new.content, new.excerpt, new.tags, new.category);
        END;

        CREATE TABLE IF NOT EXISTS skills (
            name TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            description TEXT,
            triggers TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
            content,
            description,
            triggers,
            name,
            content='skills',
            content_rowid='rowid'
        );
        CREATE TRIGGER IF NOT EXISTS skills_ai AFTER INSERT ON skills BEGIN
            INSERT INTO skills_fts(rowid, content, description, triggers, name)
            VALUES (new.rowid, new.content, new.description, new.triggers, new.name);
        END;
        CREATE TRIGGER IF NOT EXISTS skills_ad AFTER DELETE ON skills BEGIN
            INSERT INTO skills_fts(skills_fts, rowid, content, description, triggers, name)
            VALUES ('delete', old.rowid, old.content, old.description, old.triggers, old.name);
        END;
        CREATE TRIGGER IF NOT EXISTS skills_au AFTER UPDATE ON skills BEGIN
            INSERT INTO skills_fts(skills_fts, rowid, content, description, triggers, name)
            VALUES ('delete', old.rowid, old.content, old.description, old.triggers, old.name);
            INSERT INTO skills_fts(rowid, content, description, triggers, name)
            VALUES (new.rowid, new.content, new.description, new.triggers, new.name);
        END;

        CREATE TABLE IF NOT EXISTS pending (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            op TEXT NOT NULL,
            target_uri TEXT,
            payload TEXT NOT NULL,
            reason TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        CREATE INDEX IF NOT EXISTS idx_pending_op ON pending(op);
    """)
    c.commit()


def _run_migrations(c: sqlite3.Connection) -> None:
    """Apply any pending migrations. Idempotent — safe to call every startup."""
    row = c.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()
    applied = row["v"] if row and row["v"] is not None else 0
    for version, sql, note in MIGRATIONS:
        if version <= applied:
            continue
        try:
            c.executescript(sql)
            c.execute(
                "INSERT OR IGNORE INTO schema_version (version, note) VALUES (?,?)",
                (version, note),
            )
            c.commit()
        except sqlite3.Error as e:
            # Don't crash the server on a bad migration — log and move on.
            print(f"[ov_mcp.core.db] migration v{version} failed: {e}", file=sys.stderr)
    if applied < CURRENT_SCHEMA_VERSION:
        c.execute(
            "INSERT OR IGNORE INTO schema_version (version, note) "
            "VALUES (?, '_init_db baseline')",
            (CURRENT_SCHEMA_VERSION,),
        )
        c.commit()


# ----------------------------------------------------------------------------
# FTS5 query helpers (used by memories + skills search)
# ----------------------------------------------------------------------------


def fts5_escape(query: str) -> str:
    """Escape FTS5 special chars; wrap tokens in quotes for safety."""
    tokens = query.split()
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens if t)


def fts5_candidates(query: str, category, k: int) -> list[dict]:
    """Get FTS5 keyword candidates for memories. Filters out archived."""
    c = conn()
    safe_q = fts5_escape(query)
    if category:
        rows = c.execute(
            "SELECT m.uri, m.category, m.content, m.excerpt, m.tags "
            "FROM memories_fts fts "
            "JOIN memories m ON m.id = fts.rowid "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE memories_fts MATCH ? "
            "  AND m.category = ? "
            "  AND COALESCE(c.archived, 0) = 0 "
            "LIMIT ?",
            (safe_q, category, k),
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT m.uri, m.category, m.content, m.excerpt, m.tags "
            "FROM memories_fts fts "
            "JOIN memories m ON m.id = fts.rowid "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE memories_fts MATCH ? "
            "  AND COALESCE(c.archived, 0) = 0 "
            "LIMIT ?",
            (safe_q, k),
        ).fetchall()
    return [dict(r) for r in rows]


def all_candidates(category) -> list[dict]:
    """Fallback: return all non-archived memories (optionally by category)."""
    c = conn()
    if category:
        rows = c.execute(
            "SELECT m.uri, m.category, m.content, m.excerpt, m.tags "
            "FROM memories m "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE m.category = ? AND COALESCE(c.archived, 0) = 0",
            (category,),
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT m.uri, m.category, m.content, m.excerpt, m.tags "
            "FROM memories m "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE COALESCE(c.archived, 0) = 0"
        ).fetchall()
    return [dict(r) for r in rows]


def fts5_skill_candidates(query: str, k: int) -> list[dict]:
    c = conn()
    safe_q = fts5_escape(query)
    try:
        rows = c.execute(
            "SELECT s.name, s.content, s.description, s.triggers, "
            "       'mem://skill/' || s.name AS uri "
            "FROM skills_fts fts JOIN skills s ON s.rowid = fts.rowid "
            "WHERE skills_fts MATCH ? LIMIT ?",
            (safe_q, k),
        ).fetchall()
    except Exception:
        rows = []
    return [dict(r) for r in rows]


def all_skill_candidates() -> list[dict]:
    c = conn()
    rows = c.execute(
        "SELECT name, content, description, triggers, "
        "       'mem://skill/' || name AS uri FROM skills"
    ).fetchall()
    return [dict(r) for r in rows]
