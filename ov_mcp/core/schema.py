"""schema.py — single source of truth for table+column references.

Eliminates stringly-typed SQL column names across the codebase. Provides
type-safe column references (`memories.c.uri` instead of `"uri"`) plus
light helper functions for the most common query patterns.

**Why this exists**

You considered full ORM (SQLAlchemy, SQLModel, Peewee). For this stack,
they're too heavy:
  - SQLAlchemy Core: ~30-50MB resident + 5-10% per-query overhead
  - SQLAlchemy ORM:  ~40-60MB resident + 10-20% overhead
  - SQLModel:        inherits SQLAlchemy weight
  - Peewee:          too small for sqlite-vec / recursive CTE needs

The actual win to capture is **column name typo safety** + **schema
centralization**. This module delivers that without the dep cost.

**Cost**: ~120 lines. Zero new dependencies. Zero perf overhead
(`__str__` returns column name → identical SQL generated as before).

**Usage**

```python
from ov_mcp.core.schema import memories, query_one, query_all

# Column ref (interpolates to "uri" in f-strings)
sql = f"SELECT {memories.c.uri} FROM memories WHERE {memories.c.category} = ?"

# Helpers for common patterns
row = query_one(memories, where=f"{memories.c.uri} = ?", params=("mem://...",))
rows = query_all(memories,
                 where=f"{memories.c.archived} = 0",
                 order_by=f"{memories.c.created_at} DESC",
                 limit=10)
```

**Adding a column** = update this file + add migration in db.py.
**Renaming a column** = IDE renames `memories.c.uri` everywhere — type-safe.

**Limitations**

- No relationship magic (no `memories.embeddings` accessor)
- No query composition beyond the helpers below
- No compile-time SQL type checking (Python types describe Python shape,
  not SQL semantics — sqlite still validates types at execute time)
- Migrations are still manual (see `db.py:MIGRATIONS`)

If you ever need relationship traversal or async DB access, this module
becomes the schema source that an ORM hydrates from — incremental path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

from ov_mcp.core.db import conn


# ============================================================================
# Column + Table descriptors (frozen dataclasses — hashable, immutable)
# ============================================================================


@dataclass(frozen=True)
class Column:
    """Type-safe column reference.

    `__str__` returns the column name so f-string interpolation generates
    identical SQL as a raw string. `python_type` is informational — sqlite
    still validates at execute time.
    """

    name: str
    sql_type: str  # "TEXT" | "INTEGER" | "REAL" | "BLOB"
    nullable: bool = True
    primary_key: bool = False
    unique: bool = False
    default: Any = None
    python_type: type = str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Table:
    """Type-safe table reference with column accessor (.c)."""

    name: str
    columns: tuple

    @property
    def c(self) -> "_ColumnsView":
        # Computed each access; cheap (no caching needed at our scale).
        return _ColumnsView(self)


class _ColumnsView:
    """Namespace view that maps attribute access to Column lookup.

    `memories.c.uri` → Column(name='uri', sql_type='TEXT', ...)
    """

    __slots__ = ("_t",)

    def __init__(self, table: Table) -> None:
        self._t = table

    def __getattr__(self, name: str) -> Column:
        for col in self._t.columns:
            if col.name == name:
                return col
        raise AttributeError(
            f"table {self._t.name!r} has no column {name!r}. "
            f"Available: {[c.name for c in self._t.columns]}"
        )

    def __iter__(self):
        return iter(self._t.columns)

    def __repr__(self) -> str:
        cols = ", ".join(c.name for c in self._t.columns)
        return f"<{self._t.name}: [{cols}]>"


# ============================================================================
# Table descriptors — keep in sync with MIGRATIONS in ov_mcp/core/db.py
# ============================================================================

memories = Table(
    name="memories",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("category", "TEXT", python_type=str),
        Column("content", "TEXT", python_type=str),
        Column("content_hash", "TEXT", nullable=True, python_type=str),
        Column("tags", "TEXT", python_type=str),  # JSON list
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("excerpt", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
    ),
)

memory_confidence = Table(
    name="memory_confidence",
    columns=(
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("category", "TEXT", nullable=True, python_type=str),
        Column("confidence", "REAL", python_type=float),
        Column("last_recalled_at", "REAL", nullable=True, python_type=float),
        Column("recall_count", "INTEGER", python_type=int),
        Column("last_decay_at", "REAL", nullable=True, python_type=float),
        Column("archived", "INTEGER", python_type=int),
        Column("archive_uri", "TEXT", nullable=True, python_type=str),
    ),
)

embeddings = Table(
    name="embeddings",
    columns=(
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("vector", "BLOB", python_type=bytes),
        Column("dim", "INTEGER", python_type=int),
        Column("model", "TEXT", python_type=str),
        Column("created_at", "REAL", python_type=float),
    ),
)

bookmarks = Table(
    name="bookmarks",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("url", "TEXT", python_type=str),
        Column("title", "TEXT", python_type=str),
        Column("description", "TEXT", nullable=True, python_type=str),
        Column("tags", "TEXT", python_type=str),
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
        Column("archived", "INTEGER", python_type=int),
    ),
)

snippets = Table(
    name="snippets",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("title", "TEXT", python_type=str),
        Column("language", "TEXT", python_type=str),
        Column("code", "TEXT", python_type=str),
        Column("description", "TEXT", nullable=True, python_type=str),
        Column("tags", "TEXT", python_type=str),
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
        Column("archived", "INTEGER", python_type=int),
    ),
)

decisions = Table(
    name="decisions",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("title", "TEXT", python_type=str),
        Column("context", "TEXT", nullable=True, python_type=str),
        Column("options", "TEXT", python_type=str),
        Column("choice", "TEXT", python_type=str),
        Column("rationale", "TEXT", nullable=True, python_type=str),
        Column("owner", "TEXT", nullable=True, python_type=str),
        Column("status", "TEXT", python_type=str),
        Column("tags", "TEXT", python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
        Column("archived", "INTEGER", python_type=int),
        # Audit C1 (sweep 4): column added by v18 migration. None means
        # "not superseded by anything"; a URI means "this decision was
        # superseded by <URI>".
        Column("superseded_by", "TEXT", nullable=True, python_type=str),
    ),
)

skills = Table(
    name="skills",
    columns=(
        Column("name", "TEXT", unique=True, python_type=str),
        Column("content", "TEXT", python_type=str),
        Column("description", "TEXT", nullable=True, python_type=str),
        Column("triggers", "TEXT", python_type=str),  # JSON list of keywords/phrases
        Column(
            "requires", "TEXT", nullable=True, python_type=str
        ),  # JSON list of skill names
        Column("superseded_by", "TEXT", nullable=True, python_type=str),
        Column("deprecated", "INTEGER", default=0, python_type=bool),
        Column("user_invocable", "INTEGER", default=1, python_type=bool),
        Column("version", "TEXT", nullable=True, python_type=str),
        Column("use_count", "INTEGER", default=0, python_type=int),  # times loaded
        Column("last_used_at", "REAL", nullable=True, python_type=float),
        Column(
            "simhash", "INTEGER", nullable=True, python_type=int
        ),  # 64-bit body fingerprint for dedup
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", nullable=True, python_type=float),
    ),
)

tasks = Table(
    name="tasks",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("title", "TEXT", python_type=str),
        Column("description", "TEXT", nullable=True, python_type=str),
        Column("owner", "TEXT", nullable=True, python_type=str),
        Column("due_at", "REAL", nullable=True, python_type=float),
        Column("priority", "TEXT", python_type=str),
        Column("status", "TEXT", python_type=str),
        Column("tags", "TEXT", python_type=str),
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
        Column("completed_at", "REAL", nullable=True, python_type=float),
        Column("archived", "INTEGER", python_type=int),
    ),
)

settings = Table(
    name="settings",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("key", "TEXT", python_type=str),
        Column("scope", "TEXT", python_type=str),
        Column("value", "TEXT", python_type=str),
        Column("updated_at", "REAL", python_type=float),
    ),
)

cooccurrence = Table(
    name="cooccurrence",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("entity", "TEXT", python_type=str),
        Column("source_uri", "TEXT", python_type=str),
        Column("source_type", "TEXT", python_type=str),
        Column("weight", "REAL", python_type=float),
        Column("created_at", "REAL", python_type=float),
    ),
)

files = Table(
    name="files",
    columns=(
        Column("id", "INTEGER", primary_key=True, python_type=int),
        Column("uri", "TEXT", unique=True, python_type=str),
        Column("path", "TEXT", python_type=str),
        Column("content_hash", "TEXT", python_type=str),
        Column("chunk_index", "INTEGER", python_type=int),
        Column("chunk_start", "INTEGER", python_type=int),
        Column("chunk_end", "INTEGER", python_type=int),
        Column("content", "TEXT", python_type=str),
        Column("excerpt", "TEXT", nullable=True, python_type=str),
        Column("tags", "TEXT", python_type=str),
        Column("source", "TEXT", nullable=True, python_type=str),
        Column("metadata", "TEXT", nullable=True, python_type=str),
        Column("created_at", "REAL", python_type=float),
        Column("updated_at", "REAL", python_type=float),
        Column("archived", "INTEGER", python_type=int),
    ),
)

core_memory = Table(
    name="core_memory",
    columns=(
        Column("target", "TEXT", primary_key=True, python_type=str),
        Column("content", "TEXT", python_type=str),
        Column("char_limit", "INTEGER", python_type=int),
        Column("updated_at", "REAL", python_type=float),
    ),
)


# Ordered list of all user-facing tables (skip FTS internals + sqlite_sequence).
ALL_TABLES: tuple = (
    bookmarks,
    cooccurrence,
    core_memory,
    decisions,
    embeddings,
    files,
    memories,
    memory_confidence,
    settings,
    skills,
    snippets,
    tasks,
)


# ============================================================================
# Query helpers — thin wrappers for the most common patterns
# ============================================================================


def query_one(
    table: Table,
    where: Optional[str] = None,
    params: Sequence = (),
) -> Optional[object]:
    """Fetch one row by WHERE clause. Returns sqlite3.Row or None."""
    sql = f"SELECT * FROM {table.name}"
    if where:
        sql += f" WHERE {where} LIMIT 1"
    return conn().execute(sql, params).fetchone()


def query_all(
    table: Table,
    where: Optional[str] = None,
    params: Sequence = (),
    order_by: Optional[str] = None,
    limit: Optional[int] = None,
) -> list:
    """Fetch all rows matching WHERE. Standard SELECT pattern."""
    sql = f"SELECT * FROM {table.name}"
    if where:
        sql += f" WHERE {where}"
    if order_by:
        sql += f" ORDER BY {order_by}"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return conn().execute(sql, params).fetchall()


def execute(
    sql: str,
    params: Sequence = (),
) -> object:
    """Run a raw SQL statement. Returns the cursor (caller commits/reads)."""
    return conn().execute(sql, params)


# ============================================================================
# Schema diff — drift detection
# ============================================================================


def describe_table(name: str) -> dict:
    """Read PRAGMA table_info(name). Returns {col_name: (type, nullable, default)}."""
    rows = conn().execute(f"PRAGMA table_info({name})").fetchall()
    return {r["name"]: (r["type"], not r["notnull"], r["dflt_value"]) for r in rows}


def diff_schema() -> list[dict]:
    """Compare declared schema (this file) vs actual SQLite. Returns list of drift.

    Useful for catching:
      - Renames in this file not yet migrated to db.py
      - Migrations added to db.py but not declared here (or vice versa)
      - Orphan columns from past migrations

    Each drift entry: `{table, issue, declared, actual}`. Run on startup
    or in `memory_health` for visibility.
    """
    drifts: list[dict] = []
    declared = {t.name: {c.name: c.sql_type for c in t.columns} for t in ALL_TABLES}
    actual_names = {
        r["name"]
        for r in conn()
        .execute("SELECT name FROM sqlite_master WHERE type='table'")
        .fetchall()
    }
    # Skip sqlite-internal / FTS-internal / vec0-internal tables — not our concern.
    skip_prefixes = (
        "sqlite_",
        "memories_fts",
        "memories_vec",
        "files_fts",
        "skills_fts",
    )
    skip_exact = {"schema_version", "search_cache", "pending", "tool_usage"}

    for table in declared:
        if any(table.startswith(p) for p in skip_prefixes):
            continue
        if table in skip_exact:
            continue
        if table not in actual_names:
            drifts.append(
                {
                    "table": table,
                    "issue": "missing",
                    "declared": list(declared[table].keys()),
                    "actual": None,
                }
            )
            continue
        actual_cols = describe_table(table)
        for col_name, col_type in declared[table].items():
            if col_name not in actual_cols:
                drifts.append(
                    {
                        "table": table,
                        "issue": "column_missing",
                        "declared": col_name,
                        "actual": None,
                    }
                )
        for col_name in actual_cols:
            if col_name not in declared[table]:
                drifts.append(
                    {
                        "table": table,
                        "issue": "column_unexpected",
                        "declared": None,
                        "actual": col_name,
                    }
                )

    return drifts


__all__ = [
    # Descriptors
    "Column",
    "Table",
    # Tables
    "memories",
    "memory_confidence",
    "embeddings",
    "bookmarks",
    "snippets",
    "decisions",
    "skills",
    "tasks",
    "settings",
    "cooccurrence",
    "files",
    "core_memory",
    "ALL_TABLES",
    # Helpers
    "query_one",
    "query_all",
    "execute",
    "describe_table",
    "diff_schema",
]
