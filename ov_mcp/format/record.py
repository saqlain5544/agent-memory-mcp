"""Generic Record: unified shape across all systems.

Layer 3 of the data layer architecture. Each per-system module
(memories.py, skills.py, etc.) produces per-type rows; this module
normalizes them into a single `Record` shape so the LLM-facing layer
(ov_mcp/format/render.py) doesn't need to know about type-specific fields.

Storage stays at 12 SQLite tables (Layer 1). Type-specific logic stays in
each system module (Layer 2). This is Layer 3: the abstract type.
"""

from __future__ import annotations

import json as _json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


SYSTEM_NAMES = (
    "memory",
    "skill",
    "decision",
    "task",
    "snippet",
    "bookmark",
    "file_chunk",
)


@dataclass(frozen=True)
class Record:
    """Unified record shape returned to the LLM.

    All systems are normalized into this shape. Type-specific fields go
    into `meta` (dict) so the renderer can pick the right shape per system.
    """

    uri: str
    system: str
    subtype: str = ""

    title: str = ""
    summary: str = ""
    content: str = ""

    confidence: float = 1.0
    recall_count: int = 0
    last_recalled_at: Optional[float] = None

    tags: tuple = ()
    entities: tuple = ()

    scope: Optional[str] = None
    source: Optional[str] = None

    created_at: float = 0.0
    updated_at: float = 0.0
    archived: bool = False

    score: Optional[float] = None
    rank: Optional[int] = None
    total: Optional[int] = None
    provenance: Optional[str] = None

    content_hash: Optional[str] = None
    """sha256 hash of the content body. Used for cross-system dedupe.
    Memories: stored in DB column. Other systems: computed on-the-fly."""

    meta: dict = field(default_factory=dict)

    def token_estimate(self) -> int:
        """Rough char-based token estimate. ~4 chars/token."""
        return (len(self.title) + len(self.summary) + len(self.content)) // 4


# ============================================================================
# Per-system adapters: convert system-specific row → generic Record
# ============================================================================


def from_memory_row(row: dict, **kwargs) -> Record:
    """Convert a memories table row to Record."""
    title = (row.get("excerpt") or row.get("content") or "")[:80].strip()
    return Record(
        uri=row["uri"],
        system="memory",
        subtype=row.get("category", ""),
        title=title,
        summary=(row.get("excerpt") or "")[:200].strip(),
        content=row.get("content", ""),
        confidence=_get_confidence(row.get("uri"), default=1.0),
        recall_count=_get_recall_count(row.get("uri"), default=0),
        last_recalled_at=_get_last_recalled(row.get("uri")),
        tags=_safe_tags(row.get("tags")),
        entities=(),  # populated separately if available
        scope=kwargs.get("scope"),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        updated_at=row.get("updated_at", 0.0),
        content_hash=row.get("content_hash"),
        meta={"content_hash": row.get("content_hash")},
    )


def from_skill_row(row: dict, **kwargs) -> Record:
    """Convert a skills table row to Record."""
    name = row.get("name", "")
    desc = row.get("description", "") or ""
    return Record(
        uri=f"mem://skill/{name}",
        system="skill",
        subtype="procedure",
        title=f"/{name}",
        summary=desc[:200],
        content=row.get("content", ""),
        confidence=1.0,
        tags=_safe_tags(row.get("triggers")),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        meta={"triggers": _safe_tags(row.get("triggers"))},
    )


def from_bookmark_row(row: dict, **kwargs) -> Record:
    """Convert a bookmarks table row to Record."""
    return Record(
        uri=row["uri"],
        system="bookmark",
        subtype="link",
        title=row.get("title", ""),
        summary=(row.get("description") or "")[:200],
        content=f"{row.get('url', '')}\n\n{row.get('description', '')}",
        tags=_safe_tags(row.get("tags")),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        meta={"url": row.get("url")},
    )


def from_snippet_row(row: dict, **kwargs) -> Record:
    """Convert a snippets table row to Record."""
    code = row.get("code", "")
    return Record(
        uri=row["uri"],
        system="snippet",
        subtype=row.get("language", "text"),
        title=row.get("title", ""),
        summary=(row.get("description") or code[:200].replace("\n", " ")).strip(),
        content=code,
        tags=_safe_tags(row.get("tags")),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        meta={"language": row.get("language", "text")},
    )


def from_decision_row(row: dict, **kwargs) -> Record:
    """Convert a decisions table row to Record."""
    options = _safe_tags(row.get("options"))
    return Record(
        uri=row["uri"],
        system="decision",
        subtype=row.get("status", "accepted"),
        title=row.get("title", ""),
        summary=(row.get("choice") or "")[:200],
        content=row.get("rationale") or row.get("choice") or "",
        tags=_safe_tags(row.get("tags")),
        scope=None,
        source=row.get("owner"),
        created_at=row.get("created_at", 0.0),
        meta={
            "context": row.get("context"),
            "options": options,
            "choice": row.get("choice"),
            "rationale": row.get("rationale"),
            "owner": row.get("owner"),
            "status": row.get("status"),
        },
    )


def from_task_row(row: dict, **kwargs) -> Record:
    """Convert a tasks table row to Record."""
    return Record(
        uri=row["uri"],
        system="task",
        subtype=row.get("status", "pending"),
        title=row.get("title", ""),
        summary=(row.get("description") or row.get("title", ""))[:200],
        content=row.get("description") or "",
        tags=_safe_tags(row.get("tags")),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        meta={
            "owner": row.get("owner"),
            "due_at": row.get("due_at"),
            "priority": row.get("priority"),
            "status": row.get("status"),
            "completed_at": row.get("completed_at"),
        },
    )


def from_file_chunk_row(row: dict, **kwargs) -> Record:
    """Convert a files table row (one chunk) to Record."""
    path = row.get("path", "")
    start = row.get("chunk_start", 0)
    end = row.get("chunk_end", 0)
    title = f"{path}:{start}-{end}"
    excerpt = (row.get("excerpt") or "").strip()
    return Record(
        uri=row["uri"],
        system="file_chunk",
        subtype=Path(path).suffix.lstrip(".") if path else "",
        title=title,
        summary=excerpt[:200],
        content=row.get("content", ""),
        tags=_safe_tags(row.get("tags")),
        source=row.get("source"),
        created_at=row.get("created_at", 0.0),
        meta={
            "path": path,
            "chunk_start": start,
            "chunk_end": end,
            "chunk_index": row.get("chunk_index"),
            "content_hash": row.get("content_hash"),
        },
    )


# ============================================================================
# Helpers
# ============================================================================


def _safe_tags(raw) -> tuple:
    """Parse tags into tuple. Handles JSON-list strings, bare strings, and lists.

    Tags are stored as JSON-serialized lists. Non-list JSON values (bare strings,
    ints) are wrapped as a single-element tuple instead of being silently dropped.
    """
    if not raw:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(raw)
    try:
        v = _json.loads(raw)
        if isinstance(v, list):
            return tuple(v)
        # Bare scalar in JSON column (legacy data) — wrap it
        return (str(v),) if v is not None else ()
    except Exception:
        return ()


def _content_hash(s: str) -> str:
    """sha256 of content body. Used for cross-system dedupe when content_hash
    is not stored (skills, snippets, decisions, bookmarks, file_chunks)."""
    import hashlib

    return hashlib.sha256((s or "").encode("utf-8", errors="replace")).hexdigest()


def _get_confidence(uri: str, default: float = 1.0) -> float:
    """Best-effort confidence lookup from memory_confidence table."""
    try:
        from ov_mcp.core.db import conn

        row = (
            conn()
            .execute("SELECT confidence FROM memory_confidence WHERE uri=?", (uri,))
            .fetchone()
        )
        return float(row["confidence"]) if row else default
    except Exception:
        return default


def _get_recall_count(uri: str, default: int = 0) -> int:
    try:
        from ov_mcp.core.db import conn

        row = (
            conn()
            .execute("SELECT recall_count FROM memory_confidence WHERE uri=?", (uri,))
            .fetchone()
        )
        return int(row["recall_count"]) if row else default
    except Exception:
        return default


def _get_last_recalled(uri: str):
    try:
        from ov_mcp.core.db import conn

        row = (
            conn()
            .execute(
                "SELECT last_recalled_at FROM memory_confidence WHERE uri=?", (uri,)
            )
            .fetchone()
        )
        return (
            float(row["last_recalled_at"]) if row and row["last_recalled_at"] else None
        )
    except Exception:
        return None


__all__ = [
    "Record",
    "SYSTEM_NAMES",
    "from_memory_row",
    "from_skill_row",
    "from_bookmark_row",
    "from_snippet_row",
    "from_decision_row",
    "from_task_row",
    "from_file_chunk_row",
]
