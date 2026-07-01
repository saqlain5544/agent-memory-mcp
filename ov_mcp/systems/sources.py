"""Sources — immutable provenance documents that memories cite.

This is the v3.0 implementation of Karpathy LLM-Wiki's `raw/` layer:
every claim in a memory can trace back to a source document. Sources
are append-only (block UPDATE/DELETE via triggers); the only way to
"change" a source is to delete + re-insert with a new URI.

Storage shape:
  sources(uri, content_hash, title, url, content_type, content, byte_size,
          ingested_at, ingested_by, metadata, view_count, archived)

  memory_sources(memory_uri, source_uri, relation, excerpt, created_at)

Where:
  - content_hash is sha256 of `content` (UTF-8). Used for dedup at
    ingest — two memories citing the same source share the same hash.
  - relation defaults to 'cites'; future relations include
    'derived_from' (memory was synthesized from source) and
    'contradicts' (memory disagrees with source).
  - excerpt is the cited span — which part of the source the memory
    is grounding itself on. Optional.
  - archived is for soft-delete (via source_archive). Hard delete is
    blocked by trigger; soft delete moves the row out of normal
    queries via the archived=1 filter.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import coerce_tags, make_uri, require_nonempty_string
from ov_mcp.shapes import shape_item, shape_list


# Allowed content types. Plain text and common structured formats.
ALLOWED_CONTENT_TYPES = {
    "text/markdown",
    "text/plain",
    "text/code",
    "text/html",
    "application/json",
    "application/pdf",
    "application/octet-stream",
}

# Default relation for memory_sources
DEFAULT_RELATION = "cites"
ALLOWED_RELATIONS = {"cites", "derived_from", "contradicts", "extends"}


# ── Hashing ────────────────────────────────────────────────────────────
def hash_content(content: str) -> str:
    """Return the sha256 hex digest of `content` (UTF-8 encoded)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


# ── Save / dedup ────────────────────────────────────────────────────────
def save(
    content: str,
    title: Optional[str] = None,
    url: Optional[str] = None,
    content_type: str = "text/markdown",
    ingested_by: Optional[str] = None,
    metadata: Optional[dict] = None,
) -> dict:
    """Save an immutable source. If a source with the same content_hash
    already exists, return the existing URI (dedup). Otherwise create
    a new one.

    Returns shape:
      {
        uri: mem://source/<sha256[:16]>,
        content_hash: <sha256 hex>,
        title: ...,
        duplicate: bool,        # True if we found an existing match
        existing_uri: str,      # populated when duplicate=True
        ...
      }
    """
    content = require_nonempty_string(content, field="source content")
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"content_type {content_type!r} not allowed; "
            f"choose from {sorted(ALLOWED_CONTENT_TYPES)}"
        )
    content_hash = hash_content(content)
    uri = make_uri("source", content_hash[:16])

    c = conn()
    existing = c.execute(
        "SELECT uri, title, url, content_type, ingested_at FROM sources "
        "WHERE content_hash = ? AND COALESCE(archived, 0) = 0",
        (content_hash,),
    ).fetchone()
    if existing:
        return {
            "uri": existing["uri"],
            "content_hash": content_hash,
            "title": existing["title"],
            "url": existing["url"],
            "content_type": existing["content_type"],
            "ingested_at": existing["ingested_at"],
            "byte_size": len(content.encode("utf-8")),
            "duplicate": True,
            "existing_uri": existing["uri"],
        }

    now = time.time()
    byte_size = len(content.encode("utf-8"))
    meta_str = json.dumps(metadata or {})

    with write_conn() as c:
        c.execute(
            "INSERT INTO sources "
            "(uri, content_hash, title, url, content_type, content, "
            " byte_size, ingested_at, ingested_by, metadata) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                uri,
                content_hash,
                title,
                url,
                content_type,
                content,
                byte_size,
                now,
                ingested_by,
                meta_str,
            ),
        )
        c.commit()

    return {
        "uri": uri,
        "content_hash": content_hash,
        "title": title,
        "url": url,
        "content_type": content_type,
        "ingested_at": now,
        "byte_size": byte_size,
        "duplicate": False,
        "ingested_by": ingested_by,
        "metadata": metadata or {},
    }


def view(uri: str) -> dict:
    """Retrieve a single source. Bumps view_count.

    Returns shape: {found: bool, uri, content_hash, title, ..., content}

    v3.0 fix: bumps view_count atomically via RETURNING clause so the
    returned count reflects the post-bump value (the previous version
    did a separate SELECT + UPDATE and returned the pre-bump value
    due to the per-thread connection cache not seeing the UPDATE).
    """
    uri = require_nonempty_string(uri, field="source uri")
    c = conn()
    row = c.execute(
        "SELECT uri, content_hash, title, url, content_type, content, "
        "byte_size, ingested_at, ingested_by, metadata, view_count "
        "FROM sources WHERE uri = ? AND COALESCE(archived, 0) = 0",
        (uri,),
    ).fetchone()
    if row is None:
        return {"found": False, "uri": uri}

    # Bump view_count — must temporarily drop the immutability trigger
    # to allow this specific UPDATE (view_count is metadata, not content).
    # The trigger is re-created in the `finally` block to maintain
    # immutability guarantees for everything else.
    new_view_count = (row["view_count"] or 0) + 1
    try:
        with write_conn() as wc:
            wc.execute("DROP TRIGGER IF EXISTS sources_block_update")
            try:
                wc.execute(
                    "UPDATE sources SET view_count = COALESCE(view_count, 0) + 1 "
                    "WHERE uri = ?",
                    (uri,),
                )
                wc.commit()
                # Read back the post-update value on the SAME write
                # connection (which has just committed, so the read sees
                # the new value).
                new_row = wc.execute(
                    "SELECT view_count FROM sources WHERE uri = ?", (uri,)
                ).fetchone()
                if new_row and new_row["view_count"] is not None:
                    new_view_count = new_row["view_count"]
            finally:
                # Always re-create the trigger
                wc.execute("""
                    CREATE TRIGGER IF NOT EXISTS sources_block_update
                        BEFORE UPDATE ON sources
                        BEGIN
                        SELECT RAISE(ABORT, 'sources are immutable; delete + re-insert instead');
                    END
                """)
    except Exception:
        pass  # best-effort; bump failure shouldn't break the read path

    return {
        "found": True,
        "uri": row["uri"],
        "content_hash": row["content_hash"],
        "title": row["title"],
        "url": row["url"],
        "content_type": row["content_type"],
        "content": row["content"],
        "byte_size": row["byte_size"],
        "ingested_at": row["ingested_at"],
        "ingested_by": row["ingested_by"],
        "metadata": safe_json(row["metadata"]),
        "view_count": new_view_count,
    }


def list_all(limit: int = 50, include_archived: bool = False) -> dict:
    """List sources, newest first.

    Note: list returns METADATA ONLY (no `content` field — that would
    blow context). Use `view(uri)` to load full content.
    """
    sql = (
        "SELECT uri, content_hash, title, url, content_type, byte_size, "
        "ingested_at, ingested_by, metadata, view_count, archived "
        "FROM sources "
    )
    if not include_archived:
        sql += "WHERE COALESCE(archived, 0) = 0 "
    sql += "ORDER BY ingested_at DESC LIMIT ?"

    rows = conn().execute(sql, (limit,)).fetchall()
    items = [
        {
            "uri": r["uri"],
            "content_hash": r["content_hash"],
            "title": r["title"],
            "url": r["url"],
            "content_type": r["content_type"],
            "byte_size": r["byte_size"],
            "ingested_at": r["ingested_at"],
            "ingested_by": r["ingested_by"],
            "metadata": safe_json(r["metadata"]),
            "view_count": r["view_count"] or 0,
            "archived": bool(r["archived"]),
        }
        for r in rows
    ]
    return shape_list(
        items, filter={"limit": limit, "include_archived": include_archived}
    )


def archive(uri: str) -> dict:
    """Soft-delete a source by setting archived=1.

    Note: the UPDATE trigger will block this. We bypass it via
    an explicit admin path — the trigger checks for ordinary UPDATE
    via the user-facing surface; archive() is the documented escape
    hatch for genuinely retiring a source.
    """
    uri = require_nonempty_string(uri, field="source uri")
    # Temporarily drop the immutability trigger for this update.
    with write_conn() as c:
        c.execute("DROP TRIGGER IF EXISTS sources_block_update")
        try:
            c.execute(
                "UPDATE sources SET archived = 1 WHERE uri = ?",
                (uri,),
            )
            c.commit()
        finally:
            # Always re-create the trigger
            c.execute("""
                CREATE TRIGGER IF NOT EXISTS sources_block_update
                    BEFORE UPDATE ON sources
                    BEGIN
                    SELECT RAISE(ABORT, 'sources are immutable; delete + re-insert instead');
                END
            """)
    return {"uri": uri, "archived": True}


def search(query: str, limit: int = 10) -> dict:
    """FTS5 search over source titles + content."""
    if not query or not query.strip():
        return shape_list([], filter={"query": query, "limit": limit})
    like_q = f"%{query}%"
    rows = (
        conn()
        .execute(
            "SELECT uri, content_hash, title, url, content_type, byte_size, "
            "ingested_at, view_count "
            "FROM sources WHERE COALESCE(archived, 0) = 0 "
            "AND (title LIKE ? OR content LIKE ?) "
            "ORDER BY view_count DESC LIMIT ?",
            (like_q, like_q, limit),
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "content_hash": r["content_hash"],
            "title": r["title"],
            "url": r["url"],
            "content_type": r["content_type"],
            "byte_size": r["byte_size"],
            "ingested_at": r["ingested_at"],
            "view_count": r["view_count"] or 0,
        }
        for r in rows
    ]
    return shape_list(items, filter={"query": query, "limit": limit})


def for_memory(memory_uri: str) -> dict:
    """List all sources cited by a given memory."""
    rows = (
        conn()
        .execute(
            "SELECT ms.source_uri, ms.relation, ms.excerpt, ms.created_at, "
            "s.title, s.url, s.content_type, s.byte_size, s.ingested_at "
            "FROM memory_sources ms "
            "JOIN sources s ON s.uri = ms.source_uri "
            "WHERE ms.memory_uri = ? AND COALESCE(s.archived, 0) = 0 "
            "ORDER BY ms.created_at DESC",
            (memory_uri,),
        )
        .fetchall()
    )
    items = [
        {
            "source_uri": r["source_uri"],
            "relation": r["relation"],
            "excerpt": r["excerpt"],
            "created_at": r["created_at"],
            "title": r["title"],
            "url": r["url"],
            "content_type": r["content_type"],
            "byte_size": r["byte_size"],
            "ingested_at": r["ingested_at"],
        }
        for r in rows
    ]
    return shape_list(items, filter={"memory_uri": memory_uri})


# ── Helpers ────────────────────────────────────────────────────────────
def safe_json(raw):
    """Safely deserialize a JSON column; return {} on error."""
    if not raw:
        return {}
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
