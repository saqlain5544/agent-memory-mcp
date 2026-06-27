"""Snippets: re-usable code blocks (no embedding, no FTS5).

Each snippet has: uri, title, language, code, description, tags, source.
Idempotent on (title, language) — re-saving updates the existing row.

Distinct from memories because the unit is "code I might paste later",
not "insight I want to recall semantically".
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import coerce_tags, make_uri, slug
from ov_mcp.shapes import shape_item, shape_list, shape_search


def save(
    title: str,
    code: str,
    language: str = "text",
    description: str = "",
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict:
    """Save a code snippet. Idempotent on (title, language)."""
    if not title:
        raise ValueError("snippet title required")
    if not code:
        raise ValueError("snippet code required")
    language = (language or "text").strip().lower()
    tags = coerce_tags(tags)

    name = f"{language}-{slug(title)}"
    uri = make_uri("snippet", name)
    now = time.time()

    with write_conn() as c:
        existing = c.execute(
            "SELECT uri FROM snippets WHERE title=? AND language=?",
            (title, language),
        ).fetchone()
        if existing:
            uri = existing["uri"]
            c.execute(
                "UPDATE snippets SET code=?, description=?, tags=?, source=?, "
                "updated_at=strftime('%s','now'), archived=0 "
                "WHERE uri=?",
                (code, description, json.dumps(tags), source, uri),
            )
        else:
            c.execute(
                "INSERT INTO snippets (uri, title, language, code, description, tags, source) "
                "VALUES (?,?,?,?,?,?,?)",
                (uri, title, language, code, description, json.dumps(tags), source),
            )
        c.commit()
    return shape_item(
        type_="snippet",
        uri=uri,
        created_at=now,
        updated=bool(existing),
        title=title,
        language=language,
        tags=tags,
    )


def list_all(
    language: Optional[str] = None,
    tag: Optional[str] = None,
    limit: int = 50,
) -> dict:
    """Canonical list shape: `{items, total, filter}`."""
    c = conn()
    where = ["archived=0"]
    params: list = []
    if language:
        where.append("language=?")
        params.append(language)
    if tag:
        where.append("tags LIKE ?")
        params.append(f'%"{tag}"%')
    where_sql = " AND ".join(where)
    rows = c.execute(
        f"SELECT uri, title, language, code, description, tags, source, created_at "
        f"FROM snippets WHERE {where_sql} ORDER BY created_at DESC LIMIT ?",
        params + [limit],
    ).fetchall()
    items = [
        {
            "uri": r["uri"],
            "title": r["title"],
            "language": r["language"],
            "code": r["code"],
            "description": r["description"],
            "tags": json.loads(r["tags"]) if r["tags"] else [],
            "source": r["source"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return shape_list(items, filter={"language": language, "tag": tag, "limit": limit})


def search(
    query: str,
    language: Optional[str] = None,
    limit: int = 5,
) -> dict:
    """Canonical search shape: `{items, total, query, took_ms}`."""
    t0 = time.perf_counter()
    like = f"%{query}%"
    where = [
        "archived=0",
        "(title LIKE ? OR code LIKE ? OR description LIKE ? OR tags LIKE ?)",
    ]
    params: list = [like, like, like, like]
    if language:
        where.append("language=?")
        params.append(language)
    where_sql = " AND ".join(where)
    rows = (
        conn()
        .execute(
            f"SELECT uri, title, language, code, description, tags, source, created_at "
            f"FROM snippets WHERE {where_sql} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "title": r["title"],
            "language": r["language"],
            "code": r["code"],
            "description": r["description"],
            "tags": json.loads(r["tags"]) if r["tags"] else [],
            "source": r["source"],
            "created_at": r["created_at"],
            "score": 0.0,
        }
        for r in rows
    ]
    return shape_search(items, query=query, took_ms=(time.perf_counter() - t0) * 1000)


def delete(uri: str) -> dict:
    """Soft-delete a snippet by URI."""
    from ov_mcp.shapes import shape_delete

    with write_conn() as c:
        c.execute("UPDATE snippets SET archived=1 WHERE uri=?", (uri,))
        c.commit()
    return shape_delete(uri)


__all__ = ["save", "list_all", "search", "delete"]
