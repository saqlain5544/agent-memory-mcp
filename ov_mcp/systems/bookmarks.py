"""Bookmarks: indexical URLs (no embedding, no FTS5).

Each bookmark has: uri, url, title, description, tags, source. Idempotent
on URL — re-saving updates the existing row instead of inserting.

Distinct from memories because the unit is "URL I want to find later"
not "insight I want to recall semantically".
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import coerce_tags, make_uri, name_from_url
from ov_mcp.shapes import shape_delete, shape_item, shape_list, shape_search


def save(
    url: str,
    title: str,
    description: str = "",
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict:
    """Save a URL bookmark. Idempotent on URL — re-saving updates fields."""
    if not url or not url.startswith(("http://", "https://")):
        raise ValueError(f"bookmark url must be http(s); got {url!r}")
    if not title:
        raise ValueError("bookmark title required")
    tags = coerce_tags(tags)

    uri = make_uri("bookmark", name_from_url(url))
    now = time.time()

    with write_conn() as c:
        existing = c.execute(
            "SELECT uri FROM bookmarks WHERE url = ?", (url,)
        ).fetchone()
        if existing:
            uri = existing["uri"]
            c.execute(
                "UPDATE bookmarks SET title=?, description=?, tags=?, source=?, "
                "updated_at=strftime('%s','now'), archived=0 WHERE url=?",
                (title, description, json.dumps(tags), source, url),
            )
        else:
            c.execute(
                "INSERT INTO bookmarks (uri, url, title, description, tags, source) "
                "VALUES (?,?,?,?,?,?)",
                (uri, url, title, description, json.dumps(tags), source),
            )
        c.commit()
    return shape_item(
        type_="bookmark",
        uri=uri,
        created_at=now,
        updated=bool(existing),
        url=url,
        title=title,
        description=description,
        tags=tags,
    )


def list_all(tag: Optional[str] = None, limit: int = 50) -> dict:
    """Canonical list shape: `{items, total, filter}`."""
    c = conn()
    if tag:
        rows = c.execute(
            "SELECT uri, url, title, description, tags, source, created_at "
            "FROM bookmarks WHERE archived=0 AND tags LIKE ? "
            "ORDER BY created_at DESC LIMIT ?",
            (f'%"{tag}"%', limit),
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT uri, url, title, description, tags, source, created_at "
            "FROM bookmarks WHERE archived=0 "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    items = [
        {
            "uri": r["uri"],
            "url": r["url"],
            "title": r["title"],
            "description": r["description"],
            "tags": json.loads(r["tags"]) if r["tags"] else [],
            "source": r["source"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return shape_list(items, filter={"tag": tag, "limit": limit})


def search(query: str, limit: int = 5) -> dict:
    """Canonical search shape: `{items, total, query, took_ms}`."""
    t0 = time.perf_counter()
    like = f"%{query}%"
    rows = (
        conn()
        .execute(
            "SELECT uri, url, title, description, tags, source, created_at "
            "FROM bookmarks "
            "WHERE archived=0 "
            "  AND (url LIKE ? OR title LIKE ? OR description LIKE ? OR tags LIKE ?) "
            "ORDER BY created_at DESC LIMIT ?",
            (like, like, like, like, limit),
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "url": r["url"],
            "title": r["title"],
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
    """Soft-delete (archive) a bookmark by URI."""
    with write_conn() as c:
        c.execute("UPDATE bookmarks SET archived=1 WHERE uri=?", (uri,))
        c.commit()
    return shape_delete(uri)


__all__ = ["save", "list_all", "search", "delete"]
