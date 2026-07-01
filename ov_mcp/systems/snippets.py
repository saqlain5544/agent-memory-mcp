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
from ov_mcp.core.schema import snippets as _snippets_table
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
            f"SELECT {_snippets_table.c.uri} FROM {_snippets_table.name} "
            f"WHERE {_snippets_table.c.title}=? AND {_snippets_table.c.language}=?",
            (title, language),
        ).fetchone()
        if existing:
            uri = existing["uri"]
            c.execute(
                f"UPDATE {_snippets_table.name} SET "
                f"{_snippets_table.c.code}=?, {_snippets_table.c.description}=?, "
                f"{_snippets_table.c.tags}=?, {_snippets_table.c.source}=?, "
                f"{_snippets_table.c.updated_at}=strftime('%s','now'), "
                f"{_snippets_table.c.archived}=0 "
                f"WHERE {_snippets_table.c.uri}=?",
                (code, description, json.dumps(tags), source, uri),
            )
        else:
            c.execute(
                f"INSERT INTO {_snippets_table.name} "
                f"({_snippets_table.c.uri}, {_snippets_table.c.title}, "
                f"{_snippets_table.c.language}, {_snippets_table.c.code}, "
                f"{_snippets_table.c.description}, {_snippets_table.c.tags}, "
                f"{_snippets_table.c.source}) "
                f"VALUES (?,?,?,?,?,?,?)",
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
    where = [f"{_snippets_table.c.archived}=0"]
    params: list = []
    if language:
        where.append(f"{_snippets_table.c.language}=?")
        params.append(language)
    if tag:
        safe_tag = tag.replace("%", "\\%").replace("_", "\\_")
        where.append(f"{_snippets_table.c.tags} LIKE ? ESCAPE '\\'")
        params.append(f'%"{safe_tag}"%')
    where_sql = " AND ".join(where)
    rows = c.execute(
        f"SELECT {_snippets_table.c.uri}, {_snippets_table.c.title}, "
        f"{_snippets_table.c.language}, {_snippets_table.c.code}, "
        f"{_snippets_table.c.description}, {_snippets_table.c.tags}, "
        f"{_snippets_table.c.source}, {_snippets_table.c.created_at} "
        f"FROM {_snippets_table.name} WHERE {where_sql} "
        f"ORDER BY {_snippets_table.c.created_at} DESC LIMIT ?",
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
        f"{_snippets_table.c.archived}=0",
        f"({_snippets_table.c.title} LIKE ? OR {_snippets_table.c.code} LIKE ? "
        f"OR {_snippets_table.c.description} LIKE ? OR {_snippets_table.c.tags} LIKE ?)",
    ]
    params: list = [like, like, like, like]
    if language:
        where.append(f"{_snippets_table.c.language}=?")
        params.append(language)
    where_sql = " AND ".join(where)
    rows = (
        conn()
        .execute(
            f"SELECT {_snippets_table.c.uri}, {_snippets_table.c.title}, "
            f"{_snippets_table.c.language}, {_snippets_table.c.code}, "
            f"{_snippets_table.c.description}, {_snippets_table.c.tags}, "
            f"{_snippets_table.c.source}, {_snippets_table.c.created_at} "
            f"FROM {_snippets_table.name} WHERE {where_sql} "
            f"ORDER BY {_snippets_table.c.created_at} DESC LIMIT ?",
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
        c.execute(
            f"UPDATE {_snippets_table.name} SET {_snippets_table.c.archived}=1 "
            f"WHERE {_snippets_table.c.uri}=?",
            (uri,),
        )
        c.commit()
    return shape_delete(uri)


__all__ = ["save", "list_all", "search", "delete"]
