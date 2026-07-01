"""Bookmarks: URL + title + description + tags + semantic embedding.

Each bookmark has: uri, url, title, description, tags, source, embedding.
Idempotent on URL — re-saving updates the existing row + embedding.

Distinct from memories because the unit is "URL I want to find later"
not "insight I want to recall semantically". But bookmarks ARE semantically
indexed so memory_recall can surface them when relevant.
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.embed import (
    EMBED_CONTENT_CAP,
    EMBED_MODEL,
    cosine_sim,
    embed_cached,
    pack_vector,
    unpack_vector,
)
from ov_mcp.core.normalize import coerce_tags, make_uri, name_from_url
from ov_mcp.core.schema import bookmarks as _bookmarks_table, embeddings as _emb_table
from ov_mcp.shapes import shape_delete, shape_item, shape_list, shape_search


def _embed_text(title: str, description: str, tags: list[str]) -> str:
    """Build embed input: title + description + tags, capped at EMBED_CONTENT_CAP."""
    parts = [title or "", description or "", " ".join(tags or [])]
    text = " ".join(p.strip() for p in parts if p and p.strip())
    if len(text) > EMBED_CONTENT_CAP:
        text = text[:EMBED_CONTENT_CAP] + "…[truncated]"
    return text


def _save_embedding(c, uri: str, embed_text: str) -> None:
    """Generate and store embedding for a bookmark."""
    vec = embed_cached(embed_text)
    c.execute(
        f"INSERT OR REPLACE INTO {_emb_table.name} "
        f"({_emb_table.c.uri}, {_emb_table.c.vector}, "
        f"{_emb_table.c.dim}, {_emb_table.c.model}) VALUES (?,?,?,?)",
        (uri, pack_vector(vec), len(vec), EMBED_MODEL),
    )


def save(
    url: str,
    title: str,
    description: str = "",
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict:
    """Save a URL bookmark. Idempotent on URL — re-saving updates fields + embedding."""
    if not url or not url.startswith(("http://", "https://")):
        raise ValueError(f"bookmark url must be http(s); got {url!r}")
    if not title:
        raise ValueError("bookmark title required")
    tags = coerce_tags(tags)

    uri = make_uri("bookmark", name_from_url(url))
    now = time.time()
    embed_text = _embed_text(title, description, tags)

    with write_conn() as c:
        existing = c.execute(
            f"SELECT {_bookmarks_table.c.uri} FROM {_bookmarks_table.name} "
            f"WHERE {_bookmarks_table.c.url} = ?",
            (url,),
        ).fetchone()
        if existing:
            uri = existing["uri"]
            c.execute(
                f"UPDATE {_bookmarks_table.name} SET "
                f"{_bookmarks_table.c.title}=?, {_bookmarks_table.c.description}=?, "
                f"{_bookmarks_table.c.tags}=?, {_bookmarks_table.c.source}=?, "
                f"{_bookmarks_table.c.updated_at}=strftime('%s','now'), "
                f"{_bookmarks_table.c.archived}=0 WHERE {_bookmarks_table.c.url}=?",
                (title, description, json.dumps(tags), source, url),
            )
        else:
            c.execute(
                f"INSERT INTO {_bookmarks_table.name} "
                f"({_bookmarks_table.c.uri}, {_bookmarks_table.c.url}, "
                f"{_bookmarks_table.c.title}, {_bookmarks_table.c.description}, "
                f"{_bookmarks_table.c.tags}, {_bookmarks_table.c.source}) "
                f"VALUES (?,?,?,?,?,?)",
                (uri, url, title, description, json.dumps(tags), source),
            )
        _save_embedding(c, uri, embed_text)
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
        safe_tag = tag.replace("%", "\\%").replace("_", "\\_")
        rows = c.execute(
            f"SELECT {_bookmarks_table.c.uri}, {_bookmarks_table.c.url}, "
            f"{_bookmarks_table.c.title}, {_bookmarks_table.c.description}, "
            f"{_bookmarks_table.c.tags}, {_bookmarks_table.c.source}, "
            f"{_bookmarks_table.c.created_at} "
            f"FROM {_bookmarks_table.name} "
            f"WHERE {_bookmarks_table.c.archived}=0 AND {_bookmarks_table.c.tags} LIKE ? ESCAPE '\\' "
            f"ORDER BY {_bookmarks_table.c.created_at} DESC LIMIT ?",
            (f'%"{safe_tag}"%', limit),
        ).fetchall()
    else:
        rows = c.execute(
            f"SELECT {_bookmarks_table.c.uri}, {_bookmarks_table.c.url}, "
            f"{_bookmarks_table.c.title}, {_bookmarks_table.c.description}, "
            f"{_bookmarks_table.c.tags}, {_bookmarks_table.c.source}, "
            f"{_bookmarks_table.c.created_at} "
            f"FROM {_bookmarks_table.name} "
            f"WHERE {_bookmarks_table.c.archived}=0 "
            f"ORDER BY {_bookmarks_table.c.created_at} DESC LIMIT ?",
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
    """Canonical search shape: `{items, total, query, took_ms}`.

    Merges LIKE substring hits with cosine-semantic hits; final score per item
    is the max of the two. Deduplicates by uri. Embedding errors are swallowed
    so the LIKE path still works if the worker is down.
    """
    t0 = time.perf_counter()
    like = f"%{query}%"
    c = conn()

    # LIKE path — cheap, substring match across all text fields
    like_rows = c.execute(
        f"SELECT {_bookmarks_table.c.uri}, {_bookmarks_table.c.url}, "
        f"{_bookmarks_table.c.title}, {_bookmarks_table.c.description}, "
        f"{_bookmarks_table.c.tags}, {_bookmarks_table.c.source}, "
        f"{_bookmarks_table.c.created_at} "
        f"FROM {_bookmarks_table.name} "
        f"WHERE {_bookmarks_table.c.archived}=0 "
        f"  AND ({_bookmarks_table.c.url} LIKE ? OR {_bookmarks_table.c.title} LIKE ? "
        f"       OR {_bookmarks_table.c.description} LIKE ? OR {_bookmarks_table.c.tags} LIKE ?) "
        f"ORDER BY {_bookmarks_table.c.created_at} DESC LIMIT ?",
        (like, like, like, like, max(limit * 3, 15)),
    ).fetchall()

    # Semantic path — embed query, cosine against bookmark embeddings
    sem_scored: list[tuple[float, dict]] = []
    try:
        qvec = embed_cached(query)
        sem_rows = c.execute(
            "SELECT b.uri, b.url, b.title, b.description, b.tags, b.source, "
            "       b.created_at, e.vector "
            "FROM bookmarks b JOIN embeddings e ON e.uri = b.uri "
            "WHERE b.archived=0"
        ).fetchall()
        for r in sem_rows:
            sim = cosine_sim(qvec, unpack_vector(r["vector"]))
            sem_scored.append((sim, dict(r)))
        sem_scored.sort(key=lambda x: -x[0])
        sem_scored = sem_scored[: max(limit * 3, 15)]
    except Exception:
        # Embedding worker unavailable — LIKE path still works
        sem_scored = []

    # Merge by uri; final score = max(like_score, sem_score)
    qlow = query.lower()
    merged: dict[str, dict] = {}
    for r in like_rows:
        score = 0.4
        if qlow in (r["title"] or "").lower():
            score = 0.85
        if qlow in (r["description"] or "").lower():
            score = max(score, 0.7)
        merged[r["uri"]] = {**dict(r), "score": score}
    for sim, r in sem_scored:
        u = r["uri"]
        row = {k: v for k, v in r.items() if k != "vector"}
        if u in merged:
            merged[u]["score"] = max(merged[u]["score"], sim)
        else:
            row["score"] = sim
            merged[u] = row

    items = []
    for v in merged.values():
        v["tags"] = json.loads(v["tags"]) if v.get("tags") else []
        items.append(v)
    items.sort(key=lambda x: -x["score"])
    items = items[:limit]

    return shape_search(items, query=query, took_ms=(time.perf_counter() - t0) * 1000)


def delete(uri: str) -> dict:
    """Soft-delete (archive) a bookmark by URI. Also drops its embedding."""
    with write_conn() as c:
        c.execute(
            f"UPDATE {_bookmarks_table.name} SET {_bookmarks_table.c.archived}=1 "
            f"WHERE {_bookmarks_table.c.uri}=?",
            (uri,),
        )
        c.execute(
            f"DELETE FROM {_emb_table.name} WHERE {_emb_table.c.uri}=?",
            (uri,),
        )
        c.commit()
    return shape_delete(uri)


def backfill_embeddings() -> dict:
    """One-shot: generate embeddings for all active bookmarks that lack one.

    Returns counts. Safe to re-run — skips rows that already have an embedding.
    """
    c = conn()
    rows = c.execute(
        "SELECT b.uri, b.title, b.description, b.tags FROM bookmarks b "
        "LEFT JOIN embeddings e ON e.uri = b.uri "
        "WHERE b.archived=0 AND e.uri IS NULL"
    ).fetchall()
    if not rows:
        return {"backfilled": 0, "skipped": 0}

    backfilled = 0
    failed = 0
    with write_conn() as wc:
        for r in rows:
            try:
                tags = json.loads(r["tags"]) if r["tags"] else []
                embed_text = _embed_text(r["title"] or "", r["description"] or "", tags)
                _save_embedding(wc, r["uri"], embed_text)
                backfilled += 1
            except Exception:
                failed += 1
        wc.commit()
    return {"backfilled": backfilled, "failed": failed, "total_active": len(rows)}


__all__ = ["save", "list_all", "search", "delete", "backfill_embeddings"]
