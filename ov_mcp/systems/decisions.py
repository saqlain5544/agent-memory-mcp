"""Decisions: structured Architecture Decision Records (ADR).

Shape: Context / Options / Choice / Rationale / Status. Distinct from
memory(category=decision) which is freeform prose; these are first-class
structured records. Status follows the ADR lifecycle:
    proposed → accepted → (deprecated | superseded by <other_uri>)
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import (
    DECISION_STATUSES,
    coerce_tags,
    make_uri,
    slug,
)
from ov_mcp.core.schema import decisions as _decisions_table
from ov_mcp.shapes import shape_delete, shape_get, shape_item, shape_list, shape_search


def save(
    title: str,
    choice: str,
    options: Optional[list[str]] = None,
    context: str = "",
    rationale: str = "",
    owner: Optional[str] = None,
    status: str = "accepted",
    tags: Optional[list[str]] = None,
) -> dict:
    """Save a structured decision (ADR). Idempotent on title."""
    if not title or not choice:
        raise ValueError("decision title and choice required")
    if status not in DECISION_STATUSES:
        raise ValueError(f"status must be one of {DECISION_STATUSES}")
    options = options or []
    tags = coerce_tags(tags)
    name = slug(title)
    uri = make_uri("decision", name)
    now = time.time()

    with write_conn() as c:
        existing = c.execute(
            f"SELECT {_decisions_table.c.uri} FROM {_decisions_table.name} "
            f"WHERE {_decisions_table.c.title}=?",
            (title,),
        ).fetchone()
        if existing:
            uri = existing["uri"]
            c.execute(
                f"UPDATE {_decisions_table.name} SET "
                f"{_decisions_table.c.context}=?, {_decisions_table.c.options}=?, "
                f"{_decisions_table.c.choice}=?, {_decisions_table.c.rationale}=?, "
                f"{_decisions_table.c.owner}=?, {_decisions_table.c.status}=?, "
                f"{_decisions_table.c.tags}=?, "
                f"{_decisions_table.c.updated_at}=strftime('%s','now'), "
                f"{_decisions_table.c.archived}=0 "
                f"WHERE {_decisions_table.c.uri}=?",
                (
                    context,
                    json.dumps(options),
                    choice,
                    rationale,
                    owner,
                    status,
                    json.dumps(tags),
                    uri,
                ),
            )
        else:
            c.execute(
                f"INSERT INTO {_decisions_table.name} "
                f"({_decisions_table.c.uri}, {_decisions_table.c.title}, "
                f"{_decisions_table.c.context}, {_decisions_table.c.options}, "
                f"{_decisions_table.c.choice}, {_decisions_table.c.rationale}, "
                f"{_decisions_table.c.owner}, {_decisions_table.c.status}, "
                f"{_decisions_table.c.tags}) "
                f"VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    uri,
                    title,
                    context,
                    json.dumps(options),
                    choice,
                    rationale,
                    owner,
                    status,
                    json.dumps(tags),
                ),
            )
        c.commit()
    return shape_item(
        type_="decision",
        uri=uri,
        created_at=now,
        updated=bool(existing),
        title=title,
        choice=choice,
        status=status,
        tags=tags,
    )


def get(uri: str) -> dict:
    """Get a single decision by URI. Canonical `{uri, found, data}`."""
    row = (
        conn()
        .execute(
            f"SELECT {_decisions_table.c.uri}, {_decisions_table.c.title}, "
            f"{_decisions_table.c.context}, {_decisions_table.c.options}, "
            f"{_decisions_table.c.choice}, {_decisions_table.c.rationale}, "
            f"{_decisions_table.c.owner}, {_decisions_table.c.status}, "
            f"{_decisions_table.c.tags}, {_decisions_table.c.created_at}, "
            f"{_decisions_table.c.updated_at}, {_decisions_table.c.superseded_by} "
            f"FROM {_decisions_table.name} "
            f"WHERE {_decisions_table.c.uri}=? AND {_decisions_table.c.archived}=0",
            (uri,),
        )
        .fetchone()
    )
    if row is None:
        return shape_get(uri, None)
    return shape_get(
        uri,
        {
            "uri": row["uri"],
            "title": row["title"],
            "context": row["context"],
            "options": json.loads(row["options"]) if row["options"] else [],
            "choice": row["choice"],
            "rationale": row["rationale"],
            "owner": row["owner"],
            "status": row["status"],
            "tags": json.loads(row["tags"]) if row["tags"] else [],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "superseded_by": row["superseded_by"],  # sweep 4 fix
        },
    )


def list_all(
    status: Optional[str] = None,
    tag: Optional[str] = None,
    limit: int = 50,
) -> dict:
    """Canonical list shape: `{items, total, filter}`."""
    c = conn()
    where = [f"{_decisions_table.c.archived}=0"]
    params: list = []
    if status:
        where.append(f"{_decisions_table.c.status}=?")
        params.append(status)
    if tag:
        where.append(f"{_decisions_table.c.tags} LIKE ?")
        params.append(f'%"{tag}"%')
    where_sql = " AND ".join(where)
    rows = c.execute(
        f"SELECT {_decisions_table.c.uri}, {_decisions_table.c.title}, "
        f"{_decisions_table.c.choice}, {_decisions_table.c.status}, "
        f"{_decisions_table.c.owner}, {_decisions_table.c.tags}, "
        f"{_decisions_table.c.created_at} "
        f"FROM {_decisions_table.name} WHERE {where_sql} "
        f"ORDER BY {_decisions_table.c.created_at} DESC LIMIT ?",
        params + [limit],
    ).fetchall()
    items = [
        {
            "uri": r["uri"],
            "title": r["title"],
            "choice": r["choice"],
            "status": r["status"],
            "owner": r["owner"],
            "tags": json.loads(r["tags"]) if r["tags"] else [],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return shape_list(items, filter={"status": status, "tag": tag, "limit": limit})


def search(
    query: str,
    status: Optional[str] = None,
    limit: int = 5,
) -> dict:
    """Canonical search shape: `{items, total, query, took_ms}`."""
    t0 = time.perf_counter()
    like = f"%{query}%"
    where = [
        f"{_decisions_table.c.archived}=0",
        f"({_decisions_table.c.title} LIKE ? OR {_decisions_table.c.choice} LIKE ? "
        f"OR {_decisions_table.c.rationale} LIKE ? OR {_decisions_table.c.context} LIKE ?)",
    ]
    params: list = [like, like, like, like]
    if status:
        where.append(f"{_decisions_table.c.status}=?")
        params.append(status)
    where_sql = " AND ".join(where)
    rows = (
        conn()
        .execute(
            f"""
        SELECT {_decisions_table.c.uri}, {_decisions_table.c.title},
               {_decisions_table.c.choice}, {_decisions_table.c.rationale},
               {_decisions_table.c.status}, {_decisions_table.c.owner},
               {_decisions_table.c.tags}, {_decisions_table.c.created_at}
        FROM {_decisions_table.name} WHERE {where_sql}
        ORDER BY {_decisions_table.c.created_at} DESC LIMIT ?
        """,
            params + [limit],
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "title": r["title"],
            "choice": r["choice"],
            "rationale": r["rationale"],
            "status": r["status"],
            "owner": r["owner"],
            "tags": json.loads(r["tags"]) if r["tags"] else [],
            "created_at": r["created_at"],
            "score": 0.0,
        }
        for r in rows
    ]
    return shape_search(items, query=query, took_ms=(time.perf_counter() - t0) * 1000)


def update_status(uri: str, status: str, supersedes: Optional[str] = None) -> dict:
    """Move a decision through the ADR lifecycle."""
    if status not in DECISION_STATUSES:
        raise ValueError(f"status must be one of {DECISION_STATUSES}")
    with write_conn() as c:
        c.execute(
            f"UPDATE {_decisions_table.name} SET "
            f"{_decisions_table.c.status}=?, "
            f"{_decisions_table.c.updated_at}=strftime('%s','now') "
            f"WHERE {_decisions_table.c.uri}=?",
            (status, uri),
        )
        if supersedes:
            c.execute(
                f"UPDATE {_decisions_table.name} SET status='superseded', "
                f"{_decisions_table.c.superseded_by}=? "
                f"WHERE {_decisions_table.c.uri}=?",
                (uri, supersedes),
            )
        c.commit()
    return {"uri": uri, "status": status}


__all__ = ["save", "get", "list_all", "search", "update_status"]
