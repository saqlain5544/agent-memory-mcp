"""Tasks: persistent todos with priority / due_at / status.

Cross-session todo list. Tasks survive boundaries; surfaced via
list_all(status='pending') at session start. Owner/priority/status let
agents and humans coordinate.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import (
    TASK_PRIORITIES,
    TASK_STATUSES,
    coerce_tags,
    make_uri,
    normalize_due_at,
    normalize_priority,
    require_nonempty_string,
    slug,
)
from ov_mcp.shapes import shape_delete, shape_get, shape_item, shape_list


def create(
    title: str,
    description: str = "",
    owner: Optional[str] = None,
    due_at: Optional[float] = None,
    priority: str = "medium",
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict:
    title = require_nonempty_string(title, field="task title")
    priority = normalize_priority(priority)
    if priority not in TASK_PRIORITIES:
        raise ValueError(f"priority must be one of {TASK_PRIORITIES}")
    due_at = normalize_due_at(due_at)
    tags = coerce_tags(tags)

    name = f"{int(time.time() * 1000)}-{slug(title)}"
    uri = make_uri("task", name)
    now = time.time()

    with write_conn() as c:
        c.execute(
            "INSERT INTO tasks "
            "(uri, title, description, owner, due_at, priority, status, tags, source) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                uri,
                title,
                description,
                owner,
                due_at,
                priority,
                "pending",
                json.dumps(tags),
                source,
            ),
        )
        c.commit()
    return shape_item(
        type_="task",
        uri=uri,
        created_at=now,
        updated=False,
        title=title,
        priority=priority,
        status="pending",
        tags=tags,
    )


def update(
    uri: str,
    status: Optional[str] = None,
    priority: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    due_at: Optional[float] = None,
    owner: Optional[str] = None,
    add_tags: Optional[list[str]] = None,
) -> dict:
    """Partial-update. Pass only the fields to change.

    Setting status='done' auto-stamps completed_at.
    """
    if status is not None and status not in TASK_STATUSES:
        raise ValueError(f"status must be one of {TASK_STATUSES}")
    if priority is not None:
        priority = normalize_priority(priority)
        if priority not in TASK_PRIORITIES:
            raise ValueError(f"priority must be one of {TASK_PRIORITIES}")
    if due_at is not None:
        due_at = normalize_due_at(due_at)

    sets = ["updated_at=strftime('%s','now')"]
    params: list = []
    if status is not None:
        sets.append("status=?")
        params.append(status)
        if status == "done":
            sets.append("completed_at=strftime('%s','now')")
    if priority is not None:
        sets.append("priority=?")
        params.append(priority)
    if title is not None:
        sets.append("title=?")
        params.append(title)
    if description is not None:
        sets.append("description=?")
        params.append(description)
    if due_at is not None:
        sets.append("due_at=?")
        params.append(due_at)
    if owner is not None:
        sets.append("owner=?")
        params.append(owner)

    params.append(uri)
    with write_conn() as c:
        if add_tags:
            existing = c.execute(
                "SELECT tags FROM tasks WHERE uri=? AND archived=0", (uri,)
            ).fetchone()
            if existing is None:
                raise ValueError(f"task not found: {uri}")
            current = json.loads(existing["tags"]) if existing["tags"] else []
            merged = list(dict.fromkeys(current + add_tags))
            sets.append("tags=?")
            params.insert(-1, json.dumps(merged))
        c.execute(
            f"UPDATE tasks SET {', '.join(sets)} WHERE uri=? AND archived=0",
            params,
        )
        c.commit()
    return {"uri": uri, "updated": True}


def list_all(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    owner: Optional[str] = None,
    tag: Optional[str] = None,
    limit: int = 50,
) -> dict:
    """Canonical list shape: `{items, total, filter}`.

    Default order: priority (critical first), then due_at, then created.
    """
    c = conn()
    where = ["archived=0"]
    params: list = []
    if status:
        where.append("status=?")
        params.append(status)
    if priority:
        where.append("priority=?")
        params.append(priority)
    if owner:
        where.append("owner=?")
        params.append(owner)
    if tag:
        where.append("tags LIKE ?")
        params.append(f'%"{tag}"%')
    where_sql = " AND ".join(where)
    rows = c.execute(
        f"""
        SELECT uri, title, description, owner, due_at, priority, status,
               tags, source, created_at, updated_at, completed_at
        FROM tasks WHERE {where_sql}
        ORDER BY
          CASE priority
            WHEN 'critical' THEN 0
            WHEN 'high'     THEN 1
            WHEN 'medium'   THEN 2
            WHEN 'low'      THEN 3
          END,
          COALESCE(due_at, 9999999999) ASC,
          created_at ASC
        LIMIT ?
        """,
        params + [limit],
    ).fetchall()
    items = [_row_to_dict(r) for r in rows]
    return shape_list(
        items,
        filter={
            "status": status,
            "priority": priority,
            "owner": owner,
            "tag": tag,
            "limit": limit,
        },
    )


def _row_to_dict(r: sqlite3.Row) -> dict:
    return {
        "uri": r["uri"],
        "title": r["title"],
        "description": r["description"],
        "owner": r["owner"],
        "due_at": r["due_at"],
        "priority": r["priority"],
        "status": r["status"],
        "tags": json.loads(r["tags"]) if r["tags"] else [],
        "source": r["source"],
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
        "completed_at": r["completed_at"],
    }


def get(uri: str) -> dict:
    """Get a single task by URI. Canonical `{uri, found, data}`."""
    row = (
        conn()
        .execute(
            "SELECT uri, title, description, owner, due_at, priority, status, "
            "tags, source, created_at, updated_at, completed_at "
            "FROM tasks WHERE uri=? AND archived=0",
            (uri,),
        )
        .fetchone()
    )
    if row is None:
        return shape_get(uri, None)
    return shape_get(uri, _row_to_dict(row))


def delete(uri: str) -> dict:
    """Soft-delete (archive) a task by URI."""
    with write_conn() as c:
        c.execute("UPDATE tasks SET archived=1 WHERE uri=?", (uri,))
        c.commit()
    return shape_delete(uri)


__all__ = ["create", "update", "list_all", "get", "delete"]
