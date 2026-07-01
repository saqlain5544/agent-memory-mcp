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
from ov_mcp.core.schema import tasks as _tasks_table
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
            f"INSERT INTO {_tasks_table.name} "
            f"({_tasks_table.c.uri}, {_tasks_table.c.title}, "
            f"{_tasks_table.c.description}, {_tasks_table.c.owner}, "
            f"{_tasks_table.c.due_at}, {_tasks_table.c.priority}, "
            f"{_tasks_table.c.status}, {_tasks_table.c.tags}, "
            f"{_tasks_table.c.source}) "
            f"VALUES (?,?,?,?,?,?,?,?,?)",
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

    sets = [f"{_tasks_table.c.updated_at}=strftime('%s','now')"]
    params: list = []
    if status is not None:
        sets.append(f"{_tasks_table.c.status}=?")
        params.append(status)
        if status == "done":
            sets.append(f"{_tasks_table.c.completed_at}=strftime('%s','now')")
    if priority is not None:
        sets.append(f"{_tasks_table.c.priority}=?")
        params.append(priority)
    if title is not None:
        sets.append(f"{_tasks_table.c.title}=?")
        params.append(title)
    if description is not None:
        sets.append(f"{_tasks_table.c.description}=?")
        params.append(description)
    if due_at is not None:
        sets.append(f"{_tasks_table.c.due_at}=?")
        params.append(due_at)
    if owner is not None:
        sets.append(f"{_tasks_table.c.owner}=?")
        params.append(owner)

    params.append(uri)
    with write_conn() as c:
        if add_tags:
            existing = c.execute(
                f"SELECT {_tasks_table.c.tags} FROM {_tasks_table.name} "
                f"WHERE {_tasks_table.c.uri}=? AND {_tasks_table.c.archived}=0",
                (uri,),
            ).fetchone()
            if existing is None:
                raise ValueError(f"task not found: {uri}")
            current = json.loads(existing["tags"]) if existing["tags"] else []
            merged = list(dict.fromkeys(current + add_tags))
            sets.append(f"{_tasks_table.c.tags}=?")
            params.insert(-1, json.dumps(merged))
        c.execute(
            f"UPDATE {_tasks_table.name} SET {', '.join(sets)} "
            f"WHERE {_tasks_table.c.uri}=? AND {_tasks_table.c.archived}=0",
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
    where = [f"{_tasks_table.c.archived}=0"]
    params: list = []
    if status:
        where.append(f"{_tasks_table.c.status}=?")
        params.append(status)
    if priority:
        where.append(f"{_tasks_table.c.priority}=?")
        params.append(priority)
    if owner:
        where.append(f"{_tasks_table.c.owner}=?")
        params.append(owner)
    if tag:
        # Escape LIKE wildcards in user-controlled tag value
        safe_tag = tag.replace("%", "\\%").replace("_", "\\_")
        where.append(f"{_tasks_table.c.tags} LIKE ? ESCAPE '\\'")
        params.append(f'%"{safe_tag}"%')
    where_sql = " AND ".join(where)
    rows = c.execute(
        f"""
        SELECT {_tasks_table.c.uri}, {_tasks_table.c.title},
               {_tasks_table.c.description}, {_tasks_table.c.owner},
               {_tasks_table.c.due_at}, {_tasks_table.c.priority},
               {_tasks_table.c.status}, {_tasks_table.c.tags},
               {_tasks_table.c.source}, {_tasks_table.c.created_at},
               {_tasks_table.c.updated_at}, {_tasks_table.c.completed_at}
        FROM {_tasks_table.name} WHERE {where_sql}
        ORDER BY
          CASE {_tasks_table.c.priority}
            WHEN 'critical' THEN 0
            WHEN 'high'     THEN 1
            WHEN 'medium'   THEN 2
            WHEN 'low'      THEN 3
          END,
          COALESCE({_tasks_table.c.due_at}, 9999999999) ASC,
          {_tasks_table.c.created_at} ASC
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
            f"SELECT {_tasks_table.c.uri}, {_tasks_table.c.title}, "
            f"{_tasks_table.c.description}, {_tasks_table.c.owner}, "
            f"{_tasks_table.c.due_at}, {_tasks_table.c.priority}, "
            f"{_tasks_table.c.status}, {_tasks_table.c.tags}, "
            f"{_tasks_table.c.source}, {_tasks_table.c.created_at}, "
            f"{_tasks_table.c.updated_at}, {_tasks_table.c.completed_at} "
            f"FROM {_tasks_table.name} "
            f"WHERE {_tasks_table.c.uri}=? AND {_tasks_table.c.archived}=0",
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
        c.execute(
            f"UPDATE {_tasks_table.name} SET {_tasks_table.c.archived}=1 "
            f"WHERE {_tasks_table.c.uri}=?",
            (uri,),
        )
        c.commit()
    return shape_delete(uri)


def complete_bulk(uris: list[str]) -> dict:
    """Mark multiple tasks done in one transaction (sets status='done' + completed_at).

    Returns canonical `{succeeded, failed, total}`. Failed = not_found or already archived.
    """
    if not uris:
        return {"succeeded": 0, "failed": [], "total": 0}
    succeeded = 0
    failed: list[dict] = []
    now = time.time()
    with write_conn() as c:
        for uri in uris:
            try:
                cur = c.execute(
                    f"UPDATE {_tasks_table.name} SET "
                    f"{_tasks_table.c.status}='done', "
                    f"{_tasks_table.c.completed_at}=?, "
                    f"{_tasks_table.c.updated_at}=? "
                    f"WHERE {_tasks_table.c.uri}=? AND {_tasks_table.c.archived}=0 "
                    f"AND {_tasks_table.c.status} != 'done'",
                    (now, now, uri),
                )
                if cur.rowcount > 0:
                    succeeded += 1
                else:
                    failed.append({"uri": uri, "reason": "not_found_or_already_done"})
            except Exception as e:
                failed.append({"uri": uri, "reason": str(e)})
        c.commit()
    return {"succeeded": succeeded, "failed": failed, "total": len(uris)}


def delete_bulk(uris: list[str]) -> dict:
    """Soft-delete (archive) multiple tasks in one transaction.

    Returns canonical `{succeeded, failed, total}`.
    """
    if not uris:
        return {"succeeded": 0, "failed": [], "total": 0}
    succeeded = 0
    failed: list[dict] = []
    with write_conn() as c:
        for uri in uris:
            try:
                cur = c.execute(
                    f"UPDATE {_tasks_table.name} SET {_tasks_table.c.archived}=1 "
                    f"WHERE {_tasks_table.c.uri}=? AND {_tasks_table.c.archived}=0",
                    (uri,),
                )
                if cur.rowcount > 0:
                    succeeded += 1
                else:
                    failed.append(
                        {"uri": uri, "reason": "not_found_or_already_archived"}
                    )
            except Exception as e:
                failed.append({"uri": uri, "reason": str(e)})
        c.commit()
    return {"succeeded": succeeded, "failed": failed, "total": len(uris)}


__all__ = [
    "create",
    "update",
    "list_all",
    "get",
    "delete",
    "complete_bulk",
    "delete_bulk",
    "search",
]


def search(query: str, limit: int = 25) -> dict:
    """Search tasks by title + description using LIKE."""
    if not query or not query.strip():
        return _empty_search_result(query)
    c = conn()
    like_q = f"%{query}%"
    rows = c.execute(
        "SELECT t.uri, t.title, t.description, t.owner, t.priority, t.status, "
        "t.due_at, t.tags, t.source, t.created_at, "
        "COALESCE(t.updated_at, t.created_at) as updated_at, "
        "t.completed_at "
        "FROM tasks t "
        "WHERE COALESCE(t.archived,0)=0 "
        "AND (t.title LIKE ? OR t.description LIKE ?) "
        "ORDER BY t.created_at DESC LIMIT ?",
        (like_q, like_q, limit),
    ).fetchall()
    items = [_row_to_dict(r) for r in rows]
    return shape_list(items, filter={"query": query, "limit": limit})


def _fts5_query(q: str) -> str:
    import re

    safe = re.sub(r"[^\w\s-]", "", q)
    tokens = [t for t in safe.split() if t]
    if not tokens:
        return '""'
    return " OR ".join(f'"{t}"' for t in tokens)


def _empty_search_result(query: str) -> dict:
    return shape_list([], filter={"query": query, "limit": 0})
