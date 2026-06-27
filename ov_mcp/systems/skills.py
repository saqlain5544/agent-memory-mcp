"""Skills: procedural knowledge with triggers (FTS5 + cosine rerank).

Each skill has a unique `name` (no URI). Triggers are keywords that
automatically suggest when a skill is relevant. Skills use the same
hybrid FTS5+vector search as memories (slower path, same algorithm).
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import (
    all_skill_candidates,
    conn,
    fts5_skill_candidates,
    write_conn,
)
from ov_mcp.core.embed import (
    EMBED_CONTENT_CAP,
    EMBED_MODEL,
    cosine_sim,
    embed_cached,
    pack_vector,
    unpack_vector,
)
from ov_mcp.core.normalize import (
    coerce_tags,
    make_uri,
    require_nonempty_string,
)
from ov_mcp.shapes import shape_item, shape_list, shape_search


def save(
    name: str,
    content: str,
    triggers: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict:
    name = require_nonempty_string(name, field="skill name")
    safe = name.replace("/", "_").replace("..", "_").strip()
    if not safe:
        raise ValueError("skill name cannot be empty")
    triggers = coerce_tags(triggers)
    description = content.split("\n", 1)[0].strip()[:200]

    # Truncate for embedding; same cap as memories
    embed_text = (
        content
        if len(content) <= EMBED_CONTENT_CAP
        else content[:EMBED_CONTENT_CAP] + "…[truncated]"
    )
    vec = embed_cached(embed_text)
    now = time.time()

    with write_conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO skills "
            "(name, content, description, triggers, source) "
            "VALUES (?,?,?,?,?)",
            (safe, content, description, json.dumps(triggers), source),
        )
        c.execute(
            "INSERT OR REPLACE INTO embeddings (uri, vector, dim, model) "
            "VALUES (?,?,?,?)",
            (make_uri("skill", safe), pack_vector(vec), len(vec), EMBED_MODEL),
        )
        c.commit()
    return shape_item(
        type_="skill",
        uri=make_uri("skill", safe),
        created_at=now,
        updated=False,
        name=safe,
        triggers=triggers,
    )


def list_all() -> dict:
    """Canonical list shape: `{items, total, filter}`."""
    rows = (
        conn()
        .execute(
            "SELECT name, content, description, triggers, source, created_at "
            "FROM skills ORDER BY name ASC"
        )
        .fetchall()
    )
    items = [
        {
            "name": r["name"],
            "content": r["content"],
            "description": r["description"],
            "triggers": json.loads(r["triggers"]) if r["triggers"] else [],
            "source": r["source"],
            "created_at": r["created_at"],
            "uri": make_uri("skill", r["name"]),
        }
        for r in rows
    ]
    return shape_list(items, filter={})


def view(name: str) -> dict:
    """Get a single skill by name. Canonical `{uri, found, data}`."""
    from ov_mcp.shapes import shape_get

    row = (
        conn()
        .execute(
            "SELECT name, content, description, triggers, source, created_at "
            "FROM skills WHERE name=?",
            (name,),
        )
        .fetchone()
    )
    if row is None:
        return shape_get(make_uri("skill", name), None)
    return shape_get(
        make_uri("skill", row["name"]),
        {
            "name": row["name"],
            "content": row["content"],
            "description": row["description"],
            "triggers": json.loads(row["triggers"]) if row["triggers"] else [],
            "source": row["source"],
            "created_at": row["created_at"],
        },
    )


def delete(name: str) -> dict:
    """Delete a skill (hard delete — no audit trail needed)."""
    from ov_mcp.shapes import shape_delete

    with write_conn() as c:
        c.execute("DELETE FROM embeddings WHERE uri=?", (make_uri("skill", name),))
        c.execute("DELETE FROM skills WHERE name=?", (name,))
        c.commit()
    return shape_delete(make_uri("skill", name), status="deleted")


def search(query: str, limit: int = 5) -> dict:
    """Hybrid FTS5+vector search. Canonical `{items, total, query, took_ms}`.

    Empty query → returns recent skills.
    """
    t0 = time.perf_counter()

    if not query or not query.strip():
        recent = list_all()
        items = recent["items"][:limit]
        return shape_search(
            items,
            query=query,
            took_ms=(time.perf_counter() - t0) * 1000,
            total=len(items),
        )

    candidates = fts5_skill_candidates(query, k=max(limit * 4, 20))
    if len(candidates) < 2:
        candidates = all_skill_candidates()

    if not candidates:
        return shape_search([], query=query, took_ms=(time.perf_counter() - t0) * 1000)

    query_vec = embed_cached(query)
    scored: list[tuple[float, dict]] = []
    for c in candidates:
        emb_row = (
            conn()
            .execute("SELECT vector FROM embeddings WHERE uri=?", (c["uri"],))
            .fetchone()
        )
        if emb_row is None:
            continue
        c["score"] = cosine_sim(query_vec, unpack_vector(emb_row["vector"]))
        scored.append((c["score"], c))

    scored.sort(key=lambda t: t[0], reverse=True)
    top = [c for _, c in scored[:limit]]
    return shape_search(top, query=query, took_ms=(time.perf_counter() - t0) * 1000)


__all__ = ["save", "list_all", "view", "delete", "search"]
