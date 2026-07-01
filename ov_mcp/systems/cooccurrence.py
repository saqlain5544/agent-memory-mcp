"""Co-occurrence index — cheap stand-in for a full knowledge graph.

Whenever a memory or file is saved with tags containing known entity
prefixes (see `ov_mcp.core.tag_schema`), this module records
`(entity, source_uri)` pairs in the `cooccurrence` table.

The graph is implicit:
  - Two memories are linked ↔ they share ≥1 entity row
  - Traversal = SQL JOIN, no graph DB
  - "All memories mentioning root X" = WHERE entity = 'quran:root:X'
  - "Neighbors of memory M" = JOIN on shared entities

Replaces supermemory's full knowledge graph (P1-P4 = ~1,400 lines) with
~150 lines of SQL — covers 60-70% of the value at 1/10th the complexity.
True multi-hop traversal can be added later via recursive CTE if needed.

Operations
----------
- `record(uri, tags, source_type)` — extract entities, INSERT OR IGNORE
- `query(entity, limit)`         — URIs that mention an entity
- `neighbors(uri, depth, limit)` — URIs sharing ≥1 entity (depth=1 hops)
- `entities_for_uri(uri)`        — reverse: entities linking TO a URI
- `top_entities(limit)`          — most-mentioned entities
- `clear_uri(uri)`               — drop all rows for a URI (on memory delete)

Wired into memories.save() and files.add() automatically. Call sites
don't need to invoke record() manually.
"""

from __future__ import annotations

import json
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.schema import cooccurrence as _co_table
from ov_mcp.core.tag_schema import extract_entities
from ov_mcp.shapes import shape_list, shape_search


# ============================================================================
# record — extract entities + persist
# ============================================================================


def record(uri: str, tags: list[str], source_type: str = "memory") -> int:
    """Record entity co-occurrences for a source URI. Returns count inserted.

    Idempotent: (entity, source_uri) is UNIQUE in the table. Calling
    record() twice for the same URI + tags is a no-op after the first.

    Freeform tags (no known prefix) are silently ignored — only entities
    become graph nodes.
    """
    entities = extract_entities(tags)
    if not entities:
        return 0
    with write_conn() as c:
        for entity in entities:
            c.execute(
                f"""
                INSERT OR IGNORE INTO {_co_table.name}
                    ({_co_table.c.entity}, {_co_table.c.source_uri},
                     {_co_table.c.source_type}, {_co_table.c.weight})
                VALUES (?, ?, ?, 1.0)
                """,
                (entity, uri, source_type),
            )
        c.commit()
    return len(entities)


def clear_uri(uri: str) -> int:
    """Drop all co-occurrence rows for a URI. Returns count deleted.

    Call when a memory is archived/deleted so the index doesn't dangle.
    """
    with write_conn() as c:
        cur = c.execute(
            f"DELETE FROM {_co_table.name} WHERE {_co_table.c.source_uri} = ?",
            (uri,),
        )
        c.commit()
        return cur.rowcount


# ============================================================================
# query — find URIs by entity
# ============================================================================


def query(entity: str, limit: int = 20) -> dict:
    """Find all URIs that mention an entity.

    Returns `{items, total, query, took_ms}` shape (canonical search).
    Each item: `{uri, source_type, weight, created_at}`.
    """
    c = conn()
    rows = c.execute(
        f"""
        SELECT {_co_table.c.source_uri} AS uri, {_co_table.c.source_type},
               {_co_table.c.weight}, {_co_table.c.created_at}
        FROM {_co_table.name}
        WHERE {_co_table.c.entity} = ?
        ORDER BY {_co_table.c.created_at} DESC
        LIMIT ?
        """,
        (entity, limit),
    ).fetchall()
    items = [dict(r) for r in rows]
    total_row = c.execute(
        f"SELECT COUNT(*) AS n FROM {_co_table.name} WHERE {_co_table.c.entity} = ?",
        (entity,),
    ).fetchone()
    return shape_search(items, query=entity, took_ms=0) | {"total": total_row["n"]}


# ============================================================================
# neighbors — URIs sharing ≥1 entity
# ============================================================================


def neighbors(
    uri: str,
    depth: int = 1,
    limit: int = 20,
    *,
    min_shared: int = 1,
) -> dict:
    """Find URIs that share ≥`min_shared` entities with `uri`.

    `depth` controls hop count. depth=1 = direct neighbors only.
    depth=2 = neighbors of neighbors. Implemented via recursive CTE.

    Returns `{items, total, query, took_ms}` shape. Each item:
    `{uri, shared_entities: [...], shared_count, depth}`.
    """
    if depth < 1:
        depth = 1
    if depth > 3:
        depth = 3  # safety cap; graph can explode beyond this

    c = conn()

    if depth == 1:
        # Single-hop: find URIs sharing entities with `uri`.
        rows = c.execute(
            f"""
            WITH my_entities AS (
                SELECT {_co_table.c.entity} FROM {_co_table.name}
                WHERE {_co_table.c.source_uri} = ?
            )
            SELECT
                co.{_co_table.c.source_uri} AS uri,
                co.{_co_table.c.source_type},
                COUNT(DISTINCT co.{_co_table.c.entity}) AS shared_count,
                GROUP_CONCAT(DISTINCT co.{_co_table.c.entity}) AS shared_entities
            FROM {_co_table.name} co
            JOIN my_entities me ON me.entity = co.{_co_table.c.entity}
            WHERE co.{_co_table.c.source_uri} != ?
            GROUP BY co.{_co_table.c.source_uri}
            HAVING COUNT(DISTINCT co.{_co_table.c.entity}) >= ?
            ORDER BY shared_count DESC, MAX(co.{_co_table.c.created_at}) DESC
            LIMIT ?
            """,
            (uri, uri, min_shared, limit),
        ).fetchall()
    else:
        # Multi-hop via recursive CTE. Each step: find neighbors of
        # already-reached URIs (excluding the seed). Cap at `depth` hops.
        # Cycle guard: track visited URIs in a string accumulator
        # (SQLite doesn't have arrays in recursive CTEs). The WHERE
        # clause filters out URIs already in the path.
        rows = c.execute(
            f"""
            WITH RECURSIVE walk(uri, depth, visited) AS (
                SELECT ?, 0, ? || ','
                UNION ALL
                SELECT co.{_co_table.c.source_uri}, w.depth + 1,
                       w.visited || co.{_co_table.c.source_uri} || ','
                FROM walk w
                JOIN {_co_table.name} co ON co.{_co_table.c.entity} IN (
                    SELECT {_co_table.c.entity} FROM {_co_table.name}
                    WHERE {_co_table.c.source_uri} = w.uri
                )
                WHERE w.depth < ?
                  AND co.{_co_table.c.source_uri} != ?
                  AND w.visited NOT LIKE '%' || co.{_co_table.c.source_uri} || ',%'
            )
            SELECT
                w.uri,
                COUNT(DISTINCT co.{_co_table.c.entity}) AS shared_count,
                GROUP_CONCAT(DISTINCT co.{_co_table.c.entity}) AS shared_entities,
                MIN(w.depth) AS depth
            FROM walk w
            JOIN {_co_table.name} co ON co.{_co_table.c.source_uri} = w.uri
            WHERE w.uri != ?
            GROUP BY w.uri
            HAVING COUNT(DISTINCT co.{_co_table.c.entity}) >= ?
            ORDER BY shared_count DESC
            LIMIT ?
            """,
            (uri, uri, depth, uri, uri, min_shared, limit),
        ).fetchall()

    items = []
    for r in rows:
        item = dict(r)
        # Parse shared_entities CSV into a list (sqlite GROUP_CONCAT)
        if item.get("shared_entities"):
            item["shared_entities"] = item["shared_entities"].split(",")
        else:
            item["shared_entities"] = []
        items.append(item)

    return {
        "items": items,
        "total": len(items),
        "query": uri,
        "depth": depth,
        "min_shared": min_shared,
    }


# ============================================================================
# entities_for_uri — reverse lookup
# ============================================================================


def entities_for_uri(uri: str) -> list[str]:
    """Return all entities that link to a given URI."""
    c = conn()
    rows = c.execute(
        f"SELECT {_co_table.c.entity} FROM {_co_table.name} "
        f"WHERE {_co_table.c.source_uri} = ? ORDER BY {_co_table.c.entity}",
        (uri,),
    ).fetchall()
    return [r["entity"] for r in rows]


# ============================================================================
# top_entities — most-mentioned entities
# ============================================================================


def top_entities(limit: int = 20) -> dict:
    """Return the most-mentioned entities (entity → URI count).

    Useful for `nav sidebar` style displays or for discovering which
    concepts dominate the corpus.

    Returns `{items, total}` shape. Each item:
    `{entity, n_sources, n_distinct_uris}`.
    """
    c = conn()
    rows = c.execute(
        f"""
        SELECT
            {_co_table.c.entity},
            COUNT(*) AS n_sources,
            COUNT(DISTINCT {_co_table.c.source_uri}) AS n_distinct_uris
        FROM {_co_table.name}
        GROUP BY {_co_table.c.entity}
        ORDER BY n_distinct_uris DESC, n_sources DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    items = [dict(r) for r in rows]
    return {
        "items": items,
        "total": len(items),
        "limit": limit,
    }


# ============================================================================
# stats — corpus-level summary
# ============================================================================


def stats() -> dict:
    """Corpus-level co-occurrence stats. Cheap (O(1) aggregates)."""
    c = conn()
    row = c.execute(
        f"""
        SELECT
            COUNT(*) AS n_edges,
            COUNT(DISTINCT {_co_table.c.entity}) AS n_entities,
            COUNT(DISTINCT {_co_table.c.source_uri}) AS n_uris
        FROM {_co_table.name}
        """
    ).fetchone()
    return dict(row)


__all__ = [
    "record",
    "clear_uri",
    "query",
    "neighbors",
    "entities_for_uri",
    "top_entities",
    "stats",
]
