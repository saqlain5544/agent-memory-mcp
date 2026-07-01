"""Auto-link on save (v3.1).

When a memory is saved, compute cosine similarity against all existing
memories in the same category. For each match above the threshold, create
a `memory_links` row with `relation_type='semantic'` and weight=cosine_sim.

Inspired by:
  - Mem0 v3 entity linking + multi-signal retrieval (April 2026)
  - Mnemon MAGMA four-graph model (temporal, entity, causal, semantic)
  - CompassMem event graph (Jan 2026)

Design decisions:
  - Threshold default 0.7 (configurable via env var)
  - Symmetric: if A→B semantic, B→A semantic too
  - Only links within same category (cross-category is rarer signal)
  - Skips archived memories
  - Skips memories older than LOOKBACK_SECONDS (default 90d) — don't link
    ancient memories just because they're semantically similar
  - Best-effort: failures don't break memory_save
"""

from __future__ import annotations

import os
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.embed import (
    EMBED_MODEL,
    cosine_sim,
    pack_vector,
    unpack_vector,
)


# Tunable thresholds. Override via env var AGENT_MEMORY_AUTO_LINK_THRESHOLD.
DEFAULT_AUTO_LINK_THRESHOLD = float(
    os.environ.get("AGENT_MEMORY_AUTO_LINK_THRESHOLD", "0.7")
)
DEFAULT_LOOKBACK_SECONDS = 90 * 86400  # 90 days


def auto_link_memory(
    memory_uri: str,
    embedding: list[float],
    category: str,
    *,
    threshold: float = DEFAULT_AUTO_LINK_THRESHOLD,
    lookback_seconds: int = DEFAULT_LOOKBACK_SECONDS,
    max_links: int = 5,
) -> dict:
    """Find semantically similar memories and create `semantic` links.

    Args:
      memory_uri: URI of the newly-saved memory
      embedding: the memory's embedding vector (1024-dim bge-m3)
      category: only compare against memories in this category
      threshold: cosine similarity threshold (default 0.7)
      lookback_seconds: only consider memories created within this window
      max_links: cap on number of links created per call

    Returns:
      {
        "links_created": N,
        "matches": [{uri, similarity}, ...],
      }
    """
    if not embedding:
        return {"links_created": 0, "matches": []}

    now = time.time()
    cutoff = now - lookback_seconds

    # Get candidate memories: same category, active, within lookback window,
    # have embeddings.
    candidates = (
        conn()
        .execute(
            "SELECT m.uri, e.vector "
            "FROM memories m "
            "JOIN embeddings e ON e.uri = m.uri "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE m.category = ? "
            "  AND m.uri != ? "
            "  AND COALESCE(c.archived, 0) = 0 "
            "  AND COALESCE(m.created_at, 0) >= ? "
            "  AND e.dim = ? "
            "ORDER BY m.created_at DESC LIMIT 200",
            (category, memory_uri, cutoff, len(embedding)),
        )
        .fetchall()
    )

    if not candidates:
        return {"links_created": 0, "matches": []}

    # Score each candidate
    scored = []
    for r in candidates:
        try:
            cand_vec = unpack_vector(r["vector"])
        except Exception:
            continue
        sim = cosine_sim(embedding, cand_vec)
        if sim >= threshold:
            scored.append((r["uri"], round(sim, 4)))

    # Sort by similarity desc, take top N
    scored.sort(key=lambda x: -x[1])
    scored = scored[:max_links]

    if not scored:
        return {"links_created": 0, "matches": []}

    # Create links (bidirectional, weighted by similarity)
    links_created = 0
    with write_conn() as c:
        for other_uri, sim in scored:
            try:
                # A → B: check first if (from_uri, to_uri, 'semantic') exists
                existing = c.execute(
                    "SELECT id, weight FROM memory_links "
                    "WHERE from_uri = ? AND to_uri = ? AND relation_type = 'semantic'",
                    (memory_uri, other_uri),
                ).fetchone()
                if existing:
                    # Update weight if new sim is higher
                    if sim > existing["weight"]:
                        c.execute(
                            "UPDATE memory_links SET weight = ? WHERE id = ?",
                            (sim, existing["id"]),
                        )
                else:
                    c.execute(
                        "INSERT INTO memory_links (from_uri, to_uri, relation, relation_type, weight, created_at) "
                        "VALUES (?, ?, ?, 'semantic', ?, ?)",
                        (memory_uri, other_uri, "auto_linked", sim, now),
                    )

                # B → A (symmetric)
                existing_b = c.execute(
                    "SELECT id, weight FROM memory_links "
                    "WHERE from_uri = ? AND to_uri = ? AND relation_type = 'semantic'",
                    (other_uri, memory_uri),
                ).fetchone()
                if existing_b:
                    if sim > existing_b["weight"]:
                        c.execute(
                            "UPDATE memory_links SET weight = ? WHERE id = ?",
                            (sim, existing_b["id"]),
                        )
                else:
                    c.execute(
                        "INSERT INTO memory_links (from_uri, to_uri, relation, relation_type, weight, created_at) "
                        "VALUES (?, ?, ?, 'semantic', ?, ?)",
                        (other_uri, memory_uri, "auto_linked", sim, now),
                    )

                links_created += 1
            except Exception:
                pass
        c.commit()

    return {
        "links_created": links_created,
        "matches": [{"uri": u, "similarity": s} for u, s in scored],
    }


def list_links(
    memory_uri: str,
    *,
    relation_type: Optional[str] = None,
    direction: str = "both",
    limit: int = 50,
) -> dict:
    """List typed links involving a memory.

    Args:
      memory_uri: the memory to query
      relation_type: filter by type (temporal/entity/causal/semantic)
      direction: 'out' (from_uri=memory), 'in' (to_uri=memory), 'both'

    Returns:
      {items: [{other_uri, relation, relation_type, weight, ...}], total: N}
    """
    where_parts = []
    params = []

    if direction == "out":
        where_parts.append("from_uri = ?")
        params.append(memory_uri)
    elif direction == "in":
        where_parts.append("to_uri = ?")
        params.append(memory_uri)
    else:  # 'both'
        where_parts.append("(from_uri = ? OR to_uri = ?)")
        params.extend([memory_uri, memory_uri])

    if relation_type:
        where_parts.append("relation_type = ?")
        params.append(relation_type)

    where_clause = " AND ".join(where_parts)
    params.append(limit)

    rows = (
        conn()
        .execute(
            f"SELECT from_uri, to_uri, relation, relation_type, weight, created_at "
            f"FROM memory_links "
            f"WHERE {where_clause} "
            f"ORDER BY created_at DESC LIMIT ?",
            params,
        )
        .fetchall()
    )
    items = [
        {
            "from_uri": r["from_uri"],
            "to_uri": r["to_uri"],
            "other_uri": r["to_uri"] if r["from_uri"] == memory_uri else r["from_uri"],
            "relation": r["relation"],
            "relation_type": r["relation_type"],
            "weight": r["weight"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return {"items": items, "total": len(items), "memory_uri": memory_uri}
