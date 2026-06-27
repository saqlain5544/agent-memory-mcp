"""Memory system: semantic text + FTS5 + dedupe-on-write.

Each memory has: uri, category, content (text), tags, source, embedding,
confidence, recall_count, archived. Dedupe is two-layer:
  1. content_hash exact-match (O(log n) via index, no embedding)
  2. cosine ≥ 0.92 over the 50 most recent in category

Both layers bump confidence + merge tags instead of inserting a duplicate.

Cross-cutting search across all 5 memory systems is in
`ov_mcp.systems.cross_search` (memory_recall).
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import (
    all_candidates,
    conn,
    fts5_candidates,
    write_conn,
)
from ov_mcp.core.embed import (
    EMBED_CONTENT_CAP,
    EMBED_MODEL,
    content_hash,
    cosine_sim,
    embed_cached,
    pack_vector,
    unpack_vector,
)
from ov_mcp.core.normalize import (
    coerce_tags,
    make_uri,
    normalize_category,
    require_nonempty_string,
    validate_capture_pattern,
)
from ov_mcp.shapes import shape_item, shape_list, shape_search


# ============================================================================
# save_memory — the hot path
# ============================================================================


def save(
    category: str,
    content: str,
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
    *,
    dedupe_threshold: float = 0.92,
    allow_duplicate: bool = False,
) -> dict:
    """Save a memory. Returns canonical item shape.

    Dedupe-on-write: cheap hash check first (no embedding), then cosine
    rerank if hash misses. Set `allow_duplicate=True` to bypass dedupe.
    """
    # Edge case validation (fail fast, BEFORE expensive work)
    if not category or "/" in category or ".." in category:
        raise ValueError(f"invalid category: {category!r}")
    category = normalize_category(category)
    content_stripped = require_nonempty_string(content, field="content")
    tags = coerce_tags(tags)

    # Truncate content for embedding (full content is still stored)
    embed_text = (
        content_stripped
        if len(content_stripped) <= EMBED_CONTENT_CAP
        else content_stripped[:EMBED_CONTENT_CAP] + "…[truncated]"
    )
    excerpt = content_stripped[:200].replace("\n", " ")

    # Pattern-category validation + auto-derive tag from captures field
    if category == "pattern":
        validate_capture_pattern(content_stripped)
        for line in content_stripped.splitlines():
            if line.startswith("captures:"):
                cap = line.split(":", 1)[1].strip()
                if cap and cap not in tags:
                    tags.append(cap)
                break

    # Layer 1 dedupe: exact hash match (cheap, no embedding)
    if not allow_duplicate:
        hash_match = _find_exact_hash(embed_text, category)
        if hash_match:
            return _bump_existing(hash_match, content, tags)

    # Embed (cached in-process)
    vec = embed_cached(embed_text)
    h = content_hash(embed_text)

    # Layer 2 dedupe: cosine ≥ threshold (covers near-duplicates)
    if not allow_duplicate and dedupe_threshold < 1.0:
        existing_uri = _find_near_duplicate(vec, category, dedupe_threshold)
        if existing_uri:
            return _bump_existing(existing_uri, content, tags)

    name = f"{category}-{int(time.time() * 1000)}"
    uri = make_uri("memory", name)
    now = time.time()

    with write_conn() as c:
        c.execute(
            "INSERT INTO memories (uri, category, content, content_hash, tags, source, excerpt) "
            "VALUES (?,?,?,?,?,?,?)",
            (uri, category, content, h, json.dumps(tags), source, excerpt),
        )
        c.execute(
            "INSERT OR REPLACE INTO embeddings (uri, vector, dim, model) "
            "VALUES (?,?,?,?)",
            (uri, pack_vector(vec), len(vec), EMBED_MODEL),
        )
        c.execute(
            "INSERT OR IGNORE INTO memory_confidence (uri, category, confidence) "
            "VALUES (?,?,1.0)",
            (uri, category),
        )
        c.commit()
    return shape_item(
        type_="memory",
        uri=uri,
        created_at=now,
        updated=False,
        category=category,
        tags=tags,
        deduplicated=False,
    )


# ============================================================================
# Internal dedupe helpers
# ============================================================================


def _find_exact_hash(text: str, category: str) -> Optional[str]:
    """Cheap dedupe: exact content_hash match in this category.

    Uses the idx_memories_content_hash index — O(log n), no embedding cost.
    Cosine for exact match is 1.0, above any threshold < 1.0.
    """
    h = content_hash(text)
    row = (
        conn()
        .execute(
            """
        SELECT m.uri FROM memories m
        LEFT JOIN memory_confidence c ON c.uri = m.uri
        WHERE m.category = ? AND m.content_hash = ?
          AND COALESCE(c.archived, 0) = 0
        ORDER BY m.created_at DESC LIMIT 1
        """,
            (category, h),
        )
        .fetchone()
    )
    return row["uri"] if row else None


def _find_near_duplicate(
    vec: list[float], category: str, threshold: float
) -> Optional[str]:
    """Cosine-rerank the 50 most recent memories in this category."""
    if threshold >= 1.0:
        return None
    rows = (
        conn()
        .execute(
            "SELECT m.uri, e.vector "
            "FROM memories m "
            "JOIN embeddings e ON e.uri = m.uri "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE m.category = ? AND COALESCE(c.archived, 0) = 0 "
            "ORDER BY m.created_at DESC LIMIT 50",
            (category,),
        )
        .fetchall()
    )
    for r in rows:
        if cosine_sim(vec, unpack_vector(r["vector"])) >= threshold:
            return r["uri"]
    return None


def _bump_existing(uri: str, content: str, new_tags: list[str]) -> dict:
    """Existing near-duplicate found. Merge tags, bump confidence, NO new row."""
    with write_conn() as c:
        row = c.execute("SELECT tags FROM memories WHERE uri=?", (uri,)).fetchone()
        existing_tags: list[str] = []
        if row and row["tags"]:
            try:
                existing_tags = json.loads(row["tags"])
            except json.JSONDecodeError:
                existing_tags = []
        merged = list(dict.fromkeys(existing_tags + new_tags))
        c.execute("UPDATE memories SET tags=? WHERE uri=?", (json.dumps(merged), uri))
        c.execute(
            "UPDATE memory_confidence "
            "SET confidence = MIN(1.0, confidence + 0.10), "
            "    last_recalled_at = ?, "
            "    recall_count = recall_count + 1 "
            "WHERE uri=?",
            (time.time(), uri),
        )
        c.commit()
    return {
        "uri": uri,
        "category": None,
        "tags": merged,
        "created_at": time.time(),
        "deduplicated": True,
        "merged_into": uri,
    }


# ============================================================================
# Read paths
# ============================================================================


def search(
    query: str,
    category: Optional[str] = None,
    limit: int = 5,
) -> dict:
    """Search memories with hybrid FTS5+vector scoring.

    Canonical search shape: `{items, total, query, took_ms, filter}`.

    Empty query → returns recent (no embedding cost).
    """
    t0 = time.perf_counter()
    filt = {"category": category, "limit": limit}

    # Empty query → recent (no embedding cost)
    if not query or not query.strip():
        recent = list_recent(category=category, limit=limit)
        recent["query"] = query
        recent["took_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        recent["filter"] = filt
        return recent

    # 1. FTS5 candidate retrieval (broad recall)
    candidates = fts5_candidates(query, category=category, k=max(limit * 8, 50))

    # 2. If few hits, fall back to brute-force
    if len(candidates) < 3:
        candidates = all_candidates(category=category)

    if not candidates:
        empty = shape_search(
            [], query=query, took_ms=(time.perf_counter() - t0) * 1000, total=0
        )
        empty["filter"] = filt
        return empty

    # 3. Vector rerank
    query_vec = embed_cached(query)
    scored: list[tuple[float, dict]] = []
    for cand in candidates:
        emb_row = (
            conn()
            .execute("SELECT vector FROM embeddings WHERE uri=?", (cand["uri"],))
            .fetchone()
        )
        if emb_row is None:
            continue
        cand["score"] = cosine_sim(query_vec, unpack_vector(emb_row["vector"]))
        scored.append((cand["score"], cand))

    scored.sort(key=lambda t: t[0], reverse=True)
    top = [c for _, c in scored[:limit]]

    # Boost confidence for recalled memories
    now = time.time()
    with write_conn() as c:
        for item in top:
            c.execute(
                "UPDATE memory_confidence "
                "SET confidence = MIN(1.0, confidence + 0.10), "
                "    last_recalled_at = ?, "
                "    recall_count = recall_count + 1 "
                "WHERE uri=? AND archived=0",
                (now, item["uri"]),
            )
        c.commit()

    result = shape_search(top, query=query, took_ms=(time.perf_counter() - t0) * 1000)
    result["filter"] = filt
    return result


def list_recent(category: Optional[str] = None, limit: int = 5) -> dict:
    """Return most-recent memories, optionally filtered by category.

    Canonical list shape: `{items, total, filter}`.
    """
    c = conn()
    if category:
        rows = c.execute(
            """
            SELECT m.uri, m.category, m.content, m.tags, m.source, m.excerpt, m.created_at
            FROM memories m
            LEFT JOIN memory_confidence c ON c.uri = m.uri
            WHERE m.category=? AND COALESCE(c.archived, 0) = 0
            ORDER BY m.created_at DESC LIMIT ?
            """,
            (category, limit),
        ).fetchall()
    else:
        rows = c.execute(
            """
            SELECT m.uri, m.category, m.content, m.tags, m.source, m.excerpt, m.created_at
            FROM memories m
            LEFT JOIN memory_confidence c ON c.uri = m.uri
            WHERE COALESCE(c.archived, 0) = 0
            ORDER BY m.created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
    items = []
    for r in rows:
        items.append(
            {
                "uri": r["uri"],
                "category": r["category"],
                "content": r["content"],
                "tags": json.loads(r["tags"]) if r["tags"] else [],
                "source": r["source"],
                "excerpt": r["excerpt"],
                "created_at": r["created_at"],
                "score": 0.0,
            }
        )
    return shape_list(items, filter={"category": category, "limit": limit})


def delete(uri: str) -> dict:
    """Soft-delete (archive) a memory by URI."""
    with write_conn() as c:
        c.execute("UPDATE memory_confidence SET archived=1 WHERE uri=?", (uri,))
        c.commit()
    return {"status": "archived", "uri": uri, "deleted_at": time.time()}


# Backward-compat alias (was a module-level private function)
delete_memory = delete


# ============================================================================
# Operations on multiple memories
# ============================================================================


def find_duplicates(threshold: float = 0.85) -> dict:
    """Find near-duplicate pairs by category-scoped vector similarity.

    Canonical list shape: `{items, total, filter}`.
    """
    rows = (
        conn()
        .execute(
            "SELECT m.uri, m.category, m.excerpt, "
            "       e.vector, c.confidence "
            "FROM memories m "
            "JOIN embeddings e ON e.uri = m.uri "
            "LEFT JOIN memory_confidence c ON c.uri = m.uri "
            "WHERE COALESCE(c.archived, 0) = 0 "
            "ORDER BY m.created_at ASC"
        )
        .fetchall()
    )
    if len(rows) < 2:
        return shape_list([], filter={"threshold": threshold})
    seen = set()
    items = []
    for r in rows:
        v1 = unpack_vector(r["vector"])
        for r2 in rows:
            if r["uri"] == r2["uri"] or r["category"] != r2["category"]:
                continue
            v2 = unpack_vector(r2["vector"])
            sim = cosine_sim(v1, v2)
            if sim < threshold:
                continue
            pair = tuple(sorted([r["uri"], r2["uri"]]))
            if pair in seen:
                continue
            seen.add(pair)
            items.append(
                {
                    "canonical": pair[0],
                    "duplicate": pair[1],
                    "score": round(sim, 3),
                    "category": r["category"],
                    "canonical_excerpt": r["excerpt"],
                    "duplicate_excerpt": r2["excerpt"],
                }
            )
    return shape_list(items, filter={"threshold": threshold})


def merge_duplicates(canonical_uri: str, duplicate_uri: str) -> dict:
    """Mark duplicate as archived; bump canonical confidence."""
    if canonical_uri == duplicate_uri:
        raise ValueError("canonical_uri and duplicate_uri must differ")
    with write_conn() as c:
        c.execute(
            "UPDATE memory_confidence SET archived=1, archive_uri=? WHERE uri=?",
            (canonical_uri, duplicate_uri),
        )
        c.execute(
            "UPDATE memory_confidence "
            "SET confidence = MIN(1.0, confidence + 0.05), "
            "    recall_count = recall_count + 1 "
            "WHERE uri=?",
            (canonical_uri,),
        )
        c.commit()
    return {
        "canonical": canonical_uri,
        "duplicate": duplicate_uri,
        "status": "merged",
    }


# ============================================================================
# Core memory (Hermes-style bounded snapshot)
# ============================================================================
# Special-case: a tiny pre-digested text blob that the agent preamble
# always loads. Bounded at MEMORY_CHAR_LIMIT to prevent prompt blow-up.


def get_core_memory(target: str) -> str:
    """Return one of the two bounded core-memory snapshots."""
    full = get_core_memory_full()
    if target == "memory":
        return full.get("agent_memory", "")
    if target == "user":
        return full.get("user", "")
    raise ValueError(f"unknown target {target!r}; expected 'memory' or 'user'")


def get_core_memory_full() -> dict:
    """Return both core-memory snapshots as a dict."""
    from ov_mcp.core.normalize import (
        MEMORY_CHAR_LIMIT,
        USER_CHAR_LIMIT,
    )

    c = conn()
    rows = c.execute("SELECT target, content FROM core_memory").fetchall()
    out = {"agent_memory": "", "user": ""}
    for r in rows:
        if r["target"] in out:
            out[r["target"]] = r["content"]
    out["_limits"] = {
        "memory": MEMORY_CHAR_LIMIT,
        "user": USER_CHAR_LIMIT,
    }
    return out


def set_core_memory(
    target: str,
    text: str,
    memory_limit: int = 2200,
    user_limit: int = 1375,
) -> dict:
    """Set a core-memory snapshot, enforcing char limits."""
    if target not in {"memory", "user"}:
        raise ValueError(f"unknown target {target!r}")
    limit = memory_limit if target == "memory" else user_limit
    text = (text or "").strip()
    if len(text) > limit:
        text = text[:limit] + "…[truncated]"

    from ov_mcp.core.normalize import MEMORY_CHAR_LIMIT, USER_CHAR_LIMIT

    c = conn()
    c.execute(
        "INSERT OR REPLACE INTO core_memory (target, content, char_limit) VALUES (?, ?, ?)",
        (target, text, MEMORY_CHAR_LIMIT if target == "memory" else USER_CHAR_LIMIT),
    )
    c.commit()
    return {
        "target": target,
        "char_count": len(text),
        "char_limit": MEMORY_CHAR_LIMIT if target == "memory" else USER_CHAR_LIMIT,
    }
