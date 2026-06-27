"""Cross-system search: search_recall across all 5 memory systems.

memory_recall runs 5 subqueries (memories, skills, bookmarks, snippets,
decisions) and aggregates results. Tasks surface separately via
list_all(status='pending') — they're operational, not semantic.
"""

from __future__ import annotations

import time
from typing import Optional

from ov_mcp.systems import bookmarks, decisions, memories, skills, snippets
from ov_mcp.systems.memories import search as search_memories
from ov_mcp.systems.skills import search as search_skills


def search_recall(query: str, limit: int = 8) -> dict:
    """Search all 5 memory systems + return per-system canonical results.

    Canonical shape: each system key contains `{items, total, query,
    took_ms}`. The top-level `total` is the sum across systems.
    """
    t0 = time.perf_counter()
    mem = search_memories(query=query, category=None, limit=limit)
    skl = search_skills(query=query, limit=limit)
    bmk = bookmarks.search(query=query, limit=limit)
    snp = snippets.search(query=query, limit=limit)
    dec = decisions.search(query=query, limit=limit)
    total = mem["total"] + skl["total"] + bmk["total"] + snp["total"] + dec["total"]
    return {
        "memories": mem,
        "skills": skl,
        "bookmarks": bmk,
        "snippets": snp,
        "decisions": dec,
        "total": total,
        "query": query,
        "took_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


__all__ = ["search_recall"]
