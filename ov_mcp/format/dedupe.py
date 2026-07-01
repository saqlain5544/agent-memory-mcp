"""Cross-system dedupe (Phase 2.1 — addresses accuracy failure A1).

The problem: the same fact can be stored in multiple systems (memory +
decision + snippet). When recalled, all three appear as separate hits —
inflating count, confusing the LLM, and wasting token budget.

Fix: when formatting recall results, group by content_hash across all
systems. For each group with > 1 record, keep the highest-priority
representative; mark others as duplicates (so they can still be cited).

Priority order (rationale):
  decision > memory > snippet > skill > bookmark > file_chunk
- Decisions explain "why we chose" — most actionable context
- Memories are facts — the canonical surface
- Snippets are code artifacts
- Skills are procedures
- Bookmarks are external references
- File chunks are raw content (last resort since they often duplicate memory content)

Computed once per call (sub-ms for <100 records).
"""

from __future__ import annotations

import hashlib
from typing import Optional

from ov_mcp.format.record import Record


# System priority for dedupe winner selection. Higher = kept.
SYSTEM_PRIORITY = {
    "decision": 100,
    "memory": 90,
    "snippet": 70,
    "skill": 60,
    "bookmark": 50,
    "task": 40,
    "file_chunk": 30,
}


def compute_content_hash(content: str) -> str:
    """sha256 of a content body. Cheap, stable."""
    return hashlib.sha256((content or "").encode("utf-8", errors="replace")).hexdigest()


def _hash_for(record: Record) -> Optional[str]:
    """Compute the dedupe key for a record.

    ALWAYS computes from the full content body. This is critical because:
    - memory.py stores content_hash of `embed_text` (truncated for embedding)
    - skills/snippets/decisions don't store hash at all
    - We need a STABLE basis across all systems for cross-system dedupe
    - The full content body is the natural stable basis

    Falls back to a stable per-record hash for records with empty content.
    """
    if record.content:
        return compute_content_hash(record.content)
    if record.summary:
        return compute_content_hash(record.summary)
    # No content to hash — use uri as last resort so dedupe doesn't
    # collapse unrelated empty records.
    return compute_content_hash(record.uri)


def cross_system_dedupe(
    records: list,
    *,
    keep_duplicates: bool = False,
) -> list:
    """Group by content_hash, keep highest-priority representative.

    Args:
        records: List of Records from any/all systems.
        keep_duplicates: If True, duplicates are kept in the returned list
            but marked via meta['_is_duplicate_of'] = winner_uri. Default
            False: duplicates are dropped.

    Returns:
        Deduplicated list, preserving the original order of winners
        (first occurrence wins ties on priority + content_hash).
    """
    if len(records) <= 1:
        return records

    winners: dict[str, Record] = {}
    duplicates: dict[str, list] = {}

    for r in records:
        key = _hash_for(r)
        if key is None:
            continue

        if key not in winners:
            winners[key] = r
            duplicates[key] = []
            continue

        existing = winners[key]
        # Pick the higher-priority winner
        if SYSTEM_PRIORITY.get(r.system, 0) > SYSTEM_PRIORITY.get(existing.system, 0):
            # New record wins; demote existing
            duplicates[key].append(existing)
            winners[key] = r
        else:
            duplicates[key].append(r)

    # Preserve original order of winners
    seen = set()
    result = []
    for r in records:
        key = _hash_for(r)
        if key is None or key in seen:
            continue
        seen.add(key)
        winner = winners[key]
        if keep_duplicates and duplicates[key]:
            # Attach duplicate references to the winner's meta
            from dataclasses import replace

            winner = replace(
                winner,
                meta={
                    **winner.meta,
                    "_duplicate_uris": [d.uri for d in duplicates[key]],
                    "_duplicate_systems": [d.system for d in duplicates[key]],
                },
            )
        result.append(winner)
    return result


__all__ = [
    "cross_system_dedupe",
    "compute_content_hash",
    "SYSTEM_PRIORITY",
]
