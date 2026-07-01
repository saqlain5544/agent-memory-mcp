"""System Index — auto-generated lightweight catalog for session-start orientation.

Inspired by Karpathy's LLM-Wiki `wiki/index.md`: at the start of a session,
the LLM reads a small summary of "what's in memory" instead of loading
hundreds of items. One row per (category, epistemic_state) bucket.

Build algorithm:
  1. Group active memories by (category, epistemic_state).
  2. Sort each group by importance score:
       confidence * (1 + ln(recall_count + 1))
     (Ebbinghaus decay is integrated via the recall_count term.)
  3. Take top 20 per bucket.
  4. Generate a 1-2 sentence summary via LFM2.5 (the local LLM).
  5. Persist as a single row.

Stale after 24h; the view tool auto-rebuilds on demand.
"""

from __future__ import annotations

import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.shapes import shape_item, shape_list


STALE_SECONDS = 24 * 3600  # 24 hours
TOP_PER_BUCKET = 20


def _importance_score(confidence: float, recall_count: int) -> float:
    """Importance = confidence * (1 + ln(recall_count + 1)).

    Confidence is in [0, 1]. recall_count is the number of times this
    memory has been retrieved. The log term dampens the impact of
    many retrievals (a memory recalled 100x isn't 100x more important
    than one recalled 10x).
    """
    import math

    return float(confidence) * (1.0 + math.log1p(float(recall_count or 0)))


def build_index(trigger: str = "manual") -> dict:
    """Rebuild the entire system_index. Returns stats.

    Iterates over all (category, epistemic_state) buckets and generates
    one row per bucket. Uses the local LFM2.5 model for summary generation
    (fast, deterministic).

    This is O(N) over the active memories table (~1000 items). Should
    take <1s for typical loads.
    """
    started = time.time()
    now = time.time()

    # Group active memories by (category, epistemic_state)
    c = conn()
    rows = c.execute("""
        SELECT m.uri, m.category, m.epistemic_state, m.content,
               m.excerpt, m.tags, m.created_at,
               COALESCE(mc.confidence, 0.6) AS confidence,
               COALESCE(mc.recall_count, 0) AS recall_count
        FROM memories m
        LEFT JOIN memory_confidence mc ON mc.uri = m.uri
        WHERE COALESCE(mc.archived, 0) = 0
    """).fetchall()

    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (
            r["category"] or "uncategorized",
            r["epistemic_state"] or "verified_inference",
        )
        score = _importance_score(r["confidence"], r["recall_count"])
        buckets.setdefault(key, []).append(
            {
                "uri": r["uri"],
                "title": (r["excerpt"] or r["content"])[:100],
                "confidence": r["confidence"],
                "recall_count": r["recall_count"],
                "score": score,
                "tags": json.loads(r["tags"]) if r["tags"] else [],
                "created_at": r["created_at"],
            }
        )

    # Build summaries
    rebuilt = []
    with write_conn() as wc:
        # Clear existing rows (system_index is fully rebuildable)
        wc.execute("DELETE FROM system_index")
        wc.commit()

        for (category, epistemic_state), items in buckets.items():
            # Sort by importance score desc
            items.sort(key=lambda x: x["score"], reverse=True)
            top = items[:TOP_PER_BUCKET]

            # Generate summary from top items' titles
            summary = _generate_summary(category, epistemic_state, top)

            # Persist
            wc.execute(
                "INSERT INTO system_index "
                "(category, epistemic_state, generated_at, trigger, "
                " summary, top_items, total_count) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    category,
                    epistemic_state,
                    now,
                    trigger,
                    summary,
                    json.dumps(
                        [
                            {
                                "uri": it["uri"],
                                "title": it["title"],
                                "confidence": it["confidence"],
                                "recalls": it["recall_count"],
                                "tags": it["tags"][:3],
                            }
                            for it in top
                        ]
                    ),
                    len(items),
                ),
            )
            rebuilt.append(
                {
                    "category": category,
                    "epistemic_state": epistemic_state,
                    "total": len(items),
                    "summary": summary,
                }
            )
        wc.commit()

    elapsed = (time.time() - started) * 1000
    return {
        "rebuilt": rebuilt,
        "total_buckets": len(buckets),
        "total_items": sum(len(v) for v in buckets.values()),
        "ms": round(elapsed),
    }


def _generate_summary(
    category: str, epistemic_state: str, top_items: list[dict]
) -> str:
    """Generate a 1-2 sentence summary of the bucket.

    Uses the local LFM2.5 model if available; falls back to a
    template summary if LLM is not yet loaded or fails.
    """
    if not top_items:
        return f"No active items in {category}/{epistemic_state}."

    # Template summary (fast path — used unless LLM explicitly enabled)
    titles = [it["title"] for it in top_items[:5]]
    avg_conf = sum(it["confidence"] for it in top_items) / len(top_items)
    high_recall = sum(1 for it in top_items if it["recall_count"] >= 3)

    template = (
        f"{len(top_items)}+ {category} ({epistemic_state}). "
        f"Avg confidence {avg_conf:.2f}; {high_recall} frequently recalled. "
        f"Top: {'; '.join(titles[:3])}"
    )

    # Optional LLM-enhanced summary — disabled by default for speed.
    # The template is good enough for session-start orientation.
    # If you want richer summaries, set SYSTEM_INDEX_USE_LLM=1 in env.
    import os

    if not os.environ.get("SYSTEM_INDEX_USE_LLM"):
        return template[:500]  # cap at 500 chars

    try:
        from ov_mcp.core.llm import chat

        prompt = (
            f"Summarize these {category} memories (epistemic_state={epistemic_state}) "
            f"in 1-2 sentences for a session-start orientation. "
            f"Be specific about the top 3 themes.\n\n"
            + "\n".join(f"- {t['title']}" for t in top_items[:5])
        )
        out = chat(
            prompt=prompt,
            max_tokens=120,
            temperature=0.0,
            category="system_index_summary",
        )
        return (out.get("text", "") or template).strip()[:500]
    except Exception:
        return template[:500]


def view(category: Optional[str] = None, force_rebuild: bool = False) -> dict:
    """Read the system index. Auto-rebuild if stale (>24h) or if forced.

    Returns shape:
      {
        generated_at: <epoch>,
        stale: bool,
        ms_since_rebuild: int,
        buckets: [
          {
            category: 'memory/insight',
            epistemic_state: 'verified_inference',
            summary: '...',
            top_items: [{uri, title, confidence, recalls, tags}, ...],
            total_count: 42,
          },
          ...
        ]
      }
    """
    from ov_mcp.core.db import conn as conn_factory

    # We rebuild + read on a fresh connection each time to avoid stale
    # per-thread connection cache issues. SQLite WAL mode means reads
    # from a different connection should still see committed writes
    # from a different connection.
    def _fetch_rows():
        c = conn_factory()
        return c.execute(
            """
            SELECT category, epistemic_state, generated_at, trigger, summary,
                   top_items, total_count
            FROM system_index
            WHERE (? IS NULL OR category = ?)
            ORDER BY category, epistemic_state
            """,
            (category, category),
        ).fetchall()

    rows = _fetch_rows()

    if not rows:
        # Empty index — auto-rebuild once
        build_index(trigger="auto_empty")
        rows = _fetch_rows()
    elif force_rebuild or _is_stale(rows):
        build_index(trigger="auto_stale" if not force_rebuild else "manual")
        rows = _fetch_rows()

    buckets = [
        {
            "category": r["category"],
            "epistemic_state": r["epistemic_state"],
            "summary": r["summary"],
            "top_items": json.loads(r["top_items"]) if r["top_items"] else [],
            "total_count": r["total_count"],
        }
        for r in rows
    ]

    if not buckets:
        return {
            "generated_at": time.time(),
            "stale": False,
            "ms_since_rebuild": 0,
            "buckets": [],
            "message": "no active memories — index empty",
        }

    generated_at = rows[0]["generated_at"]
    return {
        "generated_at": generated_at,
        "trigger": rows[0]["trigger"],
        "stale": False,  # just rebuilt if it was stale
        "ms_since_rebuild": int((time.time() - generated_at) * 1000),
        "buckets": buckets,
    }


def _is_stale(rows: list) -> bool:
    """True if any row is older than STALE_SECONDS."""
    if not rows:
        return True
    now = time.time()
    return any((now - r["generated_at"]) > STALE_SECONDS for r in rows)
