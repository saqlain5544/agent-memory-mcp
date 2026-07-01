"""Layer 4 — LLM-facing format layer.

Renders records as Markdown + YAML frontmatter with token budgets and
session dedup. Backwards-compatible: existing JSON shapes continue to
work when callers don't opt in.

Public entry point: `format_recall(...)` and `format_record(record)`.
"""

from ov_mcp.format.budget import (
    TIER_BUDGETS,
    BudgetResult,
    estimate_tokens,
    fit_to_budget,
)
from ov_mcp.format.dedupe import cross_system_dedupe, compute_content_hash
from ov_mcp.format.record import (
    SYSTEM_NAMES,
    Record,
    from_bookmark_row,
    from_decision_row,
    from_file_chunk_row,
    from_memory_row,
    from_skill_row,
    from_snippet_row,
    from_task_row,
)
from ov_mcp.format.render import render, render_summary
from ov_mcp.format.session import (
    SessionContext,
    active_sessions,
    drop_session,
    get_or_create_session,
)


# ============================================================================
# Convenience wrappers — common entry points
# ============================================================================


def format_record(record: Record, *, tier: str = "summary") -> str:
    """Format a single record for LLM context.

    tier='summary' → just title + 1-line summary (~80 chars)
    tier='full'    → frontmatter + body
    """
    if tier == "summary":
        return render_summary([record])
    return render([record], section_by_system=False)


def format_recall(
    records: list,
    *,
    query: str | None = None,
    session_id: str | None = None,
    tier: str = "t2_recall",
    format: str = "markdown",  # "markdown" | "json"
    compact: bool = True,
) -> dict:
    """Format recall results for LLM context with budget + dedup.

    Returns:
        {
          "format": "markdown" | "json",
          "content": "...",         # the rendered string
          "tokens_used": int,
          "tokens_budget": int,
          "truncated": bool,
          "dropped_count": int,
          "session_deduped_count": int,
          "session_id": str | None,
          "compact": bool,         # whether content was snippet-only
          "full_content_hint": str, # how to get full content
        }

    format="json" returns the legacy JSON shape for backwards compat.

    compact=True (default) keeps only title + summary + uri + score +
    truncated tags. Saves ~90% of token cost when full content is not
    needed. The model calls memory_view(uri) / skill_view(name=...) when
    full content is needed.
    """
    budget = TIER_BUDGETS.get(tier, TIER_BUDGETS["t2_recall"])

    # Step 0: cross-system dedupe (Phase 2.1) — collapse records with same
    # content_hash across systems. Address accuracy failure A1 from the
    # redesign doc.
    pre_dedupe_count = len(records)
    records = cross_system_dedupe(records)
    cross_deduped_count = pre_dedupe_count - len(records)

    # Step 1: session dedup
    session_deduped_count = 0
    deduped_records: list = []
    if session_id:
        ctx = get_or_create_session(session_id)
        before = len(records)
        deduped_records = ctx.dedup(records)
        records = deduped_records
        session_deduped_count = before - len(records)

    # Step 1.5 (compact mode): strip full content from records. We keep
    # title + summary + uri + score + tags[:5] so the model knows what
    # exists and can call memory_view(uri) for full content when needed.
    # Record is a frozen dataclass — use replace().
    if compact:
        from dataclasses import replace

        new_records = []
        for r in records:
            new_records.append(
                replace(
                    r,
                    content="",
                    tags=r.tags[:5] if len(r.tags) > 5 else r.tags,
                )
            )
        records = new_records

    # Step 2: token-budget fit
    fit: BudgetResult = fit_to_budget(records, budget)

    # Step 3: render
    if format == "json":
        # Legacy path — JSON array of item dicts (always full content)
        content_dicts = [
            {
                "uri": r.uri,
                "system": r.system,
                "type": r.subtype,
                "title": r.title,
                "summary": r.summary,
                "content": r.content,
                "confidence": r.confidence,
                "tags": list(r.tags),
                "rank": r.rank,
                "score": r.score,
            }
            for r in fit.kept
        ]
        import json as _json

        content_str = _json.dumps(content_dicts, indent=2, ensure_ascii=False)
    else:
        content_str = render(
            fit.kept,
            query=query,
            include_provenance=True,
            section_by_system=True,
        )

    # Step 4: log injection for measurement
    if session_id:
        ctx = get_or_create_session(session_id)
        ctx.mark_shown(fit.kept)
        ctx.log_injection(
            fit.kept,
            fit.token_count,
            format=format,
            tier=tier,
            budget=budget,
            query=query,
        )

    return {
        "format": format,
        "content": content_str,
        "tokens_used": fit.token_count,
        "tokens_budget": budget,
        "truncated": fit.truncated,
        "dropped_count": len(fit.dropped),
        "cross_deduped_count": cross_deduped_count,
        "session_deduped_count": session_deduped_count,
        "session_id": session_id,
        "tier": tier,
        "compact": compact,
        "full_content_hint": (
            "For full content, call memory_view(uri) or skill_view(name=...). "
            "Pass compact=False for verbose output."
        ),
    }


__all__ = [
    "Record",
    "Record",
    "render",
    "render_summary",
    "format_record",
    "format_recall",
    "estimate_tokens",
    "fit_to_budget",
    "BudgetResult",
    "TIER_BUDGETS",
    "SessionContext",
    "get_or_create_session",
    "cross_system_dedupe",
    "compute_content_hash",
]
