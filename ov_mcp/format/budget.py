"""Token budget enforcement.

Cheap char-based token estimation (~4 chars/token for English/code).
Provides:
- Truncation by token budget (drop low-score records first)
- Per-tier limits (T1: 600, T2: 1500, T3: 4000)
- Token count reporting for measurement
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ov_mcp.format.record import Record


# Default tier budgets (tokens). Tunable per session.
TIER_BUDGETS = {
    "t1_always": 600,  # session start, every turn — core + active tasks + recent
    "t2_recall": 1500,  # per-recall-call output
    "t3_deep": 4000,  # full record + related entities on demand
    "hard_cap_per_turn": 6000,  # absolute ceiling across all tiers
}


def estimate_tokens(text: str) -> int:
    """Estimate token count. Conservative: 4 chars/token.

    For English prose this is close to actual (GPT tokenizers average 4.0–4.5).
    For code it's slightly over (code is denser). For markdown with headers
    it's slightly under (frontmatter is dense).
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class BudgetResult:
    """Result of enforcing a token budget on records."""

    kept: list
    """Records that fit."""
    dropped: list
    """Records that didn't fit (low-score first)."""
    token_count: int
    """Tokens used by `kept`."""
    budget: int
    """The budget that was applied."""
    truncated: bool
    """True if any record was dropped."""

    def summary(self) -> str:
        if not self.truncated:
            return f"{self.token_count} tokens / {self.budget} budget (no truncation)"
        return (
            f"{self.token_count} tokens / {self.budget} budget "
            f"(truncated: dropped {len(self.dropped)} record(s))"
        )


def fit_to_budget(
    records: list,
    budget: int,
    *,
    token_fn=estimate_tokens,
) -> BudgetResult:
    """Greedy fit: take records in order until budget exhausted.

    Assumes `records` are already sorted by score/rank descending
    (the caller should do this). Drops low-priority records first.

    Tier-2: each record gets full content.
    Tier-3: each record gets full content + related entities (caller
    pre-expands).
    Tier-1: caller passes pre-truncated Records (summary only).
    """
    kept: list = []
    dropped: list = []
    used = 0

    for r in records:
        # Cost = frontmatter + body (approx). Pre-render to get accurate.
        cost = token_fn(_approx_rendered_size(r))
        if used + cost <= budget:
            kept.append(r)
            used += cost
        else:
            dropped.append(r)

    return BudgetResult(
        kept=kept,
        dropped=dropped,
        token_count=used,
        budget=budget,
        truncated=bool(dropped),
    )


def _approx_rendered_size(r: Record) -> str:
    """Build a string approximation of what rendering would produce.

    Used for budget calculation; actual render may differ by ~10%.
    """
    parts = [
        f"uri: {r.uri}\n",
        f"system: {r.system}\n",
    ]
    if r.subtype:
        parts.append(f"type: {r.subtype}\n")
    if r.title:
        parts.append(f"title: {r.title}\n")
    parts.append(f"confidence: {r.confidence:.3f}\n")
    if r.tags:
        parts.append(f"tags: [{', '.join(r.tags)}]\n")
    parts.append("---\n")
    # Body — use summary if available, fall back to truncated content
    parts.append(r.summary or r.title or r.content[:200])
    return "".join(parts)


__all__ = [
    "estimate_tokens",
    "fit_to_budget",
    "BudgetResult",
    "TIER_BUDGETS",
]
