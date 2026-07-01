"""Render Records as LLM-friendly Markdown + YAML frontmatter.

Layer 4 of the data layer. Produces structured Markdown output that:
- Has YAML frontmatter per record (uri, type, confidence, provenance)
- Sections results by system (memories, skills, files, ...)
- Renders type-specific shapes (skills as commands, snippets as code blocks)
- Includes negative-result handling
- Respects token budgets

The render layer does NOT do memory operations — it just shapes output.
"""

from __future__ import annotations

from typing import Iterable, Optional

from ov_mcp.format.record import Record, SYSTEM_NAMES


# ============================================================================
# Top-level entry point
# ============================================================================


def render(
    records: list[Record],
    *,
    query: Optional[str] = None,
    empty_message: Optional[str] = None,
    include_provenance: bool = True,
    section_by_system: bool = True,
    show_meta: bool = True,
    indent_yaml: int = 0,
    diversify: bool = True,
    diversity_lambda: float = 0.7,
) -> str:
    """Render records as a single Markdown document.

    Parameters
    ----------
    records : list[Record]
        Records to render (already sorted by rank/score by the caller).
    query : str | None
        Original query (for negative-result context).
    empty_message : str | None
        Custom message when records is empty. If None, default template is used.
    include_provenance : bool
        Include the `provenance` field (rank, score, fusion origin).
    section_by_system : bool
        Group results into per-system sections.
    show_meta : bool
        Include type-specific meta block (decision ADR, snippet code, etc).
    diversify : bool
        Apply MMR (Maximal Marginal Relevance) to the record list before
        rendering. Prevents top-N from being near-duplicates of the same
        entity. Default True (Carbonell & Goldstein 1998).
    diversity_lambda : float
        MMR relevance/diversity tradeoff. 1.0 = pure relevance (no diversity),
        0.0 = pure diversity. Default 0.7 (mostly relevance, some diversity).

    Returns
    -------
    Markdown string. Empty string if no records and no empty_message.
    """
    if not records:
        return _render_empty(query=query, custom=empty_message)

    # Apply MMR diversification if requested.
    if diversify and len(records) > 1:
        records = _mmr_rerank(records, lam=diversity_lambda)

    if section_by_system:
        return _render_sectioned(
            records,
            query=query,
            include_provenance=include_provenance,
            show_meta=show_meta,
        )
    return _render_flat(
        records, query=query, include_provenance=include_provenance, show_meta=show_meta
    )


# ============================================================================
# MMR (Maximal Marginal Relevance) — Carbonell & Goldstein 1998
# ============================================================================


def _record_signature(record: Record) -> set[str]:
    """Get the entity signature for a record — used for MMR similarity.

    Uses tags (especially entity-prefixed ones) as the proxy for similarity.
    Two records are "similar" if they share at least one tag.
    """
    return {t for t in record.tags if ":" in t}


def _jaccard(a: set, b: set) -> float:
    """Jaccard similarity between two sets. Returns 0.0 for empty sets."""
    if not a or not b:
        return 0.0
    intersection = a & b
    union = a | b
    return len(intersection) / len(union) if union else 0.0


def _mmr_rerank(records: list[Record], lam: float = 0.7) -> list[Record]:
    """Apply MMR re-ranking (greedy selection).

    Iteratively picks the record that maximizes:
        λ · relevance(d) − (1−λ) · max_sim(d, selected)

    Where relevance is taken from the record's `score` field (already
    computed by RRF + confidence weighting upstream). Similarity is
    Jaccard over entity tags (cheap, works without embedding calls).

    Args:
        records: input list, sorted by relevance desc (best first).
        lam: relevance/diversity tradeoff. 1.0 = pure relevance, 0.0 = pure diversity.

    Returns:
        Reordered list. Length unchanged. Top item is the most relevant
        (lambda=1 would return the input order verbatim).
    """
    if len(records) <= 1:
        return records

    # Precompute signatures for efficiency
    sigs = [_record_signature(r) for r in records]

    # Original scores as relevance signal. Use actual scores when
    # available; fall back to a rank-based estimate scaled to match
    # typical RRF+confidence score magnitudes (~0.02–0.05 for top items).
    rels = [
        float(r.score) if r.score is not None else (0.03 / (i + 1))
        for i, r in enumerate(records)
    ]

    selected_indices: list[int] = []
    remaining = set(range(len(records)))

    while remaining:
        best_idx = None
        best_score = -float("inf")
        for idx in remaining:
            # Relevance component
            relevance = rels[idx]
            # Diversity component: max Jaccard to already-selected
            max_sim = 0.0
            if selected_indices:
                for sel_idx in selected_indices:
                    sim = _jaccard(sigs[idx], sigs[sel_idx])
                    if sim > max_sim:
                        max_sim = sim
            mmr_score = lam * relevance - (1 - lam) * max_sim
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining.remove(best_idx)

    return [records[i] for i in selected_indices]


def render_summary(records: list[Record], *, query: Optional[str] = None) -> str:
    """Tier-1 summary rendering: titles + 1-line summaries only.

    Used for `compact` injections where full content would blow the budget.
    Roughly 80 chars/record (title + summary excerpt).
    """
    if not records:
        return _render_empty(query=query, custom="No matches.")

    lines: list[str] = []
    if query:
        lines.append(f'# memory_recall: "{query}" — {len(records)} hits')
    else:
        lines.append(f"# memory_context — {len(records)} records")

    for i, r in enumerate(records, 1):
        confidence = f"{r.confidence:.2f}" if r.confidence else "—"
        seen = f"{r.recall_count}x" if r.recall_count else ""
        meta_parts = [f"conf {confidence}"]
        if seen:
            meta_parts.append(seen)
        if r.scope:
            meta_parts.append(r.scope)
        meta = " · ".join(meta_parts)

        body = r.summary or r.title or "(no summary)"
        lines.append(f"{i}. **[{r.subtype}]** {r.title or r.uri} · {meta}")
        lines.append(f"   `{r.uri}`")
        lines.append(f"   {body}")
        lines.append("")

    return "\n".join(lines)


# ============================================================================
# Frontmatter
# ============================================================================


def _frontmatter(record: Record, *, include_provenance: bool = True) -> str:
    """Render a single record's YAML frontmatter."""
    lines = ["---"]

    # Core identification
    lines.append(f"uri: {record.uri}")
    lines.append(f"system: {record.system}")
    if record.subtype:
        lines.append(f"type: {record.subtype}")
    if record.scope:
        lines.append(f"scope: {record.scope}")
    if record.title and record.system != "file_chunk":
        lines.append(f"title: {_yaml_str(record.title)}")

    # Confidence + activity
    lines.append(f"confidence: {record.confidence:.3f}")
    if record.recall_count:
        lines.append(f"recall_count: {record.recall_count}")
    if record.last_recalled_at:
        from datetime import datetime

        lines.append(
            f"last_seen: {datetime.fromtimestamp(record.last_recalled_at).date()}"
        )

    # Tags + entities
    if record.tags:
        tags_str = "[" + ", ".join(record.tags) + "]"
        lines.append(f"tags: {tags_str}")
    if record.entities:
        ents_str = "[" + ", ".join(record.entities) + "]"
        lines.append(f"entities: {ents_str}")

    # Provenance (rank/score/fusion)
    if include_provenance:
        prov_parts = []
        if record.rank is not None and record.total:
            prov_parts.append(f"rank: {record.rank}/{record.total}")
        if record.score is not None:
            prov_parts.append(f"score: {record.score:.3f}")
        if record.provenance:
            prov_parts.append(f"origin: {record.provenance}")
        if prov_parts:
            lines.append(", ".join(prov_parts))

    lines.append("---")
    return "\n".join(lines)


def _yaml_str(s: str) -> str:
    """Quote a string for YAML if it contains special chars."""
    if not s:
        return '""'
    needs_quote = any(c in s for c in [":", "#", "\n", '"', "'"]) or s != s.strip()
    if not needs_quote:
        return s
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# ============================================================================
# Per-system body renderers
# ============================================================================


def _render_body(record: Record, show_meta: bool = True) -> str:
    """Render the body of a single record. System-specific shape."""
    if record.system == "skill":
        return _render_skill_body(record, show_meta=show_meta)
    if record.system == "snippet":
        return _render_snippet_body(record, show_meta=show_meta)
    if record.system == "decision":
        return _render_decision_body(record, show_meta=show_meta)
    if record.system == "task":
        return _render_task_body(record, show_meta=show_meta)
    if record.system == "file_chunk":
        return _render_file_body(record, show_meta=show_meta)
    if record.system == "bookmark":
        return _render_bookmark_body(record, show_meta=show_meta)
    return _render_generic_body(record, show_meta=show_meta)


def _render_generic_body(record: Record, show_meta: bool = True) -> str:
    """Default: heading + content."""
    parts = []
    if record.title and record.system != "file_chunk":
        parts.append(f"# {record.title}\n")
    if record.content:
        parts.append(record.content)
    return "\n".join(parts)


def _render_skill_body(record: Record, show_meta: bool = True) -> str:
    """Skill: rendered as a slash command invocation hint."""
    triggers = record.meta.get("triggers") or ()
    parts = []
    parts.append(f"# Skill `{record.title}`")
    if triggers:
        parts.append(f"_Triggers: {', '.join(triggers)}_")
    if record.content:
        parts.append("")
        parts.append(record.content)
    return "\n".join(parts)


def _render_snippet_body(record: Record, show_meta: bool = True) -> str:
    """Snippet: language-tagged fenced code block."""
    language = record.meta.get("language", "text")
    parts = []
    if record.title:
        parts.append(f"# {record.title}")
    parts.append(f"```{language}")
    parts.append(record.content)
    parts.append("```")
    return "\n".join(parts)


def _render_decision_body(record: Record, show_meta: bool = True) -> str:
    """Decision: ADR-style block (Context / Options / Choice / Rationale)."""
    parts = []
    if record.title:
        parts.append(f"# {record.title}")
    if record.meta.get("context"):
        parts.append(f"**Context:** {record.meta['context']}")
    options = record.meta.get("options") or []
    if options:
        parts.append(f"**Options:** {' / '.join(options)}")
    if record.meta.get("choice"):
        parts.append(f"**Choice:** {record.meta['choice']}")
    if record.meta.get("rationale"):
        parts.append(f"**Rationale:** {record.meta['rationale']}")
    if record.meta.get("status"):
        parts.append(f"**Status:** {record.meta['status']}")
    if show_meta and record.meta.get("owner"):
        parts.append(f"_Owner: {record.meta['owner']}_")
    return "\n".join(parts)


def _render_task_body(record: Record, show_meta: bool = True) -> str:
    """Task: checkbox + priority/due."""
    parts = []
    status = record.meta.get("status", "pending")
    priority = record.meta.get("priority", "medium")
    due_raw = record.meta.get("due_at")
    # Normalize ms→seconds if needed (matches normalize_due_at logic)
    if due_raw is not None and due_raw > 1e12:
        due = float(due_raw) / 1000.0
    else:
        due = float(due_raw) if due_raw else None
    checked = "[x]" if status == "done" else "[ ]"
    line = f"{checked} **{record.title}**"
    meta_parts = [priority]
    if due:
        from datetime import datetime

        meta_parts.append(f"due {datetime.fromtimestamp(due).date()}")
    if record.meta.get("owner"):
        meta_parts.append(f"@{record.meta['owner']}")
    line += f" _({', '.join(meta_parts)})_"
    parts.append(line)
    if record.content and record.content != record.title:
        parts.append(f"\n{record.content}")
    return "\n".join(parts)


def _render_file_body(record: Record, show_meta: bool = True) -> str:
    """File chunk: path:line heading + content (with language hint if known)."""
    path = record.meta.get("path", "?")
    start = record.meta.get("chunk_start", "?")
    end = record.meta.get("chunk_end", "?")
    sub = record.subtype or "text"
    language = (
        sub
        if sub
        in ("py", "js", "ts", "go", "rs", "java", "md", "yaml", "json", "sql", "sh")
        else ""
    )
    parts = []
    parts.append(f"## `{path}:{start}-{end}`")
    if language:
        parts.append(f"```{language}")
        parts.append(record.content)
        parts.append("```")
    else:
        parts.append("```")
        parts.append(record.content)
        parts.append("```")
    return "\n".join(parts)


def _render_bookmark_body(record: Record, show_meta: bool = True) -> str:
    """Bookmark: title + URL."""
    parts = [f"# [{record.title}]({record.meta.get('url', '')})"]
    if record.content and record.content != record.title:
        parts.append(record.content)
    return "\n".join(parts)


# ============================================================================
# Layouts
# ============================================================================


def _render_flat(
    records: list[Record],
    *,
    query: Optional[str] = None,
    include_provenance: bool = True,
    show_meta: bool = True,
) -> str:
    """Flat rendering: one record after another, no per-system sections."""
    parts: list[str] = []
    if query:
        parts.append(f'# memory_recall: "{query}"')
    else:
        parts.append(f"# memory_context")
    parts.append(
        f"\n**{len(records)} hits**" + (f" · query: _{query}_" if query else "") + "\n"
    )

    for i, r in enumerate(records, 1):
        parts.append(_frontmatter(r, include_provenance=include_provenance))
        parts.append("")
        parts.append(_render_body(r, show_meta=show_meta))
        parts.append("")
        parts.append("---")
        parts.append("")

    return "\n".join(parts)


def _render_sectioned(
    records: list[Record],
    *,
    query: Optional[str] = None,
    include_provenance: bool = True,
    show_meta: bool = True,
) -> str:
    """Sectioned rendering: groups by system. Default for memory_recall."""
    # Group by system, preserving rank order within each group
    by_system: dict[str, list[Record]] = {}
    for r in records:
        by_system.setdefault(r.system, []).append(r)

    parts: list[str] = []
    if query:
        parts.append(f'# memory_recall: "{query}"')
    else:
        parts.append("# memory_context")

    total = len(records)
    n_systems = len(by_system)
    summary_line = f"**{total} hits** · **{n_systems} systems**"
    parts.append(summary_line)
    parts.append("")

    # Render systems in canonical order for predictability
    singular_map = {
        "memory": "memory",
        "skill": "skill",
        "decision": "decision",
        "task": "task",
        "snippet": "snippet",
        "bookmark": "bookmark",
        "file_chunk": "file chunk",
    }
    plural_map = {
        "memory": "memories",
        "skill": "skills",
        "decision": "decisions",
        "task": "tasks",
        "snippet": "snippets",
        "bookmark": "bookmarks",
        "file_chunk": "file chunks",
    }
    for sys_name in SYSTEM_NAMES:
        if sys_name not in by_system:
            continue
        rs = by_system[sys_name]
        label = singular_map[sys_name] if len(rs) == 1 else plural_map[sys_name]
        parts.append(f"## {label} ({len(rs)} hit{'s' if len(rs) != 1 else ''})")
        parts.append("")

        for i, r in enumerate(rs, 1):
            parts.append(_frontmatter(r, include_provenance=include_provenance))
            parts.append("")
            parts.append(_render_body(r, show_meta=show_meta))
            parts.append("")
            parts.append("---")
            parts.append("")

    # Any system not in canonical order (forward-compat).
    # Render with closing separator for consistency with canonical loop.
    for sys_name in by_system:
        if sys_name in SYSTEM_NAMES:
            continue
        rs = by_system[sys_name]
        parts.append(f"## {sys_name} ({len(rs)} hits)")
        parts.append("")
        for r in rs:
            parts.append(_frontmatter(r, include_provenance=include_provenance))
            parts.append("")
            parts.append(_render_body(r, show_meta=show_meta))
            parts.append("")
            parts.append("---")
            parts.append("")

    return "\n".join(parts)


# ============================================================================
# Negative-result rendering
# ============================================================================


def _render_empty(query: Optional[str] = None, custom: Optional[str] = None) -> str:
    if custom:
        return custom
    if query:
        return (
            f'# memory_recall: "{query}"\n\n'
            "**0 hits** · search returned no matches.\n\n"
            "Suggestions:\n"
            "- Check spelling\n"
            "- Try related terms (see cooccurrence neighbors)\n"
            "- If this is a new topic, run `/memory-init` or `/files-init`\n"
        )
    return "No records."


__all__ = [
    "render",
    "render_summary",
]
