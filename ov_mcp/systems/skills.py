"""Skills: procedural knowledge with triggers (FTS5 + cosine rerank).

Each skill has a unique `name` (no URI). Triggers are keywords that
automatically suggest when a skill is relevant. Skills use the same
hybrid FTS5+vector search as memories (slower path, same algorithm).

Spec v2 (see `docs/skills/spec.md` and `ov_mcp/core/skill_validator.py`):
  - Frontmatter shape follows Claude's protocol (name kebab-case,
    description with "Use when..." or separate when_to_use field,
    triggers list).
  - Length caps: body ≤8000 chars / ≤200 lines, 3-10 triggers, name 3-80 chars.
  - Hard-reject rules block save(); soft-warn rules surface in the response.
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
from ov_mcp.core.schema import skills as _skills_table, embeddings as _emb_table
from ov_mcp.core.skill_validator import validate_skill_v2
from ov_mcp.shapes import shape_item, shape_list, shape_search


def save(
    name: str,
    content: str,
    triggers: Optional[list[str]] = None,
    source: Optional[str] = None,
    description: Optional[str] = None,
    version: Optional[str] = None,
    requires: Optional[list[str]] = None,
) -> dict:
    """Save a skill to the agent-memory DB.

    Args:
        name: Skill identifier (kebab-case). Unique primary key.
        content: Markdown body of the skill (procedure, examples, etc.).
        triggers: List of keyword phrases that activate this skill.
        source: Where the skill came from (auto-import, user, etc.).
        description: Claude-style short description of WHAT the skill
            does AND WHEN to invoke it (e.g. "Stage changes and commit.
            Use when user says commit. Triggers: git, commit, stage.").
            If not provided, derived from the first line of content
            (legacy behavior).
        version: Optional semver string (e.g. "1.0.0"). Warn if missing.
        requires: Optional list of skill names this depends on.

    Skills spec v2 enforcement: any hard-reject violation (missing
    name, no "Use when" hint, body too long, <3 triggers, etc.) raises
    ValueError with a structured `rule` and `message`. Soft-warn
    violations (description awkward, missing `## When to use` section,
    name missing action-verb prefix, etc.) are returned in the
    response under `protocol.warnings`.

    Returns:
      Dict with the standard skill shape PLUS a `protocol` field:
        protocol = {"errors": [], "warnings": ["missing_version", ...]}
    """
    name = require_nonempty_string(name, field="skill name")
    # Bug #72 fix: reject dangerous names instead of silently munging them.
    if "/" in name or ".." in name or name in (".", ".."):
        raise ValueError(f"skill name cannot be '{name}'")
    if len(name) > 200:
        raise ValueError(f"skill name too long ({len(name)} > 200 chars)")
    safe = name.strip()
    if not safe:
        raise ValueError("skill name cannot be empty or whitespace-only")
    triggers = coerce_tags(triggers)
    if description is None:
        # Legacy: derive from first line of content
        description = content.split("\n", 1)[0].strip()[:200]
    else:
        # Caller-provided: enforce Claude's 500-char limit
        description = description.strip()[:500]

    # ── Skills spec v2 validation (hard reject + soft warn) ────────
    errors, warnings = validate_skill_v2(
        name=safe,
        description=description,
        body=content,
        triggers=triggers,
        version=version,
        requires=requires,
        is_create=True,
    )
    if errors:
        # Build a structured error message so the agent can fix the
        # specific issue. Format: "v2 protocol violation: rule: message"
        msgs = [f"{e.rule}: {e.message}" for e in errors]
        raise ValueError(
            f"skill '{safe}' violates v2 protocol ({len(errors)} error"
            f"{'s' if len(errors) != 1 else ''}): " + "; ".join(msgs)
        )

    # Truncate for embedding; same cap as memories
    embed_text = (
        content
        if len(content) <= EMBED_CONTENT_CAP
        else content[:EMBED_CONTENT_CAP] + "…[truncated]"
    )
    vec = embed_cached(embed_text)
    now = time.time()

    with write_conn() as c:
        # v2: write version + requires when provided. The full v2 lifecycle
        # schema (superseded_by, deprecated, user_invocable, etc.) is
        # already in the table from migration v11.
        c.execute(
            f"INSERT OR REPLACE INTO {_skills_table.name} "
            f"({_skills_table.c.name}, {_skills_table.c.content}, "
            f"{_skills_table.c.description}, {_skills_table.c.triggers}, "
            f"{_skills_table.c.source}, {_skills_table.c.version}, "
            f"{_skills_table.c.requires}) "
            f"VALUES (?,?,?,?,?,?,?)",
            (
                safe,
                content,
                description,
                json.dumps(triggers),
                source,
                version,
                json.dumps(requires or []),
            ),
        )
        c.execute(
            f"INSERT OR REPLACE INTO {_emb_table.name} "
            f"({_emb_table.c.uri}, {_emb_table.c.vector}, "
            f"{_emb_table.c.dim}, {_emb_table.c.model}) "
            f"VALUES (?,?,?,?)",
            (make_uri("skill", safe), pack_vector(vec), len(vec), EMBED_MODEL),
        )
        c.commit()

    result = shape_item(
        type_="skill",
        uri=make_uri("skill", safe),
        created_at=now,
        updated_at=now,
        updated=False,
        name=safe,
        triggers=triggers,
        description=description,
        version=version,
        requires=requires or [],
    )
    # Surface protocol warnings to the caller so the agent can decide
    # to clean up next turn.
    result["protocol"] = {
        "errors": [],
        "warnings": [w.rule for w in warnings],
        "warning_messages": [w.message for w in warnings],
    }
    return result


def list_all(include_deprecated: bool = False) -> dict:
    """List active skills (L0 — names + descriptions + triggers, no full content).

    v2 (skills spec §9): hides deprecated skills by default. Pass
    `include_deprecated=true` to see them (e.g. when cleaning up).
    Also excludes skills that have been superseded — the latest
    version in the supersede chain wins.

    Note: this returns METADATA ONLY (name, description, triggers,
    version). Use `view(name)` to load full content into context.
    Loading full content here would defeat the purpose of the spec —
    skills can be large and should only enter context when needed.
    """
    sql = (
        f"SELECT {_skills_table.c.name}, {_skills_table.c.description}, "
        f"{_skills_table.c.triggers}, {_skills_table.c.version}, "
        f"{_skills_table.c.source}, {_skills_table.c.created_at}, "
        f"{_skills_table.c.deprecated}, {_skills_table.c.superseded_by}, "
        f"{_skills_table.c.use_count}, {_skills_table.c.last_used_at}, "
        f"{_skills_table.c.user_invocable} "
        f"FROM {_skills_table.name} "
    )
    if not include_deprecated:
        # Hide deprecated AND superseded-by-chained skills. The
        # "latest wins" rule: if A is superseded by B, hide A.
        # We do this in two passes for clarity (could be a join, but
        # not all skills have a superseded_by field).
        sql += (
            f"WHERE COALESCE({_skills_table.c.deprecated}, 0) = 0 "
            f"AND {_skills_table.c.superseded_by} IS NULL "
        )
    sql += f"ORDER BY {_skills_table.c.name} ASC"

    rows = conn().execute(sql).fetchall()
    items = [
        {
            "name": r["name"],
            # Description truncated to 200 chars for list view. The full
            # description lives in view(name).
            "description": (r["description"] or "")[:200],
            "triggers": json.loads(r["triggers"]) if r["triggers"] else [],
            "version": r["version"],
            "deprecated": bool(r["deprecated"]),
            "superseded_by": r["superseded_by"],
            "use_count": r["use_count"] or 0,
            "last_used_at": r["last_used_at"],
            "user_invocable": bool(r["user_invocable"])
            if r["user_invocable"] is not None
            else True,
            "uri": make_uri("skill", r["name"]),
            "source": r["source"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return shape_list(items, filter={"include_deprecated": include_deprecated})


def view(name: str) -> dict:
    """Get a single skill by name. Canonical `{uri, found, data}`.

    v2: increments `use_count` and updates `last_used_at` on each view,
    so we can identify dead skills later (use_count=0 + last_used_at
    >90d = candidate for cleanup).
    """
    from ov_mcp.shapes import shape_get

    row = (
        conn()
        .execute(
            f"SELECT {_skills_table.c.name}, {_skills_table.c.content}, "
            f"{_skills_table.c.description}, {_skills_table.c.triggers}, "
            f"{_skills_table.c.source}, {_skills_table.c.created_at}, "
            f"{_skills_table.c.version}, {_skills_table.c.requires}, "
            f"{_skills_table.c.superseded_by}, {_skills_table.c.deprecated}, "
            f"{_skills_table.c.user_invocable}, "
            f"{_skills_table.c.use_count}, {_skills_table.c.last_used_at}, "
            f"{_skills_table.c.simhash} "
            f"FROM {_skills_table.name} WHERE {_skills_table.c.name}=?",
            (name,),
        )
        .fetchone()
    )
    if row is None:
        return shape_get(make_uri("skill", name), None)

    # Bump use_count + last_used_at (best-effort; failure shouldn't break view)
    try:
        with write_conn() as c:
            c.execute(
                f"UPDATE {_skills_table.name} SET "
                f"{_skills_table.c.use_count} = COALESCE({_skills_table.c.use_count}, 0) + 1, "
                f"{_skills_table.c.last_used_at} = ? "
                f"WHERE {_skills_table.c.name} = ?",
                (time.time(), name),
            )
            c.commit()
    except Exception:
        pass  # telemetry never blocks the read path

    return shape_get(
        make_uri("skill", row["name"]),
        {
            "name": row["name"],
            "content": row["content"],
            "description": row["description"],
            "triggers": json.loads(row["triggers"]) if row["triggers"] else [],
            "source": row["source"],
            "created_at": row["created_at"],
            "version": row["version"],
            "requires": json.loads(row["requires"]) if row["requires"] else [],
            "superseded_by": row["superseded_by"],
            "deprecated": bool(row["deprecated"]),
            "user_invocable": bool(row["user_invocable"])
            if row["user_invocable"] is not None
            else True,
            "use_count": row["use_count"] or 0,
            "last_used_at": row["last_used_at"],
            "simhash": row["simhash"],
        },
    )


def delete(name: str) -> dict:
    """Delete a skill (hard delete — no audit trail needed)."""
    from ov_mcp.shapes import shape_delete

    with write_conn() as c:
        c.execute(
            f"DELETE FROM {_emb_table.name} WHERE {_emb_table.c.uri}=?",
            (make_uri("skill", name),),
        )
        c.execute(
            f"DELETE FROM {_skills_table.name} WHERE {_skills_table.c.name}=?",
            (name,),
        )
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
            .execute(
                f"SELECT {_emb_table.c.vector} FROM {_emb_table.name} "
                f"WHERE {_emb_table.c.uri}=?",
                (c["uri"],),
            )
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
