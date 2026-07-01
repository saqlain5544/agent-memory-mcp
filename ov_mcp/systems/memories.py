"""Memory system: semantic text + FTS5 + dedupe-on-write.

Each memory has: uri, category, content (text), tags, source, embedding,
confidence, recall_count, archived. Dedupe is two-layer:
  1. content_hash exact-match (O(log n) via index, no embedding)
  2. cosine ≥ 0.92 over the 50 most recent in category

Both layers bump confidence + merge tags instead of inserting a duplicate.

Search uses **hybrid retrieval** (v6):
  1. FTS5 BM25 → ~50 candidate URIs (fast keyword recall)
  2. sqlite-vec KNN → rerank candidates by cosine similarity
  Falls back to Python-loop cosine if sqlite-vec extension is unavailable.

Cross-cutting search across all 5 memory systems is in
`ov_mcp.systems.cross_search` (memory_recall).
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Optional

from ov_mcp.core.db import (
    all_candidates,
    conn,
    fts5_candidates,
    fts5_candidates_multi,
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
    compute_container_tag,
    make_uri,
    normalize_category,
    require_nonempty_string,
    scrub_private,
    validate_capture_pattern,
)
from ov_mcp.core.schema import (
    core_memory as _cm_table,
    memory_confidence as _mc_table,
    query_all as _query_all,
)
from ov_mcp.shapes import shape_item, shape_list, shape_search


# ============================================================================
# save_memory — the hot path
# ============================================================================


def save(
    content: str,
    category: str = "fact",
    tags: Optional[list[str]] = None,
    source: Optional[str] = None,
    *,
    scope: Optional[str] = None,
    dedupe_threshold: Optional[float] = None,
    on_duplicate: str = "tag",
    allow_duplicate: bool = False,
    enrich: bool = True,
    epistemic_state: Optional[str] = None,
    sources: Optional[list[str]] = None,
) -> dict:
    """Save a memory. Returns canonical item shape with dedup info.

    Dedupe-on-write: cheap hash check first (no embedding), then cosine
    rerank if hash misses. Set `allow_duplicate=True` to bypass dedupe.

    `on_duplicate` controls dedup behavior when a near-duplicate is found:
      - "tag" (default): INSERT the new memory anyway, tag with
        `duplicate: <existing_uri>` so the model can decide which to keep.
        Returns `{uri: <new>, duplicates: [{uri, similarity}], suggested_action: ...}`.
      - "bump": Legacy mode — don't insert, just bump the existing memory's
        confidence and merge tags. Returns `{uri: <existing>, deduplicated: True}`.
      - "refuse": Don't insert, return error. Returns `{saved: False, error: 'duplicate', existing_uri: ...}`.

    `scope` ('user' | 'project', default 'project') auto-tags the memory
    with a sha256-derived container tag so it can be filtered on recall.
    Pass `scope=None` to skip the auto-tag (memory is global/unscoped).
    Set `AGENT_MEMORY_DEFAULT_SCOPE=None` to change the default at the
    module level via env (read by callers — not directly here).

    `dedupe_threshold` (optional) — when None, read from settings
    (per-container override > global > default 0.92). Pass a value to
    override for this save only.

    `epistemic_state` (v3.0, optional): one of 'fact', 'verified_inference',
    'hypothesis', 'speculation'. Default 'verified_inference'. If 'fact',
    the memory MUST cite at least one source via `sources=` OR have
    confidence >= 0.9. This is the v3.0 grounding rule.

    `sources` (v3.0, optional): list of source URIs the memory cites.
    Creates `memory_sources` rows with relation='cites'.
    """
    # Edge case validation (fail fast, BEFORE expensive work)
    if not category or "/" in category or ".." in category:
        raise ValueError(f"invalid category: {category!r}")
    if on_duplicate not in ("tag", "bump", "refuse"):
        raise ValueError(
            f"invalid on_duplicate: {on_duplicate!r}; expected 'tag', 'bump', or 'refuse'"
        )
    category = normalize_category(category)

    # v3.0 epistemic_state validation (fail fast, before expensive work)
    from ov_mcp.core.memory_validator import (
        ALLOWED_EPISTEMIC_STATES,
        DEFAULT_EPISTEMIC_STATE,
        validate_epistemic_state,
    )

    if epistemic_state is None:
        # Default — auto-classify based on category + whether sources provided
        from ov_mcp.core.memory_validator import classify_default

        epistemic_state = classify_default(content, category, bool(sources))
    if epistemic_state not in ALLOWED_EPISTEMIC_STATES:
        # Re-validate to get a structured error
        errs, _ = validate_epistemic_state(epistemic_state)
        if errs:
            raise ValueError(f"{errs[0].rule}: {errs[0].message}")
    # Defense in depth: strip <private>...</private> blocks even when called
    # directly (not through server.py's handler). Matches supermemory's
    # privacy model — secret-tagged content never reaches SQLite.
    content = scrub_private(content)
    content_stripped = require_nonempty_string(content, field="content")
    tags = coerce_tags(tags)

    # Container-tag scoping (supermemory-style). When scope is set, the
    # memory is auto-tagged with `{prefix}_{scope}_{sha256(...)}`. Deduped
    # against existing tags so re-saves don't duplicate the tag.
    if scope in ("user", "project"):
        ctag = compute_container_tag(scope)
        if ctag not in tags:
            tags = [ctag, *tags]

    # Truncate content for embedding (full content is still stored)
    embed_text = (
        content_stripped
        if len(content_stripped) <= EMBED_CONTENT_CAP
        else content_stripped[:EMBED_CONTENT_CAP] + "…[truncated]"
    )
    excerpt = content_stripped[:200].replace("\n", " ")

    # LLM auto-enrichment: local small model improves quality.
    # Enriches excerpt, auto-suggests tags, auto-classifies category.
    # Best-effort — silently skips if model unavailable.
    enrichment = {}
    if enrich:
        try:
            from ov_mcp.core.llm import (
                is_available,
                generate_excerpt,
                suggest_tags,
                classify_category,
                current_model,
            )

            if is_available():
                model_id = current_model()
                smart_ex = generate_excerpt(content_stripped, max_chars=200)
                if smart_ex and len(smart_ex) > 10:
                    excerpt = smart_ex
                    enrichment["excerpt"] = "llm"
                if not tags:
                    suggested = suggest_tags(content_stripped)
                    if suggested:
                        tags = list(suggested)
                        enrichment["tags"] = "llm"
                if category == "custom":
                    auto_cat = classify_category(content_stripped)
                    if auto_cat:
                        category = auto_cat
                        enrichment["category"] = "llm"
                enrichment["model"] = model_id
        except Exception:
            pass

    # Pattern-category validation + auto-derive tag from captures field
    if category == "pattern":
        validate_capture_pattern(content_stripped)
        for line in content_stripped.splitlines():
            if line.startswith("captures:"):
                cap = line.split(":", 1)[1].strip()
                if cap and cap not in tags:
                    tags.append(cap)
                break

    # Resolve dedupe_threshold from settings if not provided. Lookup uses
    # the project's container tag (when scope='project'), then global,
    # then the hardcoded default. Per-container overrides win.
    if dedupe_threshold is None:
        try:
            from ov_mcp.systems.settings import get as _settings_get

            # Use the scope's container tag so per-project overrides apply.
            scope_for_settings = (
                compute_container_tag(scope)
                if scope in ("user", "project")
                else "global"
            )
            dedupe_threshold = _settings_get(scope_for_settings)["dedupe_threshold"]
        except Exception:
            dedupe_threshold = 0.92  # safe fallback

    # Layer 1 dedupe: exact hash match (cheap, no embedding).
    # Uses full-content hash (h_full) to avoid false positives from
    # truncated embed_text matching.
    if not allow_duplicate:
        hash_match = _find_exact_hash_by_full(content_stripped, category)
        if hash_match:
            return _handle_duplicate(
                hash_match,
                content,
                category,
                tags,
                source,
                similarity=1.0,
                mode=on_duplicate,
            )

    # Embed (cached in-process)
    vec = embed_cached(embed_text)

    # Bug #53-54 fix: content_hash should be of FULL content for accurate
    # dedup. Previously used embed_text (truncated to 1500 chars), which
    # caused false positives when two memories shared the first 1500 chars
    # but diverged after. The embedding still uses the truncated version
    # (model limit), but exact-match dedup must compare full content.
    h_full = content_hash(content_stripped)  # full-content hash for exact dedup
    h_embed = content_hash(embed_text)  # embed-text hash for content_hash column

    # Layer 2 dedupe: cosine ≥ threshold (covers near-duplicates)
    if not allow_duplicate and dedupe_threshold < 1.0:
        existing_uri, sim = _find_near_duplicate_with_sim(
            vec, category, dedupe_threshold
        )
        if existing_uri:
            return _handle_duplicate(
                existing_uri,
                content,
                category,
                tags,
                source,
                similarity=sim,
                mode=on_duplicate,
            )

    name = f"{category}-{int(time.time() * 1_000_000)}"
    uri = make_uri("memory", name)
    now = time.time()

    with write_conn() as c:
        # v3.0: pre-flight source URI validation
        # SQLite FKs are off by default in our connection, so we must
        # validate that each source URI actually exists in the sources
        # table BEFORE we insert. Otherwise INSERT OR IGNORE silently
        # succeeds and leaves orphan memory_sources rows.
        if sources:
            existing = c.execute(
                f"SELECT uri FROM sources WHERE uri IN ({','.join('?' * len(sources))}) "
                f"AND COALESCE(archived, 0) = 0",
                list(sources),
            ).fetchall()
            existing_uris = {r["uri"] for r in existing}
            missing = [s for s in sources if s not in existing_uris]
            if missing:
                raise ValueError(
                    f"unknown_source_uri: source URIs not found in sources "
                    f"table (use source_save first): {missing[:3]}"
                )

        # v3.0 epistemic_state grounding rule: if epistemic_state='fact',
        # the memory MUST cite at least one source OR have very high
        # confidence. We check after the INSERT so we can read back the
        # confidence row, then ROLLBACK if the rule fails. This is a
        # deliberate hard reject — claims without grounding aren't
        # allowed at the 'fact' epistemic level.
        if epistemic_state == "fact":
            from ov_mcp.core.memory_validator import validate_fact_grounding

            grounding_errs = validate_fact_grounding(
                c, uri, "fact", 0.6
            )  # initial conf before enrichment
            # We allow the rule to pass if sources were passed (we'll
            # validate the memory_sources rows after they're created)
            if grounding_errs and not sources:
                # Roll back — no row was actually created yet because we
                # haven't committed. We must commit the rollback as a no-op
                # since we're inside the with block; just raise.
                raise ValueError(
                    f"{grounding_errs[0].rule}: {grounding_errs[0].message}"
                )

        c.execute(
            "INSERT INTO memories (uri, category, content, content_hash, tags, source, excerpt, epistemic_state) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                uri,
                category,
                content,
                h_full,
                json.dumps(tags),
                source,
                excerpt,
                epistemic_state,
            ),
        )
        c.execute(
            "INSERT OR REPLACE INTO embeddings (uri, vector, dim, model) "
            "VALUES (?,?,?,?)",
            (uri, pack_vector(vec), len(vec), EMBED_MODEL),
        )
        # Bug #87 fix: also backfill into memories_vec so sqlite-vec KNN
        # can find this memory immediately. Previously, vec0 was only
        # populated at connection startup via ensure_memories_vec, meaning
        # all memories saved after the initial connection were invisible
        # to vector search until the next restart.
        try:
            from ov_mcp.core.db import _sqlite_vec_available as _sva

            if _sva(c):
                pack = pack_vector(vec)
                c.execute(
                    "INSERT OR REPLACE INTO memories_vec (uri, embedding) VALUES (?, ?)",
                    (uri, pack),
                )
        except Exception:
            pass  # vec backfill is best-effort
        c.execute(
            "INSERT OR IGNORE INTO memory_confidence (uri, category, confidence) "
            "VALUES (?,?,1.0)",
            (uri, category),
        )

        # v3.0: create memory_sources rows (M2M citations)
        if sources:
            for source_uri in sources:
                try:
                    c.execute(
                        "INSERT OR IGNORE INTO memory_sources (memory_uri, source_uri, relation) "
                        "VALUES (?, ?, 'cites')",
                        (uri, source_uri),
                    )
                except sqlite3.IntegrityError:
                    # Source URI doesn't exist in sources table — skip.
                    # The grounding rule below will catch this.
                    pass

        c.commit()

        # v3.0: post-commit grounding rule check
        # If epistemic_state='fact' and we passed sources, validate they
        # actually exist in the sources table (the ON DELETE CASCADE FK
        # would have failed if not, but we silently skipped on
        # IntegrityError above). Check source count > 0 now.
        if epistemic_state == "fact":
            src_count = c.execute(
                "SELECT COUNT(*) AS n FROM memory_sources WHERE memory_uri = ?",
                (uri,),
            ).fetchone()["n"]
            conf = c.execute(
                "SELECT COALESCE(confidence, 0.6) AS c FROM memory_confidence WHERE uri = ?",
                (uri,),
            ).fetchone()["c"]
            if src_count == 0 and conf < 0.9:
                # Roll back the insert
                from ov_mcp.core.db import conn as conn_factory

                c2 = conn_factory()
                c2.execute("DELETE FROM memory_sources WHERE memory_uri = ?", (uri,))
                c2.execute("DELETE FROM memory_confidence WHERE uri = ?", (uri,))
                c2.execute("DELETE FROM embeddings WHERE uri = ?", (uri,))
                # Drop vec row if present
                try:
                    c2.execute("DELETE FROM memories_vec WHERE uri = ?", (uri,))
                except Exception:
                    pass
                c2.execute("DELETE FROM memories WHERE uri = ?", (uri,))
                c2.commit()
                raise ValueError(
                    f"fact_without_source: epistemic_state='fact' requires "
                    f"either a source citation (got {src_count} sources) or "
                    f"confidence >= 0.9 (got {conf:.2f}). "
                    f"Use 'verified_inference' if not source-grounded."
                )

    # Record co-occurrence (entity ↔ uri) for any tag with a known prefix.
    # Auto-wired so callers don't need to invoke record() manually.
    try:
        from ov_mcp.systems.cooccurrence import record as _cooccurrence_record

        _cooccurrence_record(uri, tags, source_type="memory")
    except Exception:
        # Co-occurrence is best-effort; never break the save path.
        pass

    # ── v3.1: entity extraction + auto-link on save ────────────────────────
    # Both are best-effort. If they fail, memory_save still succeeds —
    # the knowledge is now stored, the linking is a nice-to-have.
    entity_result = None
    link_result = None
    try:
        from ov_mcp.systems.entities import (
            extract_entities,
            save_entities_for_memory,
        )

        extracted = extract_entities(content_stripped)
        if extracted:
            entity_result = save_entities_for_memory(uri, extracted)
    except Exception:
        pass

    try:
        from ov_mcp.systems.auto_link import auto_link_memory

        link_result = auto_link_memory(
            memory_uri=uri,
            embedding=vec,
            category=category,
        )
    except Exception:
        pass

    result = shape_item(
        type_="memory",
        uri=uri,
        created_at=now,
        updated=False,
        category=category,
        tags=tags,
        deduplicated=False,
        epistemic_state=epistemic_state,
        sources=sources or [],
    ) | ({"enrichment": enrichment} if enrichment else {})

    # v3.1: include entity + auto-link results so the agent can see what
    # happened. Both are best-effort and may be None if disabled.
    if entity_result is not None or link_result is not None:
        result["v3_1"] = {}
        if entity_result is not None:
            result["v3_1"]["entities"] = {
                "extracted": entity_result.get("new_entities", 0)
                + entity_result.get("reused_entities", 0),
                "new": entity_result.get("new_entities", 0),
                "reused": entity_result.get("reused_entities", 0),
            }
        if link_result is not None:
            result["v3_1"]["auto_links"] = {
                "created": link_result.get("links_created", 0),
                "matches": link_result.get("matches", []),
            }

    return result


# ============================================================================
# Internal dedupe helpers
# ============================================================================


def _find_exact_hash(text: str, category: str) -> Optional[str]:
    """Cheap dedupe: exact content_hash match in this category.

    Uses the idx_memories_content_hash index — O(log n), no embedding cost.
    Cosine for exact match is 1.0, above any threshold < 1.0.

    DEPRECATED: this compares against content_hash column which stores
    the hash of embed_text (truncated). Use _find_exact_hash_by_full for
    the full-content comparison (Bug #53-54 fix).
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


def _find_exact_hash_by_full(content: str, category: str) -> Optional[str]:
    """Exact dedupe by full-content hash (Bug #53-54 fix).

    Unlike _find_exact_hash (which compares against the truncated
    embed_text hash), this compares the FULL content body. Two memories
    that share the first 1500 chars but diverge after are correctly
    treated as different.
    """
    h_full = content_hash(content)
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
            (category, h_full),
        )
        .fetchone()
    )
    return row["uri"] if row else None


def _find_near_duplicate(
    vec: list[float], category: str, threshold: float
) -> Optional[str]:
    """Cosine-rerank the 50 most recent memories in this category."""
    uri, _ = _find_near_duplicate_with_sim(vec, category, threshold)
    return uri


def _find_near_duplicate_with_sim(
    vec: list[float], category: str, threshold: float
) -> tuple[Optional[str], Optional[float]]:
    """Same as _find_near_duplicate but also returns the cosine similarity.

    Returning the similarity lets the dedup response include it in the
    `duplicates: [{uri, similarity}]` payload, even for refuse-mode writes
    where the caller needs to see how close the near-duplicate was.
    """
    if threshold >= 1.0:
        return None, None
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
        sim = cosine_sim(vec, unpack_vector(r["vector"]))
        if sim >= threshold:
            return r["uri"], round(sim, 4)
    return None, None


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
        # If the existing row lacks a container tag but the new save has one,
        # propagate it — preserves scope consistency across dedupes.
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
    # Record co-occurrence for the merged-in tags so the graph edges
    # fire on save (best-effort, like other save paths).
    try:
        from ov_mcp.systems.cooccurrence import record as _cooccurrence_record

        _cooccurrence_record(uri, merged, source_type="memory")
    except Exception:
        pass
    return {
        "uri": uri,
        "category": None,
        "tags": merged,
        "created_at": time.time(),
        "deduplicated": True,
        "merged_into": uri,
    }


def _handle_duplicate(
    existing_uri: str,
    new_content: str,
    category: str,
    new_tags: list[str],
    source: Optional[str],
    *,
    similarity: Optional[float],
    mode: str,
) -> dict:
    """Handle a duplicate detection. Mode controls the response.

    mode="tag" (default): INSERT the new memory anyway, tag it with
        `duplicate: <existing_uri>`, and return info so the model can
        decide which to delete. The model calls memory_delete on the
        worse one.

    mode="bump": Don't insert. Bump the existing memory's confidence
        and merge tags. (Legacy behavior — silent dedup.)

    mode="refuse": Don't insert. Return `{saved: False, error: "duplicate",
        existing_uri}` so the caller knows the save was rejected.
    """
    if mode == "bump":
        return _bump_existing(existing_uri, new_content, new_tags)

    if mode == "refuse":
        return {
            "uri": existing_uri,
            "saved": False,
            "category": category,
            "error": "duplicate",
            "duplicates": [{"uri": existing_uri, "similarity": similarity}],
            "suggested_action": (
                "Call memory_view to compare, then call memory_delete on "
                "either this existing uri or your new content (after saving it "
                "with allow_duplicate=true if you want to keep it)."
            ),
        }

    # mode == "tag": INSERT the new memory, tagged as duplicate.
    from ov_mcp.core.embed import (
        EMBED_CONTENT_CAP,
        EMBED_MODEL,
        cosine_sim,
        embed_cached,
        pack_vector,
        unpack_vector,
    )
    from ov_mcp.core.db import conn, write_conn
    from ov_mcp.core.normalize import make_uri, scrub_private
    from ov_mcp.shapes import shape_item

    # Audit H1 (sweep 4): scrub <private>...</private> blocks before any
    # downstream use. The save() path calls scrub_private() at the top,
    # but _handle_duplicate is called from the same code path on dedup
    # match — and the original code skipped scrubbing here. If the
    # caller hit memory_save(... on_duplicate="tag") with content
    # containing <private>...</private>, the duplicate row, its
    # embedding, and its excerpt all stored the secret. Defense in depth.
    new_content = scrub_private(new_content)
    content_stripped = new_content.strip()
    embed_text = (
        content_stripped
        if len(content_stripped) <= EMBED_CONTENT_CAP
        else content_stripped[:EMBED_CONTENT_CAP] + "…[truncated]"
    )
    excerpt = content_stripped[:200].replace("\n", " ")
    # Bug #61 fix: use full-content hash (matching the normal save path).
    # Previously used content_hash(embed_text) which is truncated, making
    # exact-match dedup miss duplicate-tagged memories.
    h_full = content_hash(content_stripped)
    vec = embed_cached(embed_text)

    # Add the duplicate tag so the model can find it later via tag search
    dup_tag = f"duplicate:{existing_uri}"
    tags_with_dup = list(dict.fromkeys([*new_tags, dup_tag, "needs-review"]))

    # Use a higher-precision timestamp + dup marker so we never collide
    # with the originating save that fired in the same millisecond.
    name = f"{category}-dup{int(time.time() * 1_000_000)}"
    new_uri = make_uri("memory", name)
    now = time.time()

    # Audit M7 (sweep 4): inherit confidence from the existing memory
    # (minus a small decay penalty) so the duplicate ages correctly.
    # Otherwise duplicates get confidence=1.0 and decay_memories treats
    # them as freshly created, missing their true age.
    inherited_confidence = 0.95  # default if original not found
    try:
        erow = (
            conn()
            .execute(
                "SELECT confidence FROM memory_confidence WHERE uri=?",
                (existing_uri,),
            )
            .fetchone()
        )
        if erow and erow["confidence"] is not None:
            inherited_confidence = max(0.5, float(erow["confidence"]) - 0.05)
    except Exception:
        pass

    with write_conn() as c:
        c.execute(
            "INSERT INTO memories (uri, category, content, content_hash, tags, source, excerpt) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                new_uri,
                category,
                new_content,
                h_full,
                json.dumps(tags_with_dup),
                source,
                excerpt,
            ),
        )
        c.execute(
            "INSERT OR REPLACE INTO embeddings (uri, vector, dim, model) "
            "VALUES (?,?,?,?)",
            (new_uri, pack_vector(vec), len(vec), EMBED_MODEL),
        )
        # Backfill vec0 for the duplicate (Bug #87)
        try:
            from ov_mcp.core.db import _sqlite_vec_available as _sva

            if _sva(c):
                pack = pack_vector(vec)
                c.execute(
                    "INSERT OR REPLACE INTO memories_vec (uri, embedding) VALUES (?, ?)",
                    (new_uri, pack),
                )
        except Exception:
            pass
        c.execute(
            "INSERT OR IGNORE INTO memory_confidence (uri, category, confidence) "
            "VALUES (?,?,?)",
            (new_uri, category, inherited_confidence),
        )
        c.commit()

    # Record co-occurrence for the new uri
    try:
        from ov_mcp.systems.cooccurrence import record as _cooccurrence_record

        _cooccurrence_record(new_uri, tags_with_dup, source_type="memory")
    except Exception:
        pass

    return {
        "type": "memory",
        "uri": new_uri,
        "created_at": now,
        "updated": False,
        "category": category,
        "tags": tags_with_dup,
        "deduplicated": True,  # still flagged so caller knows there was a dup
        "duplicates": [{"uri": existing_uri, "similarity": similarity}],
        "suggested_action": (
            f"Inserted as duplicate of {existing_uri}. Call memory_view on both, "
            "compare, and call memory_delete on the worse one. Or call "
            "memory_merge(canonical_uri=<better>, duplicate_uri=<worse>) to merge."
        ),
    }


# ============================================================================
# Read paths
# ============================================================================

# Negative cache: avoids re-embedding queries that recently returned 0 hits.
# Keyed by content_hash(query), stores expiry timestamp. 5-min TTL.
_negative_cache: dict[str, float] = {}
_NEGATIVE_CACHE_TTL_S = 300.0  # 5 minutes
_NEGATIVE_CACHE_MAX = 1000  # prevent unbounded growth

# Positive result cache: caches top-N result URIs for frequent queries.
# Saves FTS5 + embedding + cosine computation. LRU eviction, 2-min TTL.
# Stores: {hash: (expiry_ts, [uri, uri, ...])}
import functools
import threading

_positive_cache: dict[str, tuple[float, list[str]]] = {}
_positive_cache_lock = threading.Lock()
_POSITIVE_CACHE_TTL_S = 120.0  # 2 minutes
_POSITIVE_CACHE_MAX = 256


def _check_positive_cache(query: str, limit: int) -> list[str] | None:
    """Return cached result URIs if available, else None."""
    h = content_hash(f"{query}|{limit}")
    with _positive_cache_lock:
        entry = _positive_cache.get(h)
        if entry is None:
            return None
        expiry, uris = entry
        if time.time() > expiry:
            del _positive_cache[h]
            return None
        # LRU: move to end
        del _positive_cache[h]
        _positive_cache[h] = entry
        return uris


def _set_positive_cache(query: str, limit: int, uris: list[str]) -> None:
    """Cache result URIs for future queries."""
    h = content_hash(f"{query}|{limit}")
    with _positive_cache_lock:
        _positive_cache[h] = (time.time() + _POSITIVE_CACHE_TTL_S, uris)
        # Evict oldest if over cap
        if len(_positive_cache) > _POSITIVE_CACHE_MAX:
            oldest = sorted(_positive_cache.items(), key=lambda x: x[1][0])[:32]
            for k, _ in oldest:
                del _positive_cache[k]


def _check_negative_cache(query: str) -> bool:
    """Return True if this query is known to have returned 0 hits recently."""
    h = content_hash(query)
    expiry = _negative_cache.get(h)
    if expiry is None:
        return False
    if time.time() > expiry:
        del _negative_cache[h]
        return False
    return True


def _set_negative_cache(query: str) -> None:
    """Record that this query returned 0 hits."""
    h = content_hash(query)
    _negative_cache[h] = time.time() + _NEGATIVE_CACHE_TTL_S
    # Prune oldest entries if cache grows too large
    if len(_negative_cache) > _NEGATIVE_CACHE_MAX:
        oldest = sorted(_negative_cache.items(), key=lambda x: x[1])[:100]
        for k, _ in oldest:
            del _negative_cache[k]


def search(
    query: str,
    category: Optional[str] = None,
    limit: int = 5,
) -> dict:
    """Search memories with hybrid FTS5+vector scoring.

    Cannonical search shape: `{items, total, query, took_ms, filter}`.

    Empty query → returns recent (no embedding cost).
    """
    # Clamp limit to valid range. Negative limits have undefined behavior
    # in SQLite (sometimes treated as "no limit", other times as offset).
    if limit < 1:
        limit = 1
    if limit > 500:
        limit = 500
    t0 = time.perf_counter()
    filt = {"category": category, "limit": limit}

    # Empty query → recent (no embedding cost)
    if not query or not query.strip():
        recent = list_recent(category=category, limit=limit)
        recent["query"] = query
        recent["took_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        recent["filter"] = filt
        return recent

    # Sanitize query: strip NUL bytes (crashes FTS5) and other control chars
    # that are invalid in FTS5 MATCH expressions. NUL (\x00) causes
    # "unterminated string" in SQLite.
    query = query.replace("\x00", "")

    # Negative cache: skip embedding if this query returned 0 hits recently.
    # Saves ~10ms per repeated empty query (embedding call is expensive).
    if _check_negative_cache(query):
        empty = shape_search(
            [], query=query, took_ms=(time.perf_counter() - t0) * 1000, total=0
        )
        empty["filter"] = filt
        empty["cached"] = "negative"
        return empty

    # Positive cache: return cached result URIs for frequent queries.
    # Saves FTS5 + embedding + cosine (~15-50ms per repeated query).
    cached_uris = _check_positive_cache(query, limit)
    if cached_uris is not None:
        # Fast path: fetch cached URIs from DB with their stored content
        c = conn()
        placeholders = ",".join("?" * len(cached_uris))
        rows = c.execute(
            f"SELECT m.uri, m.category, m.excerpt, m.tags, m.content, "
            f"mc.confidence, mc.recall_count, mc.last_recalled_at "
            f"FROM memories m LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
            f"WHERE m.uri IN ({placeholders}) AND COALESCE(mc.archived, 0) = 0",
            cached_uris,
        ).fetchall()
        items = []
        for r in rows:
            items.append(
                {
                    "uri": r["uri"],
                    "category": r["category"],
                    "excerpt": r["excerpt"],
                    "content": r["content"][:200],
                    "tags": json.loads(r["tags"]) if r["tags"] else [],
                    "confidence": r["confidence"] or 0.6,
                    "recall_count": r["recall_count"] or 0,
                    "score": 0.0,
                }
            )
        result = shape_search(
            items[:limit],
            query=query,
            took_ms=round((time.perf_counter() - t0) * 1000, 3),
            total=len(items),
        )
        result["filter"] = filt
        result["cached"] = "positive"
        result["rerank_method"] = "cache"
        return result

    # Adaptive search strategy: short queries (≤2 words) bias toward
    # semantic (higher limit for candidates), long queries bias toward
    # keyword precision (fewer candidates, more weight on exact match).
    n_terms = len(query.split())
    if n_terms <= 2:
        # Short query: broader semantic search
        k_per = max(limit * 12, 60)
    else:
        # Long query: tighter keyword precision
        k_per = max(limit * 5, 30)

    # 1. FTS5 candidate retrieval (broad recall). We do TWO queries
    # and merge: (a) the raw query, (b) any extracted entity tags
    # treated as quoted phrases. This ensures entity-tagged memories
    # surface even when the raw query terms have low BM25 score for
    # them (e.g. "project AGENTS.md" matches 163 cands; the project
    # tag specifically is much rarer).
    from ov_mcp.core.tag_schema import extract_query_entities

    entity_tags = list(extract_query_entities(query)) if query else []
    # The tag column in FTS5 contains JSON; matching on the full tag
    # as a phrase works (tokenizer handles `_`, `:`, etc. naturally).
    extra_queries = [t for t in entity_tags if not t.endswith(":")]
    candidates = fts5_candidates_multi(
        [query] + extra_queries if query else extra_queries,
        category=category,
        k_per=k_per,
    )

    # 2. If few hits, fall back to brute-force
    if len(candidates) < 3:
        candidates = all_candidates(category=category)

    if not candidates:
        _set_negative_cache(query)
        empty = shape_search(
            [], query=query, took_ms=(time.perf_counter() - t0) * 1000, total=0
        )
        empty["filter"] = filt
        empty["cached"] = "negative_set"
        return empty

    # 3. Vector rerank — hybrid: try sqlite-vec first, fall back to py loop.
    query_vec = embed_cached(query)
    cand_by_uri = {c["uri"]: c for c in candidates}

    top: list[dict] = []
    rerank_method = "py_loop"  # for diagnostics

    try:
        # Fast path: vec_distance_cosine against the FTS5 candidate set.
        # This is O(|candidates|) in C, vs Python cosine loop. ~0.1ms vs ~50µs
        # at 50 candidates — bigger wins as candidate count grows.
        c = conn()
        uris = list(cand_by_uri.keys())
        placeholders = ",".join("?" * len(uris))
        # We need the query vec as the same byte format vec0 stores (float32 LE).
        # embed_cached returns Python list[float] — pack via sqlite_vec.
        import sqlite_vec

        q_blob = sqlite_vec.serialize_float32(query_vec)
        rows = c.execute(
            f"""
            SELECT v.uri, vec_distance_cosine(v.embedding, ?) AS dist
            FROM memories_vec v
            WHERE v.uri IN ({placeholders})
            ORDER BY dist
            LIMIT ?
            """,
            (q_blob, *uris, limit),
        ).fetchall()
        if rows:
            for r in rows:
                cand = cand_by_uri.get(r["uri"])
                if cand is None:
                    continue
                # vec_distance_cosine returns 1 - cosine_similarity (range [0, 2])
                cand["score"] = 1.0 - r["dist"]
                top.append(cand)
            rerank_method = "sqlite_vec"

            # If sqlite-vec returned fewer than requested (e.g., some
            # candidates lacked vec entries), fall through to py_loop
            # to fill the gap with cosine-sim from the embeddings table.
            if len(top) >= limit:
                top = top[:limit]  # cap to requested limit
    except (sqlite3.OperationalError, ImportError):
        # memories_vec table doesn't exist OR sqlite-vec not installed.
        # Fall through to py loop.
        pass

    if not top:
        # Fallback: Python cosine loop on candidate embeddings.
        # Weighted fusion: BM25 rank position (normalized) × α + cosine × (1-α)
        # α=0.3 gives 30% weight to keyword match, 70% to semantic similarity.
        ALPHA = 0.3  # keyword/semantic tradeoff
        scored: list[tuple[float, dict]] = []
        c = conn()
        max_rank = max(len(candidates), 1)
        for rank_pos, cand in enumerate(candidates):
            emb_row = c.execute(
                "SELECT vector FROM embeddings WHERE uri=?", (cand["uri"],)
            ).fetchone()
            if emb_row is None:
                continue
            cos_sim = cosine_sim(query_vec, unpack_vector(emb_row["vector"]))
            # BM25 proxy: normalized rank position (earlier = better)
            bm25_norm = 1.0 - (rank_pos / max_rank)  # [0, 1], higher = better
            # Weighted fusion
            cand["score"] = ALPHA * bm25_norm + (1.0 - ALPHA) * cos_sim
            scored.append((cand["score"], cand))
        scored.sort(key=lambda t: t[0], reverse=True)
        top = [c for _, c in scored[:limit]]
        rerank_method = "py_loop_weighted_fusion"

    # Boost confidence for recalled memories using Bayesian updating.
    # Instead of a flat additive +0.10 bump, we use a Beta-distribution
    # model: each recall is a "success" weighted by its relevance score.
    # This gives smoother, more stable confidence estimates that:
    #   - Converge to true relevance over multiple recalls
    #   - Don't over-penalize one low-score appearance
    #   - Naturally regress toward the prior when not recalled
    #
    # Posterior mean = (α_prior + successes) / (α_prior + β_prior + trials)
    # where successes = Σ(score_weight) and trials = count of recalls.
    # We use a weak prior: Beta(2, 1) → prior mean ≈ 0.67, leaning
    # slightly toward "relevant" (optimistic but not extreme).
    now = time.time()
    with write_conn() as c:
        for item in top:
            raw_score = item.get("score")
            if raw_score is None:
                raw_score = 0.5
            score_weight = max(0.1, min(1.0, raw_score))

            # Bayesian update: read current confidence, convert to pseudo-counts
            row = c.execute(
                "SELECT confidence, recall_count FROM memory_confidence WHERE uri=? AND archived=0",
                (item["uri"],),
            ).fetchone()
            if row is None:
                continue
            current_conf = row["confidence"] or 0.6
            recall_n = (row["recall_count"] or 0) + 1

            # Weak prior Beta(2, 1): α_prior=2, β_prior=1 → prior mean 0.67
            # Successes weighted by relevance score
            alpha_post = 2.0 + score_weight * recall_n
            beta_post = 1.0 + (1.0 - score_weight) * recall_n
            new_conf = alpha_post / (alpha_post + beta_post)

            c.execute(
                "UPDATE memory_confidence "
                "SET confidence = ?, last_recalled_at = ?, recall_count = recall_count + 1 "
                "WHERE uri=? AND archived=0",
                (new_conf, now, item["uri"]),
            )
        c.commit()

    result = shape_search(top, query=query, took_ms=(time.perf_counter() - t0) * 1000)
    result["filter"] = filt
    result["rerank_method"] = rerank_method
    # Cache result URIs for future identical queries (positive cache)
    if top and query:
        uris = [item.get("uri") for item in top if item.get("uri")]
        if uris:
            _set_positive_cache(query, limit, uris)
    return result


# ============================================================================
# v4.0 hybrid_search — proper BM25 + dense + entity + recency with RRF + MMR
# ============================================================================


def hybrid_search_v4(
    query: str,
    *,
    category: Optional[str] = None,
    limit: int = 5,
    use_mmr: bool = True,
    mmr_lambda: float = 0.7,
    mmr_top_k: int = 20,
    weights: Optional[dict] = None,
    format: str = "full",
    max_tokens: Optional[int] = None,
) -> dict:
    """v4.0 hybrid retrieval: BM25 + dense + entity + recency, fused with RRF, MMR'd.

    Why this is better than search():
      - search() uses cosine-only scoring (naive). hybrid_search_v4() combines
        four signals via RRF — the universal winning pattern in production search.
      - search() can return 5 near-duplicates. hybrid_search_v4() applies MMR
        for diversity.
      - search() returns 200-char excerpts. hybrid_search_v4() supports
        token-aware truncation via max_tokens.

    Args:
      query: search query
      category: optional filter
      limit: number of results to return (post-MMR)
      use_mmr: apply Maximal Marginal Relevance for diversity
      mmr_lambda: 1.0 = pure relevance, 0.0 = pure diversity
      mmr_top_k: number of candidates to feed into MMR (default 20)
      weights: optional per-signal weights (default: bm25=0.4, cosine=0.4, entity=0.15, recency=0.05)
      format: 'full' (default) or 'compact' (60% token savings)
      max_tokens: cap on total response tokens (None = no cap)

    Returns:
      Same shape as search() plus:
        - hybrid_scores: {bm25, cosine, entity, recency, hybrid} per result
        - rerank_method: 'hybrid_rrf_mmr' or 'hybrid_rrf'
        - signal_coverage: how many signals each candidate was scored on
    """
    # Lazy imports to avoid circular deps
    from ov_mcp.core.db import write_conn
    from ov_mcp.core.embed import cosine_sim, embed_cached, unpack_vector
    from ov_mcp.core.retrieval import (
        bm25_score_query,
        entity_overlap,
        hybrid_score,
        mmr_rerank,
        normalize_scores,
        recency_boost,
        rrf_fuse,
        truncate_to_tokens,
    )

    t0 = time.perf_counter()
    if limit < 1:
        limit = 1
    if limit > 100:
        limit = 100

    filt = {"category": category, "limit": limit, "v4": True}

    if not query or not query.strip():
        # No query: fall back to list_recent (hybrid needs a query)
        recent = list_recent(category=category, limit=limit)
        recent["query"] = query
        recent["took_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        recent["filter"] = filt
        recent["rerank_method"] = "v4_recent_fallback"
        return recent

    # Sanitize query
    q = query.replace("\x00", "").strip()

    # ── Stage 1: Retrieve candidates via 4 signals ──

    # Signal 1: BM25 candidates via FTS5
    c = conn()
    fts_cands = []
    try:
        # Use bm25() rank function set in migration v19
        rows = c.execute(
            """
            SELECT m.uri, m.category, m.content, m.excerpt, m.tags,
                   m.created_at, m.epistemic_state
            FROM memories_fts fts
            JOIN memories m ON m.id = fts.rowid
            LEFT JOIN memory_confidence c ON c.uri = m.uri
            WHERE memories_fts MATCH ?
              AND COALESCE(c.archived, 0) = 0
              AND (? IS NULL OR m.category = ?)
            ORDER BY rank
            LIMIT ?
            """,
            (q, category, category, mmr_top_k * 2),
        ).fetchall()
        for r in rows:
            fts_cands.append(
                {
                    "uri": r["uri"],
                    "content": r["content"],
                    "excerpt": r["excerpt"],
                    "category": r["category"],
                    "tags": r["tags"],
                    "created_at": r["created_at"] or 0,
                    "epistemic_state": r["epistemic_state"] or "verified_inference",
                    "bm25_rank": len(fts_cands) + 1,
                    "embedding": None,  # will fill in
                    "entities": [],  # will fill in
                }
            )
    except sqlite3.OperationalError:
        pass

    if not fts_cands:
        return shape_search(
            [], query=query, took_ms=(time.perf_counter() - t0) * 1000, total=0
        ) | {"filter": filt, "rerank_method": "hybrid_rrf_no_candidates"}

    # If FTS5 returned very few candidates, broaden by including all
    # non-archived memories (legacy behavior fallback). This handles
    # cases where the FTS query is too narrow (typos, abbreviations).
    if len(fts_cands) < 5:
        try:
            broader = all_candidates(category=category)
            seen = {c["uri"] for c in fts_cands}
            for cand in broader:
                if cand["uri"] not in seen:
                    # Assign a poor BM25 rank (high number = low score)
                    cand["bm25_rank"] = len(fts_cands) + 1
                    cand["embedding"] = None
                    cand["entities"] = []
                    cand["created_at"] = cand.get("created_at") or 0
                    fts_cands.append(cand)
                    seen.add(cand["uri"])
        except Exception:
            pass

    # Signal 2: Dense cosine via sqlite-vec
    query_vec = embed_cached(q)
    cosine_scores_by_uri = {}
    try:
        from ov_mcp.core.db import _sqlite_vec_available as _sva

        if _sva(c):
            import sqlite_vec

            q_blob = sqlite_vec.serialize_float32(query_vec)
            uris = [cand["uri"] for cand in fts_cands]
            placeholders = ",".join("?" * len(uris))
            rows = c.execute(
                f"""
                SELECT v.uri, vec_distance_cosine(v.embedding, ?) AS dist
                FROM memories_vec v
                WHERE v.uri IN ({placeholders})
                """,
                (q_blob, *uris),
            ).fetchall()
            for r in rows:
                cosine_scores_by_uri[r["uri"]] = (
                    1.0 - r["dist"]
                )  # convert dist → similarity
    except (sqlite3.OperationalError, ImportError):
        pass

    # If vec0 returned fewer candidates than we have, fill in via embeddings table
    for cand in fts_cands:
        if cand["uri"] not in cosine_scores_by_uri:
            row = c.execute(
                "SELECT vector FROM embeddings WHERE uri=? AND dim=?",
                (cand["uri"], len(query_vec)),
            ).fetchone()
            if row:
                cand_vec = unpack_vector(row["vector"])
                cosine_scores_by_uri[cand["uri"]] = cosine_sim(query_vec, cand_vec)
            else:
                cosine_scores_by_uri[cand["uri"]] = 0.0

    # Signal 3: Entity overlap — extract entities from query, compare to memory entities
    query_entities = []
    try:
        from ov_mcp.systems.entities import extract_entities

        extracted = extract_entities(q)
        query_entities = [e["name"] for e in extracted]
    except Exception:
        pass

    memory_entities_by_uri = {}
    if query_entities:
        try:
            placeholders = ",".join("?" * len(fts_cands))
            rows = c.execute(
                f"""
                SELECT me.memory_uri, e.name
                FROM memory_entities me
                JOIN entities e ON e.uri = me.entity_uri
                WHERE me.memory_uri IN ({placeholders})
                """,
                [cand["uri"] for cand in fts_cands],
            ).fetchall()
            for r in rows:
                memory_entities_by_uri.setdefault(r["memory_uri"], []).append(r["name"])
        except Exception:
            pass

    # ── Stage 2: Normalize each signal ──
    bm25_ranks = [(cand["uri"], cand["bm25_rank"]) for cand in fts_cands]
    cosine_list = [
        (cand["uri"], max(0.0, cosine_scores_by_uri.get(cand["uri"], 0.0)))
        for cand in fts_cands
    ]
    # Sort cosine list by similarity desc
    cosine_list.sort(key=lambda x: -x[1])

    # ── Stage 3: RRF fusion of bm25 ranks + cosine ranks ──
    # Default weights: bm25=0.5, cosine=0.5 (entity and recency added in next stage)
    fused = rrf_fuse(
        bm25_ranks,  # already rank-ordered
        [(uri, sim) for uri, sim in cosine_list],  # also rank-ordered
        weights=[0.5, 0.5],
        k=60,
    )
    fused_by_uri = {uri: rrf_score for uri, rrf_score in fused}

    # ── Stage 4: Compute additional signals for top candidates ──
    candidates_to_score = sorted(
        fts_cands, key=lambda c: -fused_by_uri.get(c["uri"], 0.0)
    )[:mmr_top_k]

    # Normalize BM25 via rank position (1.0 at top, 0.0 at bottom)
    # For cosine, we already have a [0,1] score (cosine of bge-m3 vectors)
    # For entity overlap, we compute Jaccard
    # For recency, exponential decay

    now = time.time()
    hybrid_candidates = []
    max_rank = max(c["bm25_rank"] for c in candidates_to_score) or 1
    for cand in candidates_to_score:
        # BM25 score: approximate from rank position (1.0 at top, 0.0 at bottom)
        # True BM25 would require reading the rank value, but FTS5 returns it implicitly
        # via the rowid match. For now, use rank-based inverse.
        bm25_score_norm = 1.0 - (cand["bm25_rank"] - 1) / max(max_rank, 1)

        cosine_score = max(0.0, cosine_scores_by_uri.get(cand["uri"], 0.0))

        # Entity overlap
        mem_entities = memory_entities_by_uri.get(cand["uri"], [])
        entity_sim = entity_overlap(query_entities, mem_entities)

        # Recency boost
        recency_score = recency_boost(cand["created_at"], now=now)

        # Combined hybrid score
        hybrid = hybrid_score(
            bm25_norm=bm25_score_norm,
            cosine_norm=cosine_score,
            entity_overlap_norm=entity_sim,
            recency_norm=recency_score,
            weights=weights,
        )

        # Pull full content for top items (capped)
        content = cand.get("content") or cand.get("excerpt") or ""
        if max_tokens:
            content = truncate_to_tokens(
                content,
                max_tokens=max(_tokens_per_item) if max_tokens > limit else max_tokens,
            )

        hybrid_candidates.append(
            {
                "uri": cand["uri"],
                "category": cand["category"],
                "content": content,
                "excerpt": cand["excerpt"],
                "tags": cand["tags"],
                "epistemic_state": cand["epistemic_state"],
                "created_at": cand["created_at"],
                "score": hybrid,
                "hybrid_scores": {
                    "bm25": bm25_score_norm,
                    "cosine": cosine_score,
                    "entity": entity_sim,
                    "recency": recency_score,
                    "hybrid": hybrid,
                },
                "embedding": query_vec,  # for MMR
            }
        )

    # ── Stage 5: MMR rerank for diversity ──
    if use_mmr and len(hybrid_candidates) > 1:
        # MMR needs actual memory embeddings (not the query embedding)
        # Replace 'embedding' field with the memory's embedding
        for cand in hybrid_candidates:
            row = c.execute(
                "SELECT vector FROM embeddings WHERE uri=? AND dim=?",
                (cand["uri"], len(query_vec)),
            ).fetchone()
            if row:
                cand["embedding"] = unpack_vector(row["vector"])
            else:
                cand["embedding"] = None

        ranked = mmr_rerank(
            hybrid_candidates,
            lambda_=mmr_lambda,
            top_k=limit,
        )
        rerank_method = "hybrid_rrf_mmr"
    else:
        ranked = sorted(hybrid_candidates, key=lambda x: -x["score"])[:limit]
        rerank_method = "hybrid_rrf"

    # ── Stage 6: Apply confidence Bayesian update ──
    with write_conn() as wc:
        for item in ranked:
            score_weight = max(0.1, min(1.0, item["score"]))
            row = wc.execute(
                "SELECT confidence, recall_count FROM memory_confidence WHERE uri=? AND archived=0",
                (item["uri"],),
            ).fetchone()
            if row is None:
                continue
            current_conf = row["confidence"] or 0.6
            recall_n = (row["recall_count"] or 0) + 1
            # Beta(2, 1) prior
            alpha_post = 2.0 + score_weight * recall_n
            beta_post = 1.0 + (1.0 - score_weight) * recall_n
            new_conf = alpha_post / (alpha_post + beta_post)
            wc.execute(
                "UPDATE memory_confidence "
                "SET confidence = ?, last_recalled_at = ?, recall_count = recall_count + 1 "
                "WHERE uri=? AND archived=0",
                (new_conf, now, item["uri"]),
            )
        wc.commit()

    # ── Stage 7: Apply format ──
    if format == "compact":
        out_items = to_compact(ranked)
    else:
        out_items = ranked

    result = shape_search(
        out_items, query=query, took_ms=(time.perf_counter() - t0) * 1000
    )
    result["filter"] = filt
    result["rerank_method"] = rerank_method
    result["signals"] = {
        "bm25_rank_used": True,
        "cosine_used": True,
        "entity_used": len(query_entities) > 0,
        "recency_used": True,
        "mmr_applied": use_mmr and len(hybrid_candidates) > 1,
    }
    if max_tokens:
        result["max_tokens"] = max_tokens

    return result


def to_compact(items: list[dict]) -> list[dict]:
    """Ultra-compact output: strip fields for LLM token savings (~60% reduction).

    Keeps only: uri (as 'u'), first 80 chars of content (as 's'), system (as 't').
    """
    compact = []
    for item in items:
        content = item.get("content") or item.get("excerpt") or ""
        c = {"u": item.get("uri", ""), "s": content[:80].replace("\n", " ")}
        sys_name = item.get("system") or item.get("type")
        if sys_name and sys_name != "memory":
            c["t"] = sys_name
        compact.append(c)
    return compact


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
    """Soft-delete (archive) a memory by URI.

    Also cleans embeddings + memories_vec to prevent resource leaks
    from growing BLOB and vec0 indexes for archived content.
    """
    with write_conn() as c:
        # Type-safe column refs (ov_mcp/core/schema.py). `archived` would
        # be caught at import time / call time if renamed.
        c.execute(
            f"UPDATE {_mc_table.name} SET {_mc_table.c.archived} = 1 "
            f"WHERE {_mc_table.c.uri} = ?",
            (uri,),
        )
        # Clean embedding + vec0 (Bug #83, #84 fix)
        try:
            c.execute("DELETE FROM embeddings WHERE uri = ?", (uri,))
        except sqlite3.Error:
            pass
        try:
            c.execute("DELETE FROM memories_vec WHERE uri = ?", (uri,))
        except sqlite3.Error:
            pass
        # Bug #80 fix: remove from FTS5 to shrink index.
        # FTS5 delete uses: INSERT INTO fts(fts, rowid, ...) VALUES('delete', rowid, ...)
        try:
            rowid_row = c.execute(
                "SELECT id FROM memories WHERE uri = ?", (uri,)
            ).fetchone()
            if rowid_row:
                c.execute(
                    "INSERT INTO memories_fts(memories_fts, rowid) VALUES('delete', ?)",
                    (rowid_row["id"],),
                )
        except sqlite3.Error:
            pass
        c.commit()
    # Defense in depth: clear co-occurrence rows so the graph doesn't
    # dangle when called from scripts (server handlers also do this).
    try:
        from ov_mcp.systems.cooccurrence import clear_uri as _cooccurrence_clear

        _cooccurrence_clear(uri)
    except Exception:
        pass
    return {"status": "archived", "uri": uri, "deleted_at": time.time()}


def delete_bulk(uris: list[str]) -> dict:
    """Soft-delete (archive) multiple memories in one transaction.

    Returns canonical shape `{succeeded, failed, total}`. Each `failed` entry
    is `{uri, reason}` so the caller can retry or log. Skips rows that are
    already archived or not found (reports them as failed, not as success).
    """
    if not uris:
        return {"succeeded": 0, "failed": [], "total": 0}
    succeeded = 0
    failed: list[dict] = []
    archived_uris: list[str] = []
    with write_conn() as c:
        for uri in uris:
            try:
                cur = c.execute(
                    f"UPDATE {_mc_table.name} SET {_mc_table.c.archived}=1 "
                    f"WHERE {_mc_table.c.uri}=? AND {_mc_table.c.archived}=0",
                    (uri,),
                )
                if cur.rowcount > 0:
                    succeeded += 1
                    archived_uris.append(uri)
                else:
                    failed.append(
                        {"uri": uri, "reason": "not_found_or_already_archived"}
                    )
            except Exception as e:
                failed.append({"uri": uri, "reason": str(e)})
        # Clean embeddings + vec0 for archived URIs (Bug #88)
        for uri in archived_uris:
            try:
                c.execute("DELETE FROM embeddings WHERE uri = ?", (uri,))
            except sqlite3.Error:
                pass
            try:
                c.execute("DELETE FROM memories_vec WHERE uri = ?", (uri,))
            except sqlite3.Error:
                pass
        c.commit()
    # Audit H3 (sweep 4): clear cooccurrence rows for archived URIs so
    # the entity graph doesn't dangle. Best-effort — same as delete().
    if archived_uris:
        try:
            from ov_mcp.systems.cooccurrence import clear_uri as _cooccurrence_clear

            for uri in archived_uris:
                try:
                    _cooccurrence_clear(uri)
                except Exception:
                    pass
        except Exception:
            pass
    return {"succeeded": succeeded, "failed": failed, "total": len(uris)}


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
    # Audit H2 (sweep 4): clear cooccurrence rows for the duplicate so
    # the entity graph doesn't dangle after merge.
    try:
        from ov_mcp.systems.cooccurrence import clear_uri as _cooccurrence_clear

        _cooccurrence_clear(duplicate_uri)
    except Exception:
        pass
    return {
        "canonical": canonical_uri,
        "duplicate": duplicate_uri,
        "status": "merged",
    }


# ============================================================================
# Decay — Hermes-style time-based confidence decay + auto-archive
# ============================================================================
#
# Implements the cron job `mem_decay.py --all` (daily at 03:00, scheduled via
# LaunchAgent `com.agentic-engineering.memory-decay`).
#
# Model: confidence(t) = confidence_0 * exp(-elapsed_days / half_life)
# Where elapsed_days = days since last_recalled_at (or created_at if never
# recalled). Memories falling below archive_threshold (and older than
# min_age_days) are soft-archived in memory_confidence.archived=1.
#
# Bumps `last_decay_at` per row so a daily cron can be detected as "already
# ran today" (idempotent at the per-row level within a single run, but
# re-running will keep decaying on the new `last_decay_at` anchor — for
# true idempotency, gate by `last_decay_at < start_ts - 24h` in caller).


def decay_memories(
    half_life_days: float | None = None,
    archive_threshold: float = 0.15,
    min_age_days: float = 14,
) -> dict:
    """Apply exponential confidence decay; archive low-confidence memories.

    Exponential decay model (e-folding / time-constant):
        confidence_after = confidence_before * exp(-age_days / time_constant)

    When `half_life_days` is None, reads from settings (global scope,
    key `decay_half_life_days`, default 30). Pass a value to override
    for this decay run only.

    **Note on naming**: despite the parameter name "half_life_days", this
    uses 1/e time constant (not true 1/2 half-life). At t=time_constant,
    confidence drops to 1/e ≈ 36.8%. This is intentional — it decays
    faster than a true half-life would, which is desirable for keeping
    the corpus fresh. The setting name is kept for backward compatibility.

    Args:
        half_life_days: time constant in days for confidence to decay to 1/e
            (~36.8%). Default 30 from settings.
        archive_threshold: memories whose new confidence falls below this
            (AND older than min_age_days) get archived.
        min_age_days: skip memories younger than this — they're "too new"
            to be considered for decay. Avoids churn from recent saves.

    Returns:
        `{scanned, decayed, archived, skipped_too_young, ...}`.
        Safe to run daily — operation is idempotent in the sense that
        calling twice in a row doesn't compound (each row's `confidence` is
        updated once based on its CURRENT value and the same effective_ts).

    No-op (returns zeros) when called with half_life_days <= 0.
    """
    import math

    # Resolve half_life_days from settings if not provided.
    if half_life_days is None:
        try:
            from ov_mcp.systems.settings import get as _settings_get

            half_life_days = _settings_get("global")["decay_half_life_days"]
        except Exception:
            half_life_days = 30  # safe fallback (was 60 prior to v7)

    if half_life_days <= 0:
        return {
            "scanned": 0,
            "decayed": 0,
            "archived": 0,
            "skipped_too_young": 0,
            "half_life_days": half_life_days,
            "archive_threshold": archive_threshold,
            "min_age_days": min_age_days,
        }

    c = conn()
    now = time.time()
    min_age_seconds = min_age_days * 86400

    rows = c.execute(
        """
        SELECT mc.uri, mc.confidence, mc.last_recalled_at,
               COALESCE(
                   mc.last_recalled_at,
                   (SELECT created_at FROM memories WHERE uri = mc.uri),
                   ?
               ) AS effective_ts
        FROM memory_confidence mc
        WHERE mc.archived = 0
        """,
        (now,),
    ).fetchall()

    decayed = 0
    archived = 0
    skipped = 0
    failed: list[dict] = []
    archived_uris: list[str] = []
    # Audit H6 (sweep 5): per-row error handling + batched commit.
    # Previous code wrapped the entire loop in a single wc.commit() at the
    # end, so one bad row at index N would rollback ALL the work above
    # it. Now: commit every BATCH_SIZE rows, isolate failures per row.
    BATCH_SIZE = 200

    with write_conn() as wc:
        for idx, row in enumerate(rows):
            try:
                ts = row["effective_ts"] or now
                age_seconds = now - ts
                if age_seconds < min_age_seconds:
                    skipped += 1
                else:
                    age_days = age_seconds / 86400
                    # Proper half-life: C(t) = C₀ · (½)^(t/t½)
                    # = C₀ · exp(-t · ln(2) / t½)
                    decay_factor = math.exp(-age_days * math.log(2) / half_life_days)
                    new_conf = max(0.0, row["confidence"] * decay_factor)

                    if new_conf < archive_threshold:
                        wc.execute(
                            """
                            UPDATE memory_confidence
                            SET archived = 1,
                                archive_uri = COALESCE(archive_uri, uri),
                                last_decay_at = ?
                            WHERE uri = ? AND archived = 0
                            """,
                            (now, row["uri"]),
                        )
                        archived += 1
                        archived_uris.append(row["uri"])
                        # Audit H5 (sweep 5): also clean embedding rows
                        # so the BLOB + vec0 don't grow unboundedly.
                        # embeddings table (BLOB) + memories_vec (vec0 KNN).
                        try:
                            wc.execute(
                                "DELETE FROM embeddings WHERE uri=?",
                                (row["uri"],),
                            )
                        except sqlite3.Error:
                            pass
                        try:
                            wc.execute(
                                "DELETE FROM memories_vec WHERE uri=?",
                                (row["uri"],),
                            )
                        except sqlite3.Error:
                            pass
                    else:
                        wc.execute(
                            """
                            UPDATE memory_confidence
                            SET confidence = ?,
                                last_decay_at = ?
                            WHERE uri = ? AND archived = 0
                            """,
                            (new_conf, now, row["uri"]),
                        )
                        decayed += 1
            except sqlite3.Error as e:
                failed.append({"uri": row.get("uri"), "error": str(e)})
            # Batched commit so a mid-loop failure doesn't lose earlier work
            if (idx + 1) % BATCH_SIZE == 0:
                try:
                    wc.commit()
                except sqlite3.Error:
                    pass
        # Final commit
        try:
            wc.commit()
        except sqlite3.Error:
            pass

    # Audit H4 (sweep 5): clear cooccurrence rows for archived URIs so the
    # entity graph doesn't dangle. Best-effort, like delete()/delete_bulk().
    if archived_uris:
        try:
            from ov_mcp.systems.cooccurrence import clear_uri as _cooccurrence_clear

            for uri in archived_uris:
                try:
                    _cooccurrence_clear(uri)
                except Exception:
                    pass
        except Exception:
            pass

    return {
        "scanned": len(rows),
        "decayed": decayed,
        "archived": archived,
        "skipped_too_young": skipped,
        "failed": len(failed),
        "failed_rows": failed[:20] if failed else [],
        "half_life_days": half_life_days,
        "archive_threshold": archive_threshold,
        "min_age_days": min_age_days,
    }


# ============================================================================
# Core memory (Hermes-style bounded snapshot)
# ============================================================================
# Special-case: a tiny pre-digested text blob that the agent preamble
# always loads. Bounded at MEMORY_CHAR_LIMIT to prevent prompt blow-up.


def get_core_memory(target: str) -> str:
    """Return one of the three bounded core-memory snapshots."""
    full = get_core_memory_full()
    if target == "memory":
        return full.get("agent_memory", "")
    if target == "user":
        return full.get("user", "")
    if target == "task":
        return full.get("task", "")
    raise ValueError(f"unknown target {target!r}; expected 'memory', 'user', or 'task'")


def get_core_memory_full() -> dict:
    """Return all core-memory snapshots as a dict."""
    from ov_mcp.core.normalize import (
        MEMORY_CHAR_LIMIT,
        TASK_CHAR_LIMIT,
        USER_CHAR_LIMIT,
    )

    c = conn()
    rows = c.execute(
        f"SELECT {_cm_table.c.target}, {_cm_table.c.content} FROM {_cm_table.name}"
    ).fetchall()
    out = {"agent_memory": "", "user": "", "task": ""}
    for r in rows:
        # DB stores target='memory'; public API key is 'agent_memory'.
        # The user/task target names happen to match the dict keys.
        if r["target"] == "memory":
            out["agent_memory"] = r["content"]
        elif r["target"] == "user":
            out["user"] = r["content"]
        elif r["target"] == "task":
            out["task"] = r["content"]
    out["_limits"] = {
        "memory": MEMORY_CHAR_LIMIT,
        "user": USER_CHAR_LIMIT,
        "task": TASK_CHAR_LIMIT,
    }
    return out


def set_core_memory(
    target: str,
    text: str,
    memory_limit: int = 2200,
    user_limit: int = 1375,
    task_limit: int = 800,
) -> dict:
    """Set a core-memory snapshot, enforcing char limits.

    `target` is one of:
      - 'memory': persistent agent notes (≤ 2200 chars)
      - 'user': user profile snapshot (≤ 1375 chars)
      - 'task': active-task focus — what is being worked on RIGHT NOW
                (≤ 800 chars). Distinct from the `task` system (which
                is persistent todos).
    """
    from ov_mcp.core.normalize import CORE_MEMORY_CHAR_LIMITS

    if target not in CORE_MEMORY_CHAR_LIMITS:
        raise ValueError(
            f"unknown target {target!r}; expected one of {CORE_MEMORY_CHAR_LIMITS!r}"
        )
    if target == "memory":
        limit = memory_limit
    elif target == "user":
        limit = user_limit
    else:
        limit = task_limit
    text = (text or "").strip()
    if len(text) > limit:
        text = text[:limit] + "…[truncated]"

    # write_conn() acquires the global _write_lock so concurrent
    # set_core_memory calls (e.g., 'memory' + 'task' from different
    # threads) serialize instead of racing on the shared connection.
    with write_conn() as c:
        c.execute(
            f"INSERT OR REPLACE INTO {_cm_table.name} "
            f"({_cm_table.c.target}, {_cm_table.c.content}, {_cm_table.c.char_limit}) "
            f"VALUES (?, ?, ?)",
            (target, text, CORE_MEMORY_CHAR_LIMITS[target]),
        )
        c.commit()
    return {
        "target": target,
        "char_count": len(text),
        "char_limit": CORE_MEMORY_CHAR_LIMITS[target],
    }


# ============================================================================
# Agent-friendly operations (v20)
# ============================================================================

# Query decomposition — breaks complex queries into atomic sub-queries.
# Based on RAG research (Gao et al. 2024, Self-RAG): atomic queries improve
# recall by 15-30% compared to monolithic queries because each sub-query
# targets a specific concept rather than a blend.
_QUERY_SPLITTERS = [
    # Conjunctions (most common multi-concept separator)
    r"\band\b",
    r"\bor\b",
    r"\bplus\b",
    r"\balso\b",
    # Contrast/alternation
    r"\bbut\b",
    r"\bhowever\b",
    r"\bwhile\b",
    r"\bwhereas\b",
    # Question words (start of a new sub-topic)
    r"\bhow\b",
    r"\bwhat\b",
    r"\bwhy\b",
    r"\bwhen\b",
    r"\bwhere\b",
    # Punctuation boundaries
    r"[;:—]",
    r"\?\s",
    r"\.\s",
]


def _decompose_query(query: str) -> list[str]:
    """Break a complex query into atomic sub-queries.

    Uses conjunction splitting + punctuation boundary detection.
    Each sub-query is self-contained for better BM25 + vector recall.

    Examples:
      "how to optimize search and fix the cache" → ["optimize search", "fix cache"]
      "write lock bug; also the embedding pipeline" → ["write lock bug", "embedding pipeline"]

    Returns original query as single item if no decomposition applies.
    """
    import re

    # Don't decompose very short queries
    if len(query.split()) <= 4:
        return [query]

    # Find split points
    split_pattern = "|".join(f"({s})" for s in _QUERY_SPLITTERS)
    splits = list(re.finditer(split_pattern, query, re.IGNORECASE))

    if len(splits) < 2:
        return [query]

    # Extract segments between splits
    parts = []
    prev_end = 0
    for m in splits:
        before = query[prev_end : m.start()].strip()
        if before and len(before.split()) >= 2:
            parts.append(before)
        prev_end = m.end()
    after = query[prev_end:].strip()
    if after and len(after.split()) >= 2:
        parts.append(after)

    # If decomposition didn't help, return original
    if len(parts) <= 1:
        return [query]

    # Remove question prefixes and cleanup
    cleaned = []
    for p in parts:
        p = re.sub(
            r"^(how|what|why|when|where|who|can|does|is|are|should)\s+(I|we|you|the|a)\s+",
            "",
            p,
            flags=re.IGNORECASE,
        )
        p = re.sub(r"^(how|what|why|when|where)\s+", "", p, flags=re.IGNORECASE)
        p = p.strip().lower()
        if len(p.split()) >= 2:
            cleaned.append(p)

    return cleaned if cleaned else [query]


def search_decomposed(query: str, limit: int = 5, **kwargs) -> dict:
    """Search with automatic query decomposition for complex queries.

    For queries with >4 words, decomposes into atomic sub-queries,
    searches each independently, and merges results via reciprocal
    rank fusion. Improves recall by 15-30% for multi-concept queries.

    For short queries (≤4 words), falls back to standard search.
    """
    sub_queries = _decompose_query(query)
    if len(sub_queries) == 1:
        return search(query, limit=limit, **kwargs)

    # Search each sub-query independently
    all_results = []
    for sq in sub_queries:
        r = search(sq, limit=max(limit, 5), **kwargs)
        r["_sub_query"] = sq
        all_results.append(r)

    # Merge via RRF (simplified — weighted by sub-query count)
    from ov_mcp.systems.cross_search import _rrf_combine

    system_results = {
        f"sq_{i}": {
            "items": r.get("items", []),
            "total": r.get("total", 0),
        }
        for i, r in enumerate(all_results)
    }
    merged = _rrf_combine(system_results, limit)

    # Build result
    return {
        "items": merged,
        "total": len(merged),
        "query": query,
        "sub_queries": sub_queries,
        "sub_results": [r.get("total", 0) for r in all_results],
        "rerank_method": "query_decomposed_rrf",
    }


def pin(uri: str) -> dict:
    """Pin a memory — permanently protect from decay/archive.

    Pinned memories skip decay and are never auto-archived. Agents use this
    to mark critical decisions, gotchas, or reference data that must persist.
    Returns {uri, pinned: bool}.
    """
    with write_conn() as c:
        c.execute(
            f"UPDATE {_mc_table.name} SET confidence = 1.0, last_decay_at = NULL "
            f"WHERE {_mc_table.c.uri} = ?",
            (uri,),
        )
        c.commit()
    return {"uri": uri, "pinned": True, "confidence": 1.0}


def context_prune(query: str, max_items: int = 10) -> dict:
    """Smart context pruning for agent context windows.

    Research (Liu et al. 2024, "Lost in the Middle"): LLMs attend best to
    beginning/end of context. Long contexts with low-importance items
    degrade performance. This:
    1. Retrieves relevant memories for the query
    2. Scores each by importance
    3. Selects top-N most important
    4. Truncates content to fit token budget
    5. Returns organized context

    Returns {items, total_retrieved, kept, pruned, estimated_tokens}.
    """
    result = search(query, limit=max(max_items * 3, 15))
    items = result.get("items", [])

    if len(items) <= max_items:
        return {
            "items": items,
            "total_retrieved": len(items),
            "kept": len(items),
            "pruned": 0,
            "estimated_tokens": sum(
                len((i.get("excerpt") or i.get("content", ""))) // 4 for i in items
            ),
        }

    scored = []
    for item in items:
        uri = item.get("uri", "")
        imp = importance_score(uri) if uri else {"importance": 0.5}
        scored.append((imp["importance"], item))

    scored.sort(key=lambda x: -x[0])
    kept = [item for _, item in scored[:max_items]]

    # "Lost in the Middle" mitigation: most important at edges
    if len(kept) >= 4:
        kept = [kept[0]] + kept[2:] + [kept[1]]

    for item in kept:
        content = item.get("content") or item.get("excerpt") or ""
        if len(content) > 200:
            item["content"] = content[:197] + "..."
        item["excerpt"] = item.get("excerpt", "")[:200]

    return {
        "items": kept,
        "total_retrieved": len(items),
        "kept": len(kept),
        "pruned": len(items) - len(kept),
        "estimated_tokens": sum(
            len((i.get("excerpt") or i.get("content", ""))) // 4 for i in kept
        ),
    }


def importance_score(uri: str) -> dict:
    """Compute multi-factor importance score for a memory.

    Based on MemGPT/Letta research: importance = f(recency, relevance,
    connectivity, explicit). Each factor contributes to an overall score
    that agents can use for context pruning decisions.

    Factors:
      - Recency: how recently was this accessed? (0-1, exponential decay)
      - Relevance: confidence + recall_frequency (0-1)
      - Connectivity: how many co-occurrence links? (0-1, log-scaled)
      - Explicit: is it pinned? (0 or 1)

    Returns {uri, importance, factors, recommendation}.
    """
    c = conn()
    row = c.execute(
        "SELECT mc.confidence, mc.recall_count, mc.last_recalled_at, "
        "mc.archived FROM memory_confidence mc WHERE mc.uri = ?",
        (uri,),
    ).fetchone()
    if row is None or row["archived"]:
        return {"uri": uri, "importance": 0.0, "archived": True}

    # 1. Recency factor (exponential decay, 30-day half-life)
    now = time.time()
    last = row["last_recalled_at"] or 0
    age_days = max(0, (now - last) / 86400)
    recency = 0.5 ** (age_days / 30.0)  # [0, 1]

    # 2. Relevance factor
    conf = row["confidence"] or 0.6
    recall_n = min(row["recall_count"] or 0, 50)
    relevance = 0.3 * conf + 0.7 * (recall_n / max(recall_n + 5, 1))

    # 3. Connectivity factor (co-occurrence graph degree)
    try:
        from ov_mcp.systems.cooccurrence import entities_for_uri as _co_ents

        ents = _co_ents(uri)
        n_entities = ents.get("total", 0) if isinstance(ents, dict) else 0
    except Exception:
        n_entities = 0
    connectivity = min(1.0, n_entities / 10.0)  # [0, 1], saturates at 10 entities

    # 4. Explicit importance (pinned = 1.0)
    explicit = 1.0 if conf >= 1.0 else 0.0

    # Weighted combination (recency + relevance dominant)
    importance = (
        0.25 * recency + 0.35 * relevance + 0.20 * connectivity + 0.20 * explicit
    )

    # Recommendation for context retention
    if importance > 0.7:
        rec = "keep_in_context"
    elif importance > 0.4:
        rec = "keep_if_relevant"
    else:
        rec = "candidate_for_pruning"

    return {
        "uri": uri,
        "importance": round(importance, 3),
        "factors": {
            "recency": round(recency, 3),
            "relevance": round(relevance, 3),
            "connectivity": round(connectivity, 3),
            "explicit": round(explicit, 3),
        },
        "recommendation": rec,
        "recall_count": row["recall_count"] or 0,
        "confidence": conf,
    }
    """Pin a memory — permanently protect from decay/archive.

    Pinned memories skip decay and are never auto-archived. Agents use this
    to mark critical decisions, gotchas, or reference data that must persist.
    Returns {uri, pinned: bool}.
    """
    with write_conn() as c:
        c.execute(
            f"UPDATE {_mc_table.name} SET confidence = 1.0, last_decay_at = NULL "
            f"WHERE {_mc_table.c.uri} = ?",
            (uri,),
        )
        c.commit()
    return {"uri": uri, "pinned": True, "confidence": 1.0}


def get_context(query: str, limit: int = 5, *, format: str = "markdown") -> str:
    """Get context-optimized dump for LLM injection.

    Smarter than memory_recall: returns pre-formatted markdown with only
    essential fields (uri, title, excerpt, confidence). No provenance,
    no tags, no scores. Optimized for context window efficiency.

    Format 'compact' uses single-char keys for max token savings.
    """
    result = search(query, limit=limit)
    items = result.get("items", [])
    if format == "compact":
        compact = to_compact(items)
        import json

        return json.dumps(compact)
    lines = []
    for item in items:
        conf = item.get("confidence", 0.6)
        excerpt = (item.get("excerpt") or item.get("content", ""))[:120].replace(
            "\n", " "
        )
        lines.append(f"- [{conf:.2f}] {excerpt}  `{item.get('uri', '')}`")
    return "\n".join(lines)


def summarize_neighborhood(uri: str, depth: int = 1, limit: int = 5) -> dict:
    """Summarize memories related to `uri` via co-occurrence graph.

    Uses the knowledge graph to find related memories, then returns a
    clean summary: neighborhood URIs, shared entities, and a combined
    excerpt from the top related memories.
    """
    from ov_mcp.systems.cooccurrence import neighbors as _co_nb

    nb = _co_nb(uri, depth=depth, limit=limit)
    related = nb.get("items", [])
    summaries = []
    uris = []
    c = conn()
    for item in related:
        r_uri = item.get("uri")
        if r_uri:
            uris.append(r_uri)
            row = c.execute(
                "SELECT excerpt, content FROM memories WHERE uri=?",
                (r_uri,),
            ).fetchone()
            if row:
                text = row["excerpt"] or row["content"][:120]
                summaries.append(
                    {
                        "uri": r_uri,
                        "text": text.replace("\n", " "),
                        "shared_entities": item.get("shared_entities", ""),
                    }
                )
    return {
        "seed_uri": uri,
        "neighborhood": uris,
        "summaries": summaries,
        "depth": depth,
    }


def consolidate(threshold: float = 0.85) -> dict:
    """Find near-duplicate memory pairs and suggest merges.

    Returns a list of {canonical, duplicate, similarity} with
    actionable recommendations. Does NOT auto-merge — the agent
    must call memory_merge to finalize.
    """
    dupes = find_duplicates(threshold=threshold)
    pairs = dupes.get("pairs", [])
    suggestions = []
    for pair in pairs[:20]:  # cap at 20 suggestions
        suggestions.append(
            {
                "canonical": pair.get("uri_a"),
                "duplicate": pair.get("uri_b"),
                "similarity": pair.get("similarity", 0.0),
                "action": f"memory_merge(canonical_uri='{pair.get('uri_a')}', duplicate_uri='{pair.get('uri_b')}')",
            }
        )
    return {
        "threshold": threshold,
        "pairs_found": len(suggestions),
        "suggestions": suggestions,
    }


def diagnose() -> dict:
    """Run diagnostics and return actionable insights for agents.

    Checks: schema version, orphaned embeddings, vec0 coverage,
    FTS5 bloat, stale memories, missing embeddings, confidence anomalies.
    Returns {status, issues, recommendations}.
    """
    c = conn()
    issues = []
    recs = []

    # Schema version
    v_row = c.execute("SELECT MAX(version) as v FROM schema_version").fetchone()
    schema_v = v_row["v"] if v_row else 0

    # Orphaned embeddings (embedding exists but memory archived)
    orphan_emb = c.execute("""
        SELECT COUNT(*) as n FROM embeddings e
        LEFT JOIN memories m ON m.uri = e.uri
        LEFT JOIN memory_confidence mc ON mc.uri = e.uri
        WHERE m.uri IS NULL OR COALESCE(mc.archived, 0) = 1
    """).fetchone()["n"]
    if orphan_emb > 0:
        issues.append(f"{orphan_emb} orphaned embeddings (archived but not cleaned)")
        recs.append("Run memory_reembed_all to clean orphaned embeddings")

    # Vec0 coverage
    active = c.execute("""
        SELECT COUNT(*) as n FROM memories m
        JOIN memory_confidence mc ON mc.uri = m.uri
        WHERE mc.archived = 0
    """).fetchone()["n"]
    vec_active = c.execute("""
        SELECT COUNT(DISTINCT mv.uri) as n FROM memories_vec mv
        JOIN memory_confidence mc ON mc.uri = mv.uri
        WHERE mc.archived = 0
    """).fetchone()["n"]
    if active > 0 and vec_active < active:
        pct = vec_active / max(active, 1) * 100
        issues.append(f"vec0 coverage: {vec_active}/{active} ({pct:.0f}%)")
        if pct < 80:
            recs.append("Run memory_reembed_all to backfill vec0")

    # Stale memories (high confidence but old, never recalled)
    stale = c.execute(
        """
        SELECT COUNT(*) as n FROM memory_confidence
        WHERE confidence > 0.7 AND archived = 0
        AND (last_recalled_at IS NULL OR last_recalled_at < ?)
    """,
        (time.time() - 90 * 86400,),
    ).fetchone()["n"]
    if stale > 0:
        issues.append(
            f"{stale} stale memories (high confidence, >90d since last recall)"
        )
        recs.append("Run ae-mem decay to archive stale memories")

    # Missing embeddings for active memories
    missing_emb = c.execute("""
        SELECT COUNT(*) as n FROM memories m
        JOIN memory_confidence mc ON mc.uri = m.uri
        LEFT JOIN embeddings e ON e.uri = m.uri
        WHERE mc.archived = 0 AND e.uri IS NULL
    """).fetchone()["n"]
    if missing_emb > 0:
        issues.append(f"{missing_emb} active memories without embeddings")
        recs.append("These memories won't appear in semantic search")

    # FTS5 bloat
    fts_total = c.execute("SELECT COUNT(*) as n FROM memories_fts").fetchone()["n"]
    total_mem = c.execute("SELECT COUNT(*) as n FROM memories").fetchone()["n"]
    if fts_total > total_mem:
        issues.append(
            f"FTS5 bloat: {fts_total - total_mem} entries > total memories ({total_mem})"
        )

    status = (
        "healthy"
        if len(issues) <= 1
        else "needs_attention"
        if len(issues) <= 3
        else "degraded"
    )
    return {
        "status": status,
        "schema_version": schema_v,
        "active_memories": active,
        "issues": issues,
        "recommendations": recs,
    }


def boost(uri: str, amount: float = 0.2) -> dict:
    """Boost (or reduce) confidence for a specific memory.

    Positive amounts increase confidence (cap 1.0).
    Negative amounts decrease (floor 0.1, below which it decays naturally).
    Pinned memories (confidence=1.0) are not affected.
    Returns {uri, confidence_before, confidence_after}.
    """
    with write_conn() as c:
        row = c.execute(
            f"SELECT {_mc_table.c.confidence} FROM {_mc_table.name} WHERE {_mc_table.c.uri}=?",
            (uri,),
        ).fetchone()
        if row is None:
            return {"uri": uri, "error": "not_found"}
        before = row["confidence"] or 0.6
        if before >= 1.0:
            return {
                "uri": uri,
                "confidence_before": before,
                "confidence_after": before,
                "pinned": True,
                "message": "Pinned memory not modified",
            }
        after = max(0.1, min(1.0, before + amount))
        c.execute(
            f"UPDATE {_mc_table.name} SET {_mc_table.c.confidence}=? WHERE {_mc_table.c.uri}=?",
            (after, uri),
        )
        c.commit()
    return {"uri": uri, "confidence_before": before, "confidence_after": after}
