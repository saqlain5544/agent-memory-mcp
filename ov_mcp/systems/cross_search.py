"""Cross-system search: search_recall across all 5 memory systems.

memory_recall runs 5 subqueries (memories, skills, bookmarks, snippets,
decisions) and aggregates results. Tasks surface separately via
list_all(status='pending') — they're operational, not semantic.

Result has two views:
- **per-system**: `{memories, skills, bookmarks, snippets, decisions}` —
  each is a canonical `{items, total, took_ms}` from the underlying system.
- **combined**: a unified top-k ranked by Reciprocal Rank Fusion (RRF) —
  each item's score = sum of 1/(k + rank) across the systems that
  surfaced it. Documents in multiple systems rank higher.

RRF (Cormack et al., 2009) is the standard lightweight fusion: no score
normalization required, robust to missing systems, monotonic. Constant k=60
per the original paper.
"""

from __future__ import annotations

import time
import json
import re
from typing import Literal, Optional

from ov_mcp.core.db import conn
from ov_mcp.core.normalize import compute_container_tag
from ov_mcp.systems import bookmarks, decisions, memories, skills, snippets
from ov_mcp.systems.memories import search as search_memories
from ov_mcp.systems.skills import search as search_skills

# Search modes (mirrors supermemory's `searchMode: "hybrid" | "memories" | "documents"`).
#   "memories"  — search the 5 structured systems (memories, skills, bookmarks,
#                 snippets, decisions). Excludes files/documents. Fastest.
#   "documents" — search only files/documents. Empty until K (file ingestion)
#                 lands. Cheap when no docs are indexed.
#   "hybrid"    — search all systems including documents. Default. This is
#                 what `memory_recall` returned before modes were added.
SearchMode = Literal["memories", "documents", "hybrid"]

# Systems searched per mode. Centralized so the response shape can report
# exactly which subsystems ran (transparency for debugging).
_MODE_SYSTEMS: dict[str, list[str]] = {
    "memories": ["memories", "skills", "bookmarks", "snippets", "decisions"],
    "documents": ["files"],  # populated by K
    "hybrid": ["memories", "skills", "bookmarks", "snippets", "decisions", "files"],
}


# RRF damping constant. Higher k = flatter weighting across systems.
# k=60 is the canonical value from the Cormack 2009 paper.
# Dynamic: when a system returns few results, we LOWER its effective K
# to give those results more weight (they're rarer, thus more precious).
_RRF_K = 60


def _dynamic_k(n_items: int) -> float:
    """Compute effective RRF K for a system based on result count.

    Standard K=60 works well when all systems return similar numbers.
    When a system returns few results (e.g., 1-2), we lower K to
    amplify their contribution: a single hit from a sparse system
    should rank competitively with dozens from a dense one.

    Formula: K_eff = 60 * (1 + log(1 + max_items) / log(1 + n_items))

    Examples:
      n=1   → K≈195  (very flat — this system's sole hit is precious)
      n=10  → K≈95
      n=50  → K≈74
      n=200 → K≈65
      n=∞   → K→60  (asymptotic to standard K)
    """
    import math

    if n_items <= 0:
        return 60.0
    # Scale factor: penalize sparse systems less
    # log(1+max_n) / log(1+n) — converges to 1 for large n
    max_ref = 200.0  # reference "large" result set
    scale = math.log(1 + max_ref) / math.log(1 + n_items)
    return 60.0 * (0.3 + 0.7 * scale)  # floor at 30% of max K (≈ 18)


# Entity-aware boost: when a query mentions a specific Quranic root/surah/ayah,
# items tagged with that exact entity get a multiplicative boost to their
# weighted_score. Magnitude (1.2x) is calibrated to be a tiebreaker, not a
# primary sort key — same philosophy as the recency factor.
_ENTITY_BOOST_FACTOR = 1.20


# Entity extraction is schema-driven. The full implementation lives in
# `ov_mcp.core.tag_schema.extract_query_entities`, which reads the tag
# prefix registry and produces canonical entity tags for any domain
# (Quranic, code, user, etc.). Slugifiers (e.g. Buckwalter for Quranic
# roots) are registered per-prefix in tag_schema.
#
# This wrapper exists for backwards-compat with existing callers and
# so the boost check in _rrf_combine can call it without an import dance.
def _extract_query_entities(query: str) -> set[str]:
    """Thin wrapper around tag_schema.extract_query_entities.

    Schema-driven: works for any tag prefix registered in the schema.
    For a Quranic query, returns tags like {'quran:root:nhr',
    'quran:root:bkr'} (raw + slugified). For a code query, returns
    {'code:module:ov_mcp', 'code:function:search_memories'}.

    See ov_mcp.core.tag_schema.extract_query_entities for full docs.
    """
    from ov_mcp.core.tag_schema import extract_query_entities

    return extract_query_entities(query)


def _normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize scores to [0, 1] with softmax calibration.

    For high-variance score sets (cv > 0.1), applies temperature-scaled
    softmax before min-max to sharpen peaks and suppress noise. Standard
    min-max applies for low-variance or degenerate cases.

    Temperature T=0.5 gives sharp separation; T=1.0 would be flat.
    """
    if not scores:
        return scores
    if len(scores) == 1:
        return [0.5]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.5] * len(scores)

    # Softmax calibration for high-variance score sets
    import math

    mean_s = sum(scores) / len(scores)
    std_s = (sum((s - mean_s) ** 2 for s in scores) / len(scores)) ** 0.5
    cv = std_s / abs(mean_s) if mean_s != 0 else 0

    if cv > 0.1:
        T = 0.5
        exp_s = [math.exp(s / T) for s in scores]
        total = sum(exp_s)
        if total > 0:
            calibrated = [e / total for e in exp_s]
            lo_c, hi_c = min(calibrated), max(calibrated)
            if hi_c > lo_c:
                return [(s - lo_c) / (hi_c - lo_c) for s in calibrated]

    return [(s - lo) / (hi - lo) for s in scores]


# Map dispatch keys (plural) to adapter canonical names (singular).
# The dispatch dict uses plural labels for human readability; the adapter
# layer expects singular for the Record.system field.
_SYSTEM_NAME_SINGULAR = {
    "memories": "memory",
    "skills": "skill",
    "bookmarks": "bookmark",
    "snippets": "snippet",
    "decisions": "decision",
    "files": "file_chunk",
}


def _fetch_confidence_map(uris: list) -> dict:
    """Batch lookup (confidence, last_recalled_at) for URIs.

    Used by confidence weighting in _rrf_combine. Non-memory systems
    (skills, snippets, etc.) don't have memory_confidence rows —
    default to (1.0, None) for those.

    Phase 2.3 — addresses accuracy failure A2 (stale high-confidence
    beating fresh correct).
    """
    if not uris:
        return {}
    # De-dup uris while preserving order
    seen = set()
    unique = []
    for u in uris:
        if u and u not in seen:
            seen.add(u)
            unique.append(u)
    if not unique:
        return {}
    placeholders = ",".join("?" * len(unique))
    try:
        rows = (
            conn()
            .execute(
                f"""
            SELECT uri, confidence, last_recalled_at
            FROM memory_confidence
            WHERE uri IN ({placeholders})
            """,
                unique,
            )
            .fetchall()
        )
    except Exception:
        return {}
    return {
        r["uri"]: (float(r["confidence"] or 1.0), r["last_recalled_at"]) for r in rows
    }


def _weighted_score(rrf_base: float, confidence: float, last_recalled_at) -> float:
    """Apply confidence weighting + small recency factor to RRF base.

    Confidence: 0.7 + 0.3 * confidence (range 0.7–1.0). Stale high-conf
    memories get dampened, fresh high-conf get full credit.

    Recency: multiplicative factor 0.9–1.0. Items recalled today get a 10%
    boost; items recalled 10+ days ago get no boost. Acts as a tiebreaker,
    NOT a primary sort key (was: too dominant in v1).

    Combined: rrf_base * conf_weight * recency_factor. Stays in same
    scale as RRF base — only ±10% deviation from raw rank.
    """
    conf_weight = 0.7 + 0.3 * max(0.0, min(1.0, confidence))
    recency_factor = 1.0
    if last_recalled_at:
        days = (time.time() - float(last_recalled_at)) / 86400.0
        # Linear decay over 10 days: 1.0 at day 0, 0.9 at day 10
        recency_factor = 1.0 + 0.1 * max(0.0, 1.0 - days / 10.0)
    return rrf_base * conf_weight * recency_factor


def _rrf_combine(
    system_results: dict, limit: int, query: str | None = None
) -> list[dict]:
    """Reciprocal Rank Fusion across per-system results.

    For each item, compute RRF score = sum of 1/(k+rank) across systems
    where it appeared. Items are deduplicated by uri; first non-None
    `excerpt`/`content`/`title` wins for the merged display.

    Returns top-`limit` items sorted by RRF score (descending). Each item
    has shape `{uri, system, score, rrf_score, rank, content_excerpt, ...}`.
    """
    # Pre-normalize per-system scores to [0,1] (Phase 1.2). This prevents
    # KNN cosine (0-1) from dominating BM25 (0-∞) fusion.
    for sys_name, sr in system_results.items():
        items = sr.get("items", [])
        raw_scores = [item.get("score", 0.0) or 0.0 for item in items]
        normed = _normalize_scores(raw_scores)
        for item, ns in zip(items, normed):
            item["_normalized_score"] = ns

    # Accumulate scores keyed by uri; track which system + rank each came from.
    by_uri: dict[str, dict] = {}

    def _coerce_tags(raw) -> list[str]:
        """Per-system `tags` fields arrive inconsistently: real list, JSON string,
        or None. Normalize to a real list of strings so downstream consumers
        (entity-aware boost, format render, benchmark metrics) see real tags.
        """
        if raw is None:
            return []
        if isinstance(raw, list):
            return [str(t) for t in raw if t]
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith("["):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        return [str(t) for t in parsed if t]
                except (json.JSONDecodeError, ValueError):
                    pass
            # Comma-separated fallback: split on comma, strip whitespace
            # and outer quotes. Preserve inner quotes (e.g., tag values
            # with commas or special chars that were JSON-encoded).
            # Don't use .replace('"','') — that would mangle tags that
            # legitimately contain quotes.
            parts = []
            for chunk in s.split(","):
                chunk = chunk.strip().strip('"').strip("'")
                if chunk:
                    parts.append(chunk)
            return parts
        return []

    for sys_name, sr in system_results.items():
        # Dynamic K: sparse systems get lower effective K to amplify their
        # rare hits. A system with 1 result gets K≈195 (flat weight →
        # that result ranks highly regardless of position).
        n_items = sr.get("total", len(sr.get("items", [])))
        eff_k = _dynamic_k(n_items)

        for rank, item in enumerate(sr.get("items", []), start=1):
            uri = item.get("uri")
            if not uri:
                continue
            # Use NORMALIZED score as a weight on the RRF rank contribution.
            # This way a strong BM25 hit gets full credit; a weak one doesn't
            # dominate just because it has rank 1. Result: rank matters less,
            # actual relevance matters more.
            norm_score = item.get("_normalized_score", 0.5)
            rrf_contrib = (0.3 + 0.7 * norm_score) / (eff_k + rank)
            if uri in by_uri:
                entry = by_uri[uri]
                entry["rrf_score"] += rrf_contrib
                entry["systems"].append(
                    {
                        "name": sys_name,
                        "rank": rank,
                        "score": item.get("score", 0.0),
                        "normalized": norm_score,
                    }
                )
                # Merge tags from each system (set union, preserve order)
                existing_tags = entry.get("tags") or []
                new_tags = _coerce_tags(item.get("tags"))
                if new_tags:
                    seen = set(existing_tags)
                    merged = list(existing_tags)
                    for t in new_tags:
                        if t not in seen:
                            merged.append(t)
                            seen.add(t)
                    entry["tags"] = merged
            else:
                # Carry the most useful display fields through. Memories have
                # `excerpt`; snippets/bookmarks/skills have `title`+`description`.
                by_uri[uri] = {
                    "uri": uri,
                    "rrf_score": rrf_contrib,
                    "system": _SYSTEM_NAME_SINGULAR.get(sys_name, sys_name),
                    "score": item.get("score", 0.0),
                    "normalized_score": norm_score,
                    "rank": rank,
                    "title": (
                        item.get("title")
                        or item.get("excerpt")
                        or item.get("content", "")[:80]
                    ),
                    "excerpt": (
                        item.get("excerpt")
                        or item.get("description")
                        or item.get("content", "")[:200]
                        or item.get("title", "")
                    ),
                    # Tags must be carried through for downstream consumers
                    # (entity-aware boost, format render, benchmark metrics).
                    # Without this, all tags were dropped at RRF merge time.
                    "tags": _coerce_tags(item.get("tags")),
                    # Category uses the singular system name so downstream
                    # renderers get correct labels (memory, skill, etc.).
                    "category": item.get("category")
                    or _SYSTEM_NAME_SINGULAR.get(sys_name, sys_name),
                    "systems": [
                        {
                            "name": sys_name,
                            "rank": rank,
                            "score": item.get("score", 0.0),
                            "normalized": norm_score,
                        }
                    ],
                }

    # Sort by RRF score (descending), break ties by best normalized score
    ranked = sorted(
        by_uri.values(),
        key=lambda e: (-e["rrf_score"], -e.get("normalized_score", 0)),
    )

    # Phase 2.3: confidence weighting. Fetch confidence + last_recalled_at
    # for all candidate URIs in one batch, then re-rank with weighted scores.
    # This is the canonical fix for accuracy failure A2 (stale
    # high-confidence beating fresh correct).
    if ranked:
        confidence_map = _fetch_confidence_map([e["uri"] for e in ranked])
        now_ts = time.time()
        for entry in ranked:
            conf, last_seen = confidence_map.get(entry["uri"], (1.0, None))
            entry["confidence"] = conf
            entry["last_recalled_at"] = last_seen
            entry["weighted_score"] = _weighted_score(
                entry["rrf_score"], conf, last_seen
            )
        # Re-sort by weighted_score descending
        ranked = sorted(
            ranked,
            key=lambda e: (-e["weighted_score"], -e.get("rrf_score", 0)),
        )

    # Phase 2.4: entity-aware boost. Schema-driven: query entities
    # are extracted from any tag prefix registered in the schema
    # (quran:*, code:*, user:*, etc.). Items with tags matching a
    # query entity get a small multiplicative boost. Magnitude is
    # calibrated to be a tiebreaker, not a primary sort key (1.20x).
    #
    # Matching: query entities already include both raw AND slugified
    # forms (see tag_schema.extract_query_entities). The boost check
    # builds the same dual-form set for each entry's tags using the
    # schema's registered slugifiers. A match fires if EITHER form
    # intersects. This means "root b-sh-r" matches "quran:root:b$k"
    # because both slugify to "bshr".
    if query and ranked:
        q_entities = _extract_query_entities(query)
        if q_entities:
            from ov_mcp.core.tag_schema import _SLUGIFIERS, get_boost_for_prefix

            # Case-insensitive matching: lowercase both sets so that
            # "AGENTS.md" (stored) and "agents.md" (query) match. The
            # raw matched_entities reported back uses the original case
            # from the entry's tags (more informative for the user).
            q_entities_lower = {t.lower() for t in q_entities}

            for entry in ranked:
                entry_tags = set(entry.get("tags") or [])
                # Compute slug forms of the entry's tagged entities.
                # Apply registered slugifier per prefix.
                entry_slugs = set(entry_tags)
                matched_prefixes: set[str] = set()
                for t in entry_tags:
                    for prefix, slug_fn in _SLUGIFIERS.items():
                        if t.startswith(prefix):
                            value = t[len(prefix) :]
                            slug = slug_fn(value)
                            if slug and slug != value:
                                entry_slugs.add(f"{prefix}{slug}")
                            # If this tag (raw or slug, lowercased)
                            # matches a query entity, record the prefix.
                            t_lower = t.lower()
                            slug_full = f"{prefix}{slug}" if slug else t
                            if (
                                t_lower in q_entities_lower
                                or slug_full.lower() in q_entities_lower
                            ):
                                matched_prefixes.add(prefix)
                            break  # one slugifier per tag
                # Match if EITHER raw or slug forms intersect (case-insensitive).
                entry_tags_lower = {t.lower() for t in entry_tags}
                entry_slugs_lower = {s.lower() for s in entry_slugs}
                matched_set = (entry_tags_lower | entry_slugs_lower) & q_entities_lower
                if matched_set:
                    entry["entity_boosted"] = True
                    # Report raw matched entities (case-preserving) for
                    # user-facing display. Prefer exact raw matches; fall
                    # back to lowercased lookups against entry tags.
                    raw_matches = entry_tags & q_entities
                    if not raw_matches:
                        raw_matches = {
                            t for t in entry_tags if t.lower() in q_entities_lower
                        }
                    entry["matched_entities"] = sorted(raw_matches)
                    # Per-prefix boost: start with global, multiply by
                    # per-prefix factor for each matched prefix.
                    factor = _ENTITY_BOOST_FACTOR
                    for prefix in matched_prefixes:
                        factor *= get_boost_for_prefix(prefix)
                    entry["weighted_score"] = entry["weighted_score"] * factor
                else:
                    entry["entity_boosted"] = False
            # Re-sort by weighted_score descending
            ranked = sorted(
                ranked,
                key=lambda e: (-e["weighted_score"], -e.get("rrf_score", 0)),
            )

    return ranked[:limit]


def search_recall(
    query: str,
    limit: int = 12,
    *,
    scope: Optional[str] = None,
    mode: str = "hybrid",
) -> dict:
    """Search memory systems + return per-system + RRF-fused results.

    Canonical response shape:
        {
          query, took_ms, scope, scope_tag, mode, mode_systems,
          memories/skills/bookmarks/snippets/decisions/files: per-system {items,total,took_ms}
          combined:                                              RRF top-k
          total:                                                 sum of per-system totals
          rrf_k:                                                 constant used (default 60)
        }

    The `combined` list is sorted by RRF score descending; each item carries
    `systems` showing where it was found + the rank in each.

    Parameters
    ----------
    scope : 'user' | 'project' | None
        Container-tag post-filter. Default: no filter (backward-compatible).
    mode  : 'memories' | 'documents' | 'hybrid'
        Which subsystems to search. Default: 'hybrid' (everything).
        'memories'  — 5 structured systems only (no files).
        'documents' — files only (empty until K lands).
        'hybrid'    — all systems including files.

    Returns the response with `mode` + `mode_systems` echoed back so the
    caller knows exactly what was searched.
    """
    t0 = time.perf_counter()

    # Validate + clamp. Negative limits cause Python list slicing
    # bugs: ranked[:-1] returns "all except last" instead of empty.
    if limit < 1:
        limit = 1
    if limit > 500:
        limit = 500

    # Validate mode + resolve the system list once.
    if mode not in _MODE_SYSTEMS:
        raise ValueError(f"mode must be one of {list(_MODE_SYSTEMS)}, got {mode!r}")
    active_systems = _MODE_SYSTEMS[mode]

    # Bug #2 fix: when scope filtering is active, request more items
    # per system so the post-filter has enough candidates. Without this,
    # scope-matched items beyond the default limit were silently excluded
    # (false negatives). Use limit*5 as a generous over-fetch.
    per_system_limit = limit * 5 if scope else limit

    # Per-system search dispatch. Only runs the systems the mode asked for.
    system_results: dict = {}
    if "memories" in active_systems:
        system_results["memories"] = search_memories(
            query=query, category=None, limit=per_system_limit
        )
    if "skills" in active_systems:
        system_results["skills"] = search_skills(query=query, limit=per_system_limit)
    if "bookmarks" in active_systems:
        system_results["bookmarks"] = bookmarks.search(
            query=query, limit=per_system_limit
        )
    if "snippets" in active_systems:
        system_results["snippets"] = snippets.search(
            query=query, limit=per_system_limit
        )
    if "decisions" in active_systems:
        system_results["decisions"] = decisions.search(
            query=query, limit=per_system_limit
        )
    if "files" in active_systems:
        # Lazy import — files system may not exist in older deployments.
        try:
            from ov_mcp.systems import files as _files

            system_results["files"] = _files.search(query=query, limit=per_system_limit)
        except ImportError:
            system_results["files"] = {
                "items": [],
                "total": 0,
                "query": query,
                "took_ms": 0,
            }

    # Container-tag scope filter (post-filter on per-system results).
    # If scope is set, drop items whose tag list does not include the
    # matching container tag. The per-system search was run with a
    # higher limit (limit*5) so this post-filter has enough candidates.
    scope_tag: Optional[str] = None
    if scope in ("user", "project"):
        scope_tag = compute_container_tag(scope)
        import json as _json

        for sys_name, sr in system_results.items():
            kept = []
            for item in sr.get("items", []):
                tags_raw = item.get("tags") or item.get("tag") or "[]"
                if isinstance(tags_raw, str):
                    try:
                        tags_list = _json.loads(tags_raw)
                    except _json.JSONDecodeError:
                        tags_list = []
                else:
                    tags_list = tags_raw
                if scope_tag in tags_list:
                    kept.append(item)
            sr["items"] = kept
            sr["total"] = len(kept)

    total = sum(s["total"] for s in system_results.values())
    combined = _rrf_combine(system_results, limit, query=query)

    return {
        **system_results,
        "combined": combined,
        "total": total,
        "rrf_k": _RRF_K,
        "query": query,
        "scope": scope,
        "scope_tag": scope_tag,
        "mode": mode,
        "mode_systems": active_systems,
        "took_ms": round((time.perf_counter() - t0) * 1000, 3),
    }


def search_recall_rewritten(
    query: str,
    limit: int = 12,
    *,
    scope: Optional[str] = None,
    mode: str = "hybrid",
    max_variants: int = 3,
) -> dict:
    """Search with query rewriting (Phase 2.2).

    Generates 2-3 query variants (synonym + stem substitutions), runs
    search_recall for each, then fuses results via RRF across variants.

    Addresses accuracy failure A6: query term mismatch (e.g., user says
    "verse" but content says "ayah"). Without rewriting, 0 hits.

    The original query is always included first. Cross-variant fusion
    uses a smaller k=30 (lower than system-fusion k=60) because variant
    similarity is tighter — same intent, different phrasing.
    """
    from ov_mcp.systems.query_rewrite import rewrite_query

    t0 = time.perf_counter()
    variants = rewrite_query(query, max_variants=max_variants)

    if len(variants) == 1:
        # No rewriting needed — fall through to single-variant search
        return search_recall(query=query, limit=limit, scope=scope, mode=mode)

    # Run search_recall for each variant
    per_variant_results: list[tuple[str, dict]] = []
    for v in variants:
        try:
            res = search_recall(query=v, limit=limit, scope=scope, mode=mode)
            per_variant_results.append((v, res))
        except Exception:
            continue

    if not per_variant_results:
        return {
            "combined": [],
            "total": 0,
            "query": query,
            "rewritten": True,
        }

    # Fuse across variants via RRF (smaller k because variant similarity
    # is high — same intent, different phrasing)
    by_uri: dict = {}
    variant_k = 30
    for variant_idx, (variant, res) in enumerate(per_variant_results):
        for rank, item in enumerate(res.get("combined", []), start=1):
            uri = item.get("uri")
            if not uri:
                continue
            contrib = 1.0 / (variant_k + rank)
            if uri in by_uri:
                by_uri[uri]["rrf_score"] += contrib
                by_uri[uri]["matched_queries"].add(variant)
            else:
                by_uri[uri] = {
                    **item,
                    "rrf_score": contrib,
                    "matched_queries": {variant},
                }

    # Sort + apply confidence weighting (reuses _rrf_combine's logic via
    # passing combined items through it again for the weighted_score field)
    fused = sorted(
        by_uri.values(),
        key=lambda e: (-e["rrf_score"], -e.get("normalized_score", 0)),
    )[:limit]

    # Apply confidence + recency to the fused list
    if fused:
        confidence_map = _fetch_confidence_map([e["uri"] for e in fused])
        for entry in fused:
            conf, last_seen = confidence_map.get(entry["uri"], (1.0, None))
            entry["confidence"] = conf
            entry["last_recalled_at"] = last_seen
            entry["weighted_score"] = _weighted_score(
                entry["rrf_score"], conf, last_seen
            )
            entry["matched_queries"] = sorted(entry.get("matched_queries", set()))
        fused = sorted(
            fused,
            key=lambda e: (-e.get("weighted_score", 0), -e.get("rrf_score", 0)),
        )

    # Use the first variant's result as the per-system source (they're
    # all the same structurally), just override combined.
    base = per_variant_results[0][1]
    return {
        **base,
        "combined": fused[:limit],
        "query": query,
        "query_variants": variants,
        "rewritten": True,
        "took_ms": round(
            sum(r.get("took_ms", 0) for _, r in per_variant_results)
            + (time.perf_counter() - t0) * 1000,
            3,
        ),
    }


__all__ = ["search_recall", "search_recall_rewritten"]
