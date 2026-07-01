"""Entity extraction for v3.1.

When a memory is saved, we use the local LFM2.5 model to extract
named entities (people, orgs, concepts, tools, files) from the content.
Each entity becomes a row in `entities`; each memory↔entity link becomes
a row in `memory_entities`.

Design decisions:
  - Use the local LFM2.5 model — free, fast, deterministic
  - Prompt asks for JSON array of {name, type, weight}
  - Best-effort: if extraction fails, memory_save still succeeds
  - Entity types: person | org | concept | tool | file | other
  - Weight = 0..1, defaults to 1.0
  - Dedup by (name, type) — same entity referenced from multiple
    memories shares one entity row
"""

from __future__ import annotations

import json
import re
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.normalize import make_uri

# Entity types we extract. If a type isn't in this list, we normalize to "other".
ALLOWED_ENTITY_TYPES = {"person", "org", "concept", "tool", "file", "other"}
DEFAULT_ENTITY_TYPE = "concept"


def _slugify_name(name: str) -> str:
    """Convert entity name to a stable URI-safe slug.

    Examples:
      "MLX embeddings" -> "mlx-embeddings"
      "PostgreSQL 14" -> "postgresql-14"
    """
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = s.strip("-")
    return s[:48] or "entity"


def _normalize_type(t: str) -> str:
    """Normalize an entity type string to one of the allowed values."""
    t = (t or "").strip().lower()
    if t in ALLOWED_ENTITY_TYPES:
        return t
    # Map common aliases
    aliases = {
        "organization": "org",
        "company": "org",
        "group": "org",
        "person": "person",
        "people": "person",
        "tool": "tool",
        "library": "tool",
        "framework": "tool",
        "language": "tool",
        "api": "tool",
        "concept": "concept",
        "idea": "concept",
        "topic": "concept",
        "file": "file",
        "document": "file",
    }
    return aliases.get(t, DEFAULT_ENTITY_TYPE)


def extract_entities(content: str) -> list[dict]:
    """Extract entities from memory content using LFM2.5.

    v4.0: caches LLM output by content_hash + prompt_version + model_id so
    repeated saves of the same content skip the ~600ms LLM call.

    Returns list of {name, type, weight} dicts. Falls back to a heuristic
    regex extraction if the LLM call fails or isn't available.
    """
    if not content or not content.strip():
        return []

    # Try the LLM-based extraction first
    try:
        from ov_mcp.core.llm import chat, is_available, model_id

        if is_available():
            prompt = (
                "Extract named entities (people, organizations, concepts, tools, "
                "files) from this text. Return ONLY a JSON array of objects "
                'with format: [{"name": "Entity Name", "type": "concept|person|org|tool|file|other", '
                '"weight": 0..1}]. weight is how central this entity is '
                "to the text (1.0 = primary subject, 0.3 = mentioned in passing). "
                "Limit to 5-8 entities. If no entities, return [].\n\n"
                f"TEXT: {content[:1000]}"
            )

            # v4.0: cache-aside wrapper. Same content + same model +
            # same prompt version → same output. Skips ~600ms LLM call.
            from ov_mcp.core import llm_cache

            def _call_llm():
                result = chat(
                    prompt=prompt,
                    max_tokens=400,
                    temperature=0.0,
                    category="entity_extraction",
                )
                return (result.get("text") or "").strip()

            text, was_cached = llm_cache.cached_or_call(
                content=content,
                function="extract_entities",
                call_fn=_call_llm,
                model_id=model_id(),
            )

            # Extract JSON array from response (LLM might add prose)
            # Look for [...] pattern
            m = re.search(r"\[[^\]]*\]", text, re.DOTALL)
            if m:
                text = m.group(0)
            entities = json.loads(text)
            if isinstance(entities, list):
                cleaned = []
                for e in entities:
                    if not isinstance(e, dict):
                        continue
                    name = (e.get("name") or "").strip()
                    if not name or len(name) > 100:
                        continue
                    cleaned.append(
                        {
                            "name": name,
                            "type": _normalize_type(e.get("type", "")),
                            "weight": max(0.0, min(1.0, float(e.get("weight", 1.0)))),
                        }
                    )
                if cleaned:
                    return cleaned[:8]  # cap at 8
    except Exception:
        pass  # fall through to heuristic

    # Heuristic fallback: extract capitalized noun phrases (simple, not great)
    return _heuristic_extract(content)


def _heuristic_extract(content: str) -> list[dict]:
    """Crude heuristic: extract capitalized multi-word phrases.

    Not as good as LLM-based extraction, but works without a model.
    Captures things like "MLX", "PostgreSQL", "v3.0 release".
    """
    # Find sequences of capitalized words (including version numbers)
    pattern = r"\b([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*(?:\s+\d+(?:\.\d+)*)?)\b"
    matches = re.findall(pattern, content)
    # Filter out single-letter and common false positives
    stopwords = {"The", "This", "That", "These", "Those", "It", "We", "You", "I"}
    entities = []
    seen = set()
    for m in matches:
        if m in stopwords or len(m) <= 1:
            continue
        if m.lower() in seen:
            continue
        seen.add(m.lower())
        entities.append({"name": m, "type": "concept", "weight": 0.6})
        if len(entities) >= 5:
            break
    return entities


# ── Persistence helpers ──────────────────────────────────────────────────


def save_entities_for_memory(memory_uri: str, entities: list[dict]) -> dict:
    """Save entities extracted from a memory + link them via memory_entities.

    Dedup by (name, type): existing entities are reused, not duplicated.

    Returns:
        {
          entities: [{uri, name, type}, ...],
          links: [{memory_uri, entity_uri}, ...],
          new_entities: N,         # how many were created (vs reused)
          reused_entities: M,
        }
    """
    if not entities:
        return {
            "entities": [],
            "links": [],
            "new_entities": 0,
            "reused_entities": 0,
        }

    new_count = 0
    reused_count = 0
    saved_entities = []
    saved_links = []

    with write_conn() as c:
        for ent in entities:
            name = ent["name"]
            etype = ent["type"]
            weight = ent.get("weight", 1.0)

            # Try to find existing entity with same (name, type)
            row = c.execute(
                "SELECT uri FROM entities WHERE name = ? AND type = ?",
                (name, etype),
            ).fetchone()

            if row:
                entity_uri = row["uri"]
                reused_count += 1
            else:
                # Create new entity
                slug = _slugify_name(name)
                entity_uri = make_uri("entity", slug)
                # Add type as suffix if there are collisions on name
                # (rare but possible — "Apple" the org vs "Apple" the food)
                existing_check = c.execute(
                    "SELECT 1 FROM entities WHERE uri = ?", (entity_uri,)
                ).fetchone()
                if existing_check:
                    # Add type suffix
                    entity_uri = make_uri("entity", f"{slug}-{etype}")

                try:
                    c.execute(
                        "INSERT INTO entities (uri, name, type, attrs) VALUES (?, ?, ?, ?)",
                        (entity_uri, name, etype, json.dumps({"weight": weight})),
                    )
                    new_count += 1
                except Exception:
                    # Race condition — fall back to lookup
                    row = c.execute(
                        "SELECT uri FROM entities WHERE name = ? AND type = ?",
                        (name, etype),
                    ).fetchone()
                    if row:
                        entity_uri = row["uri"]
                        reused_count += 1
                    else:
                        continue  # skip on real error

            # Link memory ↔ entity (upsert weight)
            try:
                c.execute(
                    "INSERT INTO memory_entities (memory_uri, entity_uri, weight) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(memory_uri, entity_uri) DO UPDATE SET weight = MAX(weight, excluded.weight)",
                    (memory_uri, entity_uri, weight),
                )
                saved_links.append({"memory_uri": memory_uri, "entity_uri": entity_uri})
            except Exception:
                pass

            saved_entities.append({"uri": entity_uri, "name": name, "type": etype})

        c.commit()

    return {
        "entities": saved_entities,
        "links": saved_links,
        "new_entities": new_count,
        "reused_entities": reused_count,
    }


def list_for_memory(memory_uri: str) -> dict:
    """List all entities linked to a memory."""
    rows = (
        conn()
        .execute(
            "SELECT e.uri, e.name, e.type, me.weight, me.created_at "
            "FROM memory_entities me "
            "JOIN entities e ON e.uri = me.entity_uri "
            "WHERE me.memory_uri = ? "
            "ORDER BY me.weight DESC, e.name",
            (memory_uri,),
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "name": r["name"],
            "type": r["type"],
            "weight": r["weight"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return {"items": items, "total": len(items), "memory_uri": memory_uri}


def list_memories_for_entity(entity_uri: str, limit: int = 50) -> dict:
    """List memories that mention a given entity."""
    rows = (
        conn()
        .execute(
            "SELECT m.uri, m.category, m.excerpt, me.weight, me.created_at "
            "FROM memory_entities me "
            "JOIN memories m ON m.uri = me.memory_uri "
            "WHERE me.entity_uri = ? "
            "ORDER BY me.weight DESC, me.created_at DESC LIMIT ?",
            (entity_uri, limit),
        )
        .fetchall()
    )
    items = [
        {
            "memory_uri": r["uri"],
            "category": r["category"],
            "excerpt": r["excerpt"],
            "weight": r["weight"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]
    return {"items": items, "total": len(items), "entity_uri": entity_uri}


def search_entities(query: str, limit: int = 20) -> dict:
    """Search entities by name (substring match)."""
    like_q = f"%{query}%"
    rows = (
        conn()
        .execute(
            "SELECT e.uri, e.name, e.type, e.created_at, "
            "COUNT(me.memory_uri) AS memory_count "
            "FROM entities e "
            "LEFT JOIN memory_entities me ON me.entity_uri = e.uri "
            "WHERE e.name LIKE ? "
            "GROUP BY e.uri "
            "ORDER BY memory_count DESC, e.name "
            "LIMIT ?",
            (like_q, limit),
        )
        .fetchall()
    )
    items = [
        {
            "uri": r["uri"],
            "name": r["name"],
            "type": r["type"],
            "created_at": r["created_at"],
            "memory_count": r["memory_count"],
        }
        for r in rows
    ]
    return {"items": items, "total": len(items), "query": query}
