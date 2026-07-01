# Generalizing the agent-memory entity boost

**Status**: planning — no code changes until this is reviewed.

## Problem statement

The agent-memory MCP is a general-purpose persistent memory layer designed to
work for any project. The tag schema (`ov_mcp/core/tag_schema.py`) already
defines a generic prefix-based taxonomy covering:

- **Quranic analysis**: `quran:root:*`, `quran:surah:*`, `quran:ayah:*`, `quran:concept:*`, `quran:school:*`
- **Code work**: `code:module:*`, `code:function:*`, `code:file:*`
- **Cross-cutting**: `user:*`, `project:*`

The boost layer was added to give tagged memories a small ranking boost when
the query mentions a specific entity. **However, the implementation I built
hardcodes the Quranic domain.** Specifically:

1. **`_extract_query_entities` only knows about `quran:root`, `quran:surah`,
   `quran:ayah` patterns.** It has no awareness of `code:module`, `user:*`,
   or any other domain.

2. **The slugifier (`_normalize_root`) hardcodes Buckwalter transliteration**
   (`$` → `sh`, `ḍ` → `d`, etc.). For a code-domain corpus, these characters
   don't appear. For a Quranic corpus they should work, but they shouldn't
   leak into a general code path.

3. **The benchmark corpus is heavily Quranic.** The "general" benchmark has
   6/15 Quranic queries; the "Quranic" benchmark has 10/10 Quranic root
   queries. Code-domain coverage is 0. A corpus of code memories would
   never exercise the boost.

4. **The "free insurance" finding is corpus-specific.** With a Quranic
   corpus where FTS5/cosine both align with the entity tag, the boost
   factor doesn't change ordering. A code corpus with weaker
   entity-to-text alignment might show a real lift.

## What the boost should look like (general version)

```
                    ┌─────────────────────────────┐
                    │      query text             │
                    │  "how does Foo.bar work"    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  schema-driven extractor    │
                    │  reads _PREFIXES from       │
                    │  tag_schema.py              │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  candidate entity set:      │
                    │  {code:module:foo,          │
                    │   code:function:bar, ...}   │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  per-prefix normalizer      │
                    │  (slugify, lowercase,       │
                    │   strip diacritics,         │
                    │   domain-specific)          │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  expanded entity set:       │
                    │  {code:module:foo,          │
                    │   code:module:foo-bar, ...}  │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  RRF combine + boost         │
                    │  if entry_tag in q_entities │
                    │  → multiply score by 1.20×  │
                    └─────────────────────────────┘
```

The schema-driven extractor is the key change. Today it's a hardcoded
list of regex patterns. Tomorrow it reads from `tag_schema._PREFIXES`.

## Proposed refactor

### 1. Schema-driven extraction (replaces `_extract_query_entities`)

```python
def _extract_query_entities(query, prefix_registry=None):
    """Generic entity extraction using the tag schema."""
    if prefix_registry is None:
        from ov_mcp.core.tag_schema import _PREFIXES
        prefix_registry = _PREFIXES

    entities = set()
    for prefix, kind, value_re in prefix_registry:
        # Find substrings matching `prefix_value` pattern
        # e.g., for "quran:root:", look for 1-5 letter runs in query
        # e.g., for "code:module:", look for module-shaped runs
        for m in re.finditer(rf"\b({value_re.pattern[1:-1]})\b", query):
            candidate = f"{prefix}{m.group(1).lower()}"
            if _validate(prefix, m.group(1)):
                entities.add(candidate)
    return entities
```

The `kind` from `_PREFIXES` lets the extractor know the value shape (root
vs. surah vs. module). The regex inside each entry constrains the value
shape.

### 2. Per-prefix normalizers (replaces `_normalize_root`)

```python
_PREFIX_NORMALIZERS: dict[str, callable] = {
    "quran:root:": _normalize_buckwalter_root,
    # other prefixes can register their own
}
```

Each domain registers its own slugifier. Buckwalter only applies to
`quran:root:`. Code-domain tags use a different slugifier (or none).

### 3. General benchmark

Replace the current TEST_QUERIES / QURANIC_QUERIES with a cross-domain
benchmark:

- **Code**: "How does the agent-memory save_memory function work?",
  "module: ov_mcp/memories.py", "function: search_memories"
- **Quranic**: keep 5-10 to maintain the current validation
- **Project ops**: "what's the opencode import workflow", "AGENTS.md rules"
- **User prefs**: "user:* tag examples", "project_tag calculation"
- **Edge cases**: empty, unknown, mixed

50+ queries total. Each domain exercises the same boost mechanism but
on its own tag patterns. The benchmark measures per-domain precision
separately, then aggregates.

### 4. Tune the boost factor per-domain

The "free insurance" finding was for Quranic content. After the
refactor, run the sweep per-domain:

- Quranic: keep 1.20× (or tune if corpus changes)
- Code: measure, then tune
- General: measure, then tune

If the factor matters for some domains but not others, the right
answer is a per-prefix default in the schema, not a single global
constant.

## Risks

1. **The existing Quranic queries should still work after the refactor.**
   The Quranic domain becomes one of N domains, not special-cased.
2. **The benchmark is the new ground truth.** The current Quranic
   benchmark is too narrow; the cross-domain one becomes the canonical
   measure.
3. **Existing imports keep their raw form.** The boost still matches
   the raw tag, the new mechanism just adds normalized forms. No
   re-import needed.
4. **Tag schema validation is the safety net.** A new prefix added
   without a normalizer still works (just no slugification). A new
   query pattern that doesn't match any prefix returns no entities.
   No false positives in either direction.

## What I should have done from the start

Read `tag_schema.py` first. Built the boost to read from `_PREFIXES`
from day one. Treated Buckwalter as a per-prefix plugin. Used a
cross-domain benchmark from the start. The Quranic corpus is the
richest signal I have, but it shouldn't be the design constraint.

## Plan

1. Write this doc, get user sign-off.
2. Refactor `_extract_query_entities` to be schema-driven.
3. Move `_normalize_root` to a per-prefix registry.
4. Build the cross-domain benchmark.
5. Re-run all sweeps on the cross-domain benchmark.
6. Document per-domain defaults in `tag_schema.py`.

No code changes until the user reviews this plan.
