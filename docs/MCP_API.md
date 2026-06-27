# Agent-Memory MCP — Canonical API Reference

This document is the single source of truth for the `agent-memory` MCP
server. Every tool name, input schema, and return shape is documented
here. The canonical response shapes are enforced by helpers in
`ov_mcp/shapes.py`.

## Response shape conventions

All list endpoints return `{items, total, filter}`.
All search endpoints return `{items, total, query, took_ms}`.
All create/save/update endpoints return `{type, uri, created_at, updated_at, updated, ...type-specific}`.
Get-by-id returns `{uri, found, data}`.
Delete returns `{uri, status, deleted_at}`.
Errors return `{error, uri?, hint?}`.

| Shape | When used | Fields |
|---|---|---|
| **Item** | create / save / update | `type`, `uri`, `created_at`, `updated_at`, `updated`, plus type-specific |
| **List** | list_all | `items`, `total`, `filter` (echoes back what was filtered on) |
| **Search** | search | `items`, `total`, `query`, `took_ms` |
| **Get** | get | `uri`, `found` (bool), `data` (or null) |
| **Delete** | delete | `uri`, `status`, `deleted_at` |
| **Aggregate** | usage_stats, health_check | custom shape (no standard envelope) |
| **Error** | on failure | `error`, `uri?`, `hint?` |

---

## Enums (canonical)

### Memory categories
Canonical: `insight`, `gotcha`, `fact`, `reference`, `decision`, `correction`,
`pattern`, `convention`, `preference`, `procedure`, `error`, `blocker`, `custom`.
Aliases (accepted for backward compat): `solution → insight`, `stunner → gotcha`.
Case-insensitive.

### Task priority
Canonical: `low`, `medium`, `high`, `critical`.
Aliases: `urgent → critical`, `p0 → critical`, `blocker → critical`, `asap → critical`,
`p1 → high`, `important → high`, `p2 → medium`, `normal → medium`, `default → medium`,
`p3 → low`, `minor → low`.

### Task status
`pending`, `in_progress`, `done`, `cancelled`.

### Decision status (ADR lifecycle)
`proposed`, `accepted`, `deprecated`, `superseded`.

### Capture pattern captures
`error`, `correction`, `task` (only these three are auto-loaded by the
plugin from `category='pattern'` memories).

### Time handling
`due_at` and `since_ts` accept both seconds (>1) and milliseconds (>1e12).
The server auto-detects and normalizes to seconds internally.

---

## Memory system

### `memory_save` — create or update a memory
```python
memory_save(
    category: str,            # see canonical list above
    content: str,             # required, non-empty after strip
    tags: list[str] | None = None,   # or CSV string; None → []
    source: str | None = None,
    *,
    dedupe_threshold: float = 0.92,
    allow_duplicate: bool = False,
) -> dict                       # Item shape
```

Returns Item shape with fields: `category, tags, deduplicated`.
On dedupe-hit: `deduplicated=True` and `merged_into=<canonical_uri>`.

### `memory_search` — semantic + FTS5 hybrid search
```python
memory_search(query: str, category: str | None = None, limit: int = 5) -> dict  # Search shape
```

Empty/whitespace query → returns recent memories (no embedding cost).

### `memory_recall` — search across all 5 memory systems
```python
memory_recall(query: str, limit: int = 8) -> dict
```

Returns nested:
```json
{
  "memories":  {"items": [...], "total": N, "query": "...", "took_ms": ms},
  "skills":    {"items": [...], "total": N, ...},
  "bookmarks": {"items": [...], "total": N, ...},
  "snippets":  {"items": [...], "total": N, ...},
  "decisions": {"items": [...], "total": N, ...},
  "total":     <sum>,
  "query":     "...",
  "took_ms":   ms
}
```

### `memory_list` — most-recent memories
```python
memory_list(category: str | None = None, limit: int = 50) -> dict  # List shape
```

### `memory_delete` — soft-delete by URI
```python
memory_delete(uri: str) -> dict  # Delete shape
```

### `memory_find_duplicates` — cosine > threshold pairs
```python
memory_find_duplicates(threshold: float = 0.85) -> dict  # List shape
```

Each item: `{canonical, duplicate, score, category, canonical_excerpt, duplicate_excerpt}`.

### `memory_merge` — archive duplicate, bump canonical confidence
```python
memory_merge(canonical_uri: str, duplicate_uri: str) -> dict
```

### `memory_pending` / `memory_approve` / `memory_reject` — write-approval gate
Only used when `MEMORY_WRITE_APPROVAL=true`.

### `memory_link` — placeholder for memory relationships
Currently no-op (returns acknowledgement).

### `core_memory_get` / `core_memory_set` — bounded Hermes-style snapshot
```python
core_memory_get(target: str) -> str       # target: 'memory' or 'user'
core_memory_set(target: str, text: str) -> dict
```

Limits: `MEMORY_CHAR_LIMIT = 2200`, `USER_CHAR_LIMIT = 1375` (truncated on write).

---

## Skill system

### `skill_create` — save a skill
```python
skill_create(name: str, content: str, triggers: list[str] | None = None, source: str | None = None) -> dict  # Item
```

### `skill_list` — all skills (alphabetical)
Returns List shape.

### `skill_view` — get one skill by name
Returns Get shape.

### `skill_search` — hybrid FTS5+vector
Returns Search shape. Empty query → recent skills.

### `skill_delete` — hard delete (no audit)

---

## Bookmark system

### `bookmark_save` — save URL bookmark (idempotent on URL)
```python
bookmark_save(url: str, title: str, description: str = "", tags: list[str] | None = None, source: str | None = None) -> dict  # Item
```

URL must start with `http://` or `https://`.

### `bookmark_list` / `bookmark_search` / `bookmark_delete`

---

## Snippet system

### `snippet_save` — save code block (idempotent on title+language)
```python
snippet_save(title: str, code: str, language: str = "text", description: str = "", tags: list[str] | None = None, source: str | None = None) -> dict  # Item
```

### `snippet_list` (with optional language/tag filter) / `snippet_search` / `snippet_delete`

---

## Decision system (ADR)

### `decision_log_save` — save structured decision
```python
decision_log_save(
    title: str,           # ADR title (idempotency key)
    choice: str,          # what was decided
    options: list[str] | None = None,   # alternatives considered
    context: str = "",    # situation
    rationale: str = "",  # why this choice
    owner: str | None = None,
    status: str = "accepted",   # proposed | accepted | deprecated | superseded
    tags: list[str] | None = None,
) -> dict  # Item
```

### `decision_log_get` / `decision_log_list` / `decision_log_update`

```python
decision_log_update(uri: str, status: str, supersedes: str | None = None) -> dict
```

---

## Task system

### `task_create`
```python
task_create(
    title: str,
    description: str = "",
    owner: str | None = None,
    due_at: float | None = None,        # seconds OR milliseconds (auto-detect)
    priority: str = "medium",          # aliases accepted
    tags: list[str] | None = None,
    source: str | None = None,
) -> dict  # Item
```

### `task_list` — ordered by priority (critical first), then due_at
Filters: `status`, `priority`, `owner`, `tag`, `limit`.

### `task_update` — partial update (any subset of fields)
```python
task_update(
    uri: str,
    status: str | None = None,         # setting 'done' auto-stamps completed_at
    priority: str | None = None,
    title: str | None = None,
    description: str | None = None,
    due_at: float | None = None,
    owner: str | None = None,
    add_tags: list[str] | None = None,
) -> dict
```

### `task_complete` — shortcut for `task_update(status='done')`
### `task_get` / `task_delete`

---

## Observability

### `memory_health` — operational status snapshot
Returns custom aggregate shape with `status` (ok/degraded), `db.*`,
`embedding.*`, `counts.*`, `usage.*`, `timings_ms.*`. ~1ms.

### `memory_usage_stats` — tool_usage aggregates
Args: `since_ts` (epoch s or ms; default now-24h), `tool` (filter),
`limit` (default 25; max 200), `enrich` (best-effort opencode.db join).

Returns: `window`, `total_calls`, `success_calls`, `success_rate`,
`latency_ms.{count,min,avg,p50,p95,p99,max}`, `by_tool`, `recent`,
`process.{own_pid,parent_pid,source_cwd,disabled}`, `enrichment?`.

### `list_capture_patterns` — read live model-written regex patterns
```python
list_capture_patterns(captures: str | None = None, limit: int = 200) -> list[dict]
```

Returns: `[{uri, captures, regex, flags, min_match_count, window_seconds,
severity, notes, tags, created_at}]`.

Used by the `auto-capture.js` opencode plugin (via `ae_mem_capture.py`
Unix socket) to discover capture phrases without code redeploy.

---

## Edge cases handled at the API boundary

| Input | Behavior |
|---|---|
| `content=""` or `None` or whitespace-only | `ValueError` |
| `tags="a,b,c"` (CSV string) | coerced to `["a","b","c"]` |
| `tags=None` | default to `[]` |
| `category="INSIGHT"` | normalized to `insight` (case-insensitive) |
| `category="xyz"` (unknown) | `ValueError` with canonical list |
| `priority="urgent"` or `"P1"` | aliased to `critical` / `high` |
| `due_at=1717000000000` (ms) | auto-detected and converted to seconds |
| `url="example.com"` (no scheme) | `ValueError` |
| `due_at` in the past | accepted (no validation) |
| `query=""` or whitespace | returns recent items (no FTS5/embed call) |
| `category=""` | `ValueError` |
| `category="a/b"` | `ValueError` (no path traversal) |

---

## Performance budget

| Path | Target p50 | Notes |
|---|---|---|
| `memory_save` (new) | <5ms | embed on cache miss (~2ms) |
| `memory_save` (dedupe hit) | <0.5ms | hash check short-circuits embed |
| `memory_save` (repeat) | <0.5ms | LRU cache hit |
| `memory_search` | <1ms | embedding cache + FTS5 |
| `memory_recall` | <1ms | parallel system queries |
| `memory_list` | <0.5ms | pure SQL |
| `bookmark_*`, `snippet_*`, `decision_*`, `task_*` | <0.5ms | pure SQL, no embed |
| `memory_health` | <1ms | aggregated counts |
| `memory_usage_stats` | <1ms | aggregated counts |
| `memory_usage_stats(enrich=True)` | <1ms | one cross-DB read |

---

## Module layout (for contributors)

```
ov-mcp/
├── memory_backend.py            # SHIM — re-exports for backward compat
├── ov_mcp/
│   ├── __init__.py              # public API re-exports
│   ├── shapes.py                # canonical response shape helpers
│   ├── core/
│   │   ├── db.py                # SQLite + migrations + connection
│   │   ├── embed.py             # MLX worker + LRU cache + vector ops
│   │   └── normalize.py         # category/priority/due_at/slug/validation
│   ├── systems/
│   │   ├── memories.py          # semantic + FTS5 + dedupe
│   │   ├── skills.py            # FTS5 + triggers
│   │   ├── bookmarks.py         # URLs
│   │   ├── snippets.py          # code blocks
│   │   ├── decisions.py         # ADR
│   │   ├── tasks.py             # persistent todos
│   │   ├── patterns.py          # live model-written regex patterns
│   │   └── cross_search.py      # search across all 5 systems
│   └── obs.py                   # usage telemetry + health check
├── ae_mem_capture.py            # Unix-socket capture daemon
├── server.py                    # MCP server (handlers + dispatch)
└── docs/
    └── MCP_API.md               # this file
```