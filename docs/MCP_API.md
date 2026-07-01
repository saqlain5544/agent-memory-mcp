# Agent-Memory MCP — Canonical API Reference

This document is the single source of truth for the `agent-memory` MCP server. Every tool name, input schema, return shape, and capability is documented here.

> **Auto-generated**: This doc is regenerated from `server.py` introspection. To regenerate, run `python ov_mcp/scripts/render_api_md.py`. Do not hand-edit the tool section — tool definitions in `server.py:list_tools()` are the canonical source.

---

## Server identity

```json
{
  "name": "agent-memory",
  "version": "11.0.0",
  "website_url": "https://github.com/saqlain/agent-memory",
  "transport": "stdio"
}
```

**Instructions to clients** (returned during `initialize` handshake):

> Local-first persistent memory layer for AI agents. 6 systems (memories, skills, bookmarks, snippets, decisions, tasks) backed by SQLite + FTS5 + sqlite-vec KNN + MLX embeddings (bge-m3, 1024-dim). Local LLM (LFM2.5-1.2B-Instruct, deterministic, lazy-load) for auto-enrichment (auto-tag, auto-excerpt, auto-classify) and query intent classification. No HTTP between components. ~5-15ms per write, ~3-30ms per hybrid read. Apple Silicon optimized (MLX). Memory preamble: at session start, run core_memory_get + task_list + memory_recall in parallel. Save on the five triggers: solved problem (insight), gotcha, user correction, 3+ tool errors (error), hard limit (blocker). Promote 2+ memories on the same procedure to a skill with description (Claude protocol). Full tool reference at ~/.agentic-engineering/ov-mcp/docs/MCP_API.md.

---

## Server capabilities

| Capability | Declared | Reason |
|---|---|---|
| `tools` | yes | 67 tools across 10 systems |
| `resources` | no | All data access goes through tools (write access control) |
| `prompts` | no | Procedural knowledge lives in skill files, not server-side prompts |
| `logging` | no | No structured log levels beyond stdout/stderr |
| `completions` | no | No argument autocompletion provided |

`tools.listChanged` notifications: **enabled** (clients are notified when the tool list changes — e.g., after a `skill_create` if the server caches tool definitions).

---

## Response shape conventions

All list endpoints return `{items, total, filter}`.
All search endpoints return `{items, total, query, took_ms}` (plus `rerank_method` for memories search).
All create/save/update endpoints return `{type, uri, created_at, updated_at, updated, ...type-specific}`.
Get-by-id returns `{uri, found, data}`.
Delete returns `{uri, status, deleted_at}`.
Bulk operations return `{succeeded, failed, total}` (each `failed` is `{uri, reason}`).
Errors return JSON-RPC 2.0 error objects: `{jsonrpc: "2.0", id: ..., error: {code: <int>, message: "<str>", data: <optional>}}`.

| Shape | When used | Fields |
|---|---|---|
| **Item** | create / save / update | `type`, `uri`, `created_at`, `updated_at`, `updated`, plus type-specific |
| **List** | list_all | `items`, `total`, `filter` (echoes back what was filtered on) |
| **Search** | search | `items`, `total`, `query`, `took_ms` |
| **Get** | get | `uri`, `found` (bool), `data` (or null) |
| **Delete** | delete | `uri`, `status`, `deleted_at` |
| **Bulk** | delete_bulk / complete_bulk | `succeeded`, `failed` (list), `total` |
| **Aggregate** | usage_stats, health_check | custom shape (no standard envelope) |
| **Error** | on failure | JSON-RPC error object (code, message, data optional) |

---

## Error handling

The server uses standard JSON-RPC 2.0 error codes:

| Code | Name | When |
|---|---|---|
| -32700 | Parse error | Invalid JSON received |
| -32600 | Invalid Request | Malformed request object |
| -32601 | Method not found | Unknown tool name |
| -32602 | Invalid params | Missing required param, type mismatch, enum violation |
| -32603 | Internal error | DB error, MLX load failure, uncaught exception |

The `data` field of the error carries `{hint: "...", uri?: "..."}` when applicable.

---

## Enums (canonical)

### Memory categories
Canonical: `insight`, `gotcha`, `fact`, `reference`, `decision`, `correction`, `pattern`, `convention`, `preference`, `procedure`, `error`, `blocker`, `custom`.
Aliases (accepted for backward compat): `solution → insight`, `stunner → gotcha`.
Case-insensitive.

### Task priority
Canonical: `low`, `medium`, `high`, `critical`.
Aliases: `urgent → critical`, `p0 → critical`, `blocker → critical`, `asap → critical`, `p1 → high`, `important → high`, `p2 → medium`, `normal → medium`, `default → medium`, `p3 → low`, `minor → low`.

### Task status
`pending`, `in_progress`, `done`, `cancelled`.

### Decision status (ADR lifecycle)
`proposed`, `accepted`, `deprecated`, `superseded`.

### Capture pattern captures
`error`, `correction`, `task` (only these three are auto-loaded by the plugin from `category='pattern'` memories).

### Skill lifecycle state
Derived from `created_at` and `last_used_at`:
- `fresh` — created within 30d, not superseded
- `stable` — 30-90d, used recently
- `stale` — 90d+ unused (demoted in confidence)
- `superseded` — `superseded_by` field set
- `deprecated` — `deprecated` field true

---

## Tools (67 total)

Tools are grouped by system. All tools follow MCP tool schema conventions: `name`, `description`, `inputSchema` (JSON Schema draft 2020-12). `outputSchema` is not currently emitted (descriptions are the contract for return shapes; see "Response shape conventions" above).

### Core memory (2 tools)

| Tool | Description | Input |
|---|---|---|
| `core_memory_get` | Return the bounded Hermes-style core memory snapshot `({agent_memory: str, user: str, task: str})`. Always injected into context. agent_memory capped at 2200 chars (~800 tokens); user profile at 1375 chars; active-task focus at 800 chars. | `{}` |
| `core_memory_set` | Update bounded core memory. `target='memory'` for agent notes (2200 char limit), `target='user'` for user profile (1375 char limit), `target='task'` for active-task focus (800 char limit). Returns error if the new text exceeds the cap — consolidate before retrying. | `{target: enum<memory,user,task>, text: string}` |

### Memories (24 tools)

| Tool | Description | Input |
|---|---|---|
| `memory_save` | Save a persistent memory. LLM auto-enrichment: auto-generates excerpt, auto-suggests tags, auto-classifies category (100% accuracy on hybrid classifier). Pass `category='custom'` to let the LLM pick. Categories: insight \| gotcha \| error \| blocker \| fact \| decision \| correction \| pattern \| custom. Dedup: `on_duplicate='tag'\|'bump'\|'refuse'` (default `'tag'`). `scope='user'\|'project'` auto-tags with container hash. | `{category: string, content: string, tags?: string[], context?: string, source?: string, scope?: enum<user,project>, on_duplicate?: enum<tag,bump,refuse>, allow_duplicate?: bool}` |
| `memory_recall` | Broad cross-scope recall. COMPACT BY DEFAULT (title+summary+uri+tags only). Returns `intent` field (keyword\|semantic\|question\|entity) for adaptive routing. Searches memories+skills+bookmarks+snippets+decisions in parallel, fuses via RRF (Cormack 2009, k=60). Cached per-session (256-entry LRU, 1h TTL). | `{query: string, limit?: int, scope?: enum<project,user>, mode?: enum<memories,hybrid>, compact?: bool, tier?: enum<t1_always,t2_recall,t3_deep>, session_id?: string, rewrite?: bool, format?: enum<markdown,json>}` |
| `memory_search` | Hybrid search within memories (FTS5 keyword + MLX cosine similarity rerank). Returns `intent` field for routing decisions. | `{query: string, category?: string, limit?: int}` |
| `memory_record_get` | Get a single memory by URI with full content. | `{uri: string}` |
| `memory_list` | List recent memories, optionally filtered by category. | `{category?: string, limit?: int}` |
| `memory_delete` | Soft-delete by URI (sets archived=1, confidence decays). | `{uri: string}` |
| `memory_delete_bulk` | Bulk soft-delete. Returns `{succeeded, failed, total}`. | `{uris: string[]}` |
| `memory_find_duplicates` | Pairwise cosine similarity across active memories. | `{threshold?: float}` |
| `memory_merge` | Mark `duplicate_uri` as duplicate of `canonical_uri`. Archives the duplicate. | `{canonical_uri: string, duplicate_uri: string}` |
| `memory_link` | Typed relation between two memories. | `{from_uri: string, to_uri: string, relation?: string}` |
| `memory_pending` | List staged writes awaiting approval (requires `MEMORY_WRITE_APPROVAL=true`). | `{}` |
| `memory_approve` | Approve a staged write by id. | `{id: string}` |
| `memory_reject` | Reject a staged write by id. | `{id: string}` |
| `memory_smart_tag` | Suggest relevant tags using local LLM. Falls back to frequency heuristic if model unavailable. | `{content: string}` |
| `memory_smart_excerpt` | Generate concise excerpt using local LLM. Falls back to truncation if model unavailable. | `{content: string, max_chars?: int}` |
| `memory_summarize` | Summarize memories in the neighborhood of a URI via co-occurrence graph. | `{uri: string, depth?: int, limit?: int}` |
| `memory_context` | Get context-optimized dump for LLM injection (uri + excerpt + confidence only). | `{query: string, limit?: int, format?: enum<markdown,compact>}` |
| `memory_consolidate` | Find near-duplicate memory pairs and suggest merges. | `{threshold?: float}` |
| `memory_diagnose` | Run diagnostics on the memory system. | `{}` |
| `memory_boost` | Boost a memory's confidence. | `{uri: string, amount?: float}` |
| `memory_pin` | Pin a memory — permanently protect from decay/archive. | `{uri: string}` |
| `memory_session_summary` | Summarize a session's memory activity. | `{session_id: string}` |
| `memory_reembed_all` | Re-embed all active memories under current `MEMORY_EMBED_MODEL`. Use after model swap. | `{batch_size?: int, systems?: enum<memories,bookmarks>}` |

### Skills (4 tools)

Skills follow Anthropic's Claude skill protocol. File-based skills live in `~/.agentic-engineering/skills/<name>/SKILL.md` and `~/.config/opencode/skill/<name>/SKILL.md`. The `description` parameter is **required** at create time — it tells future agents WHEN to invoke the skill.

| Tool | Description | Input |
|---|---|---|
| `skill_create` | Save a skill. `description` is required (Claude protocol: describes WHAT + WHEN to invoke). | `{name: string, content: string, triggers?: string[], source?: string, description?: string}` |
| `skill_view` | Get a single skill by name. | `{name: string}` |
| `skill_list` | List all skills (names + triggers, no content). | `{}` |
| `skill_delete` | Hard-delete a skill (no audit trail needed for procedural content). | `{name: string}` |
| `skill_search` | Hybrid FTS5+cosine search across skill names/content/description/triggers. | `{query: string, limit?: int}` |

### Bookmarks (4 tools)

| Tool | Description | Input |
|---|---|---|
| `bookmark_save` | Save a URL. Idempotent on URL (re-saving updates title/description/tags). | `{url: string, title: string, description?: string, tags?: string[]}` |
| `bookmark_list` | List recent bookmarks, optionally filtered by tag. | `{tag?: string, limit?: int}` |
| `bookmark_search` | Text search over URL+title+description+tags. | `{query: string, limit?: int}` |
| `bookmark_delete` | Delete a bookmark by URI. | `{uri: string}` |

### Snippets (4 tools)

| Tool | Description | Input |
|---|---|---|
| `snippet_save` | Save a reusable code block. Idempotent on (title, language). | `{title: string, code: string, language?: string, description?: string, tags?: string[]}` |
| `snippet_list` | List recent snippets, optionally filtered by language/tag. | `{language?: string, tag?: string, limit?: int}` |
| `snippet_search` | Text search over snippet title+code+description+tags. | `{query: string, language?: string, limit?: int}` |
| `snippet_delete` | Delete a snippet by URI. | `{uri: string}` |

### Decisions (4 tools)

ADR-shaped records with lifecycle (proposed → accepted → deprecated → superseded).

| Tool | Description | Input |
|---|---|---|
| `decision_log_save` | Save an ADR. Idempotent on title (re-saving updates fields). | `{title: string, choice: string, options?: string[], context?: string, rationale?: string, status?: enum<proposed,accepted,deprecated,superseded>, tags?: string[]}` |
| `decision_log_get` | Get a single decision by URI. | `{uri: string}` |
| `decision_log_list` | List decisions, optionally filtered by status/tag. | `{status?: string, tag?: string, limit?: int}` |
| `decision_log_update` | Update decision status (ADR lifecycle). Use `supersedes=<uri>` to mark an older decision as superseded. | `{uri: string, status: enum, supersedes?: string}` |
| `decision_log_search` | Text search over decision content. | `{query: string, limit?: int}` |

### Tasks (7 tools)

Tasks are operational, NOT semantic — excluded from `memory_recall`. Surface via `task_list(status='pending')`.

| Tool | Description | Input |
|---|---|---|
| `task_create` | Create a persistent task. Auto-stamped due_at if ms (heuristic). | `{title: string, description?: string, priority?: enum<low,medium,high,critical>, due_at?: number, tags?: string[]}` |
| `task_list` | List tasks, sorted by priority then due_at. | `{status?: enum, priority?: enum, tag?: string, limit?: int}` |
| `task_get` | Get a single task by URI. | `{uri: string}` |
| `task_update` | Update status / priority / title / description. Setting status='done' stamps completed_at. | `{uri: string, status?: enum, priority?: enum, title?: string, ...}` |
| `task_delete` | Soft-delete a task. | `{uri: string}` |
| `task_delete_bulk` | Soft-delete multiple tasks. Returns `{succeeded, failed, total}`. | `{uris: string[]}` |
| `task_complete` / `task_complete_bulk` | Mark task(s) done. Bulk version returns `{succeeded, failed, total}`. | `{uri: string}` / `{uris: string[]}` |

### Observability & Settings (6 tools)

| Tool | Description | Input |
|---|---|---|
| `memory_health` | Operational health: `{status, embedding, llm, vec_status, counts, recall_self_check, total_ms}`. LLM block shows model ID, calls, failures, success rate, avg latency. | `{}` |
| `memory_usage_stats` | Tool-call telemetry: per-tool call counts, latency p50/p95/p99, success rate. Optionally enriched with opencode.db model/agent/session context. | `{since_ts?: number, tool?: string, limit?: int, enrich?: bool}` |
| `memory_settings_get` | Get effective settings for a scope (global or container). Merges defaults ← global overrides ← scope overrides. | `{scope?: string}` |
| `memory_settings_update` | Set a per-container settings override. Returns the new effective value. | `{key: string, value: any, scope?: string}` |
| `memory_settings_list` | List all settings (defaults + overrides). | `{}` |
| `memory_settings_reset` | Reset settings to defaults. | `{scope?: string}` |

### Files (7 tools)

| Tool | Description | Input |
|---|---|---|
| `file_add` | Add a file to the knowledge base. | `{path: string, content?: string}` |
| `file_search` | Search indexed files. | `{query: string, limit?: int}` |
| `file_list` | List indexed files. | `{limit?: int}` |
| `file_delete` | Remove a file by URI. | `{uri: string}` |
| `file_delete_path` | Remove a file by path. | `{path: string}` |
| `files_clear` | Remove all files from the knowledge base. | `{}` |
| `files_ingest_directory` | Ingest all files in a directory (bounded). | `{path: string, extensions?: string[], maxDepth?: int, maxFiles?: int}` |

### Co-occurrence (5 tools)

| Tool | Description | Input |
|---|---|---|
| `cooccurrence_query` | Query co-occurrence statistics. | `{query: string}` |
| `cooccurrence_neighbors` | Find neighboring entities in the knowledge graph. | `{uri: string, depth?: int, limit?: int}` |
| `cooccurrence_entities_for_uri` | List entities linked to a URI. | `{uri: string}` |
| `cooccurrence_top_entities` | Return the most common entities. | `{limit?: int}` |
| `cooccurrence_stats` | Return co-occurrence system statistics. | `{}` |

---

## Transport

- **stdio JSON-RPC 2.0** (MCP spec default for subprocess servers)
- Spawned by opencode per session; exits on stdin EOF or parent death
- No HTTP / SSE support (intentional — opencode's MCP client uses stdio)

---

## Lifecycle

| Event | Server behavior |
|---|---|
| opencode session start | Spawned via `opencode.json:mcp.agent-memory.command` |
| `initialize` | Returns `{protocolVersion, capabilities, serverInfo, instructions}` |
| `tools/list` | Returns all 67 tools |
| `tools/call` | Routes by `name` to a handler in `server.py` |
| Session end (stdin EOF / parent death) | Singleton PID file cleaned, WAL checkpointed, exit |

---

## Performance contract (Apple Silicon, bge-m3 1024-dim, LFM2.5-1.2B)

| Path | Target p50 | Notes |
|---|---|---|
| `memory_save` (new) | ~15ms | embed ~12ms cold, ~2ms warm cache; LLM enrichment ~90ms (async, non-blocking) |
| `memory_save` (dedupe hit) | <1ms | hash check short-circuits embed |
| `memory_search` (50 candidates) | ~3-10ms | FTS5 + sqlite-vec KNN rerank; intent: ~0ms (heuristic path) |
| `memory_recall` (5 systems) | ~10-30ms | parallel system queries + RRF; intent: ~0ms |
| `memory_smart_tag` / `_smart_excerpt` | ~90-100ms | local LLM inference (LFM2.5-1.2B, deterministic) |
| `memory_health` | ~5ms | aggregated counts + recall self-check + LLM health |
| `bookmark_*`, `snippet_*`, `decision_*`, `task_*` | <2ms | pure SQL, no embed |
| `*_delete_bulk(50)` | ~5ms | single transaction |
| `memory_reembed_all(50)` | ~3-5s | full migration on model swap |

---

## Edge cases handled at the API

| Input | Behavior |
|---|---|
| `content=""` or `None` or whitespace | `ValueError` (JSON-RPC -32602 invalid params) |
| `tags="a,b,c"` (CSV string) | coerced to `["a","b","c"]` |
| `tags=None` | defaults to `[]` |
| `category="INSIGHT"` | normalized to lowercase |
| `category="xyz"` (unknown) | `ValueError` with canonical list |
| `priority="urgent"` or `"P1"` | aliased to `critical` / `high` |
| `due_at=1717000000000` (ms) | auto-detected, converted to seconds |
| `url="example.com"` (no scheme) | `ValueError` |
| `query=""` or whitespace | returns recent items (no FTS5/embed) |

---

## Conventions

- **Categories** are lowercase, hyphenated if multi-word.
- **Tags** match categories' style. Reuse existing tags when possible.
- **Triggers** are search-query-shaped, not implementation-shaped.
- **Content** is written for "future me reading this in 6 months." Concise, actionable, with the WHY.
- **Skill descriptions** follow Anthropic's protocol: `<what>. Use when <trigger1>, <trigger2>. Triggers: kw1, kw2, kw3.`

---

## Adding a new memory system

1. Add a migration to `ov-mcp/ov_mcp/core/db.py:MIGRATIONS` (with new version).
2. Create `ov-mcp/ov_mcp/systems/<system>.py` with `save`, `list_all`, `search`, `get`, `delete` (or similar).
3. Re-export from `ov-mcp/ov_mcp/systems/__init__.py`.
4. Add handlers + Tool definitions in `ov-mcp/server.py` and register in `TOOL_HANDLERS`.
5. Add to this doc under the new system's section.
6. If auto-capture should write to it, extend `ov-mcp/ae_mem_capture.py`.
7. Update the relevant skill (`agent-memory-overview`).

---

## Cross-references

- **Full tool reference:** this document.
- **Auto-capture plugin:** `~/.config/opencode/plugins/auto-capture.js`
- **Capture daemon (Unix socket):** `~/.agentic-engineering/ov-mcp/ae_mem_capture.py`
- **Capture pattern regex module:** Python's `regex` (Thompson NFA, linear-time guaranteed)
- **opencode MCP config:** `~/.config/opencode/opencode.json:mcp.agent-memory`
- **MCP spec:** https://modelcontextprotocol.io/specification/2025-06-18
- **AGENTS.md convention:** `~/.config/opencode/AGENTS.md` (global), project-level overrides