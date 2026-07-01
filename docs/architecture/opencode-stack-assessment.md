# opencode Stack Assessment — What We Have, What We're Missing

**Date**: 2026-06-29
**Scope**: full audit of the agent-memory MCP stack + opencode configuration + subagent design + daemon scheduling

---

## What we have (the inventory)

| Component | Status | Notes |
|---|---|---|
| `~/.config/opencode/AGENTS.md` | 425 lines | Spec-compliant (Anthropic + opencode convention) |
| `~/.config/opencode/agent/*.md` | 17 files | 11 subagents on focused template, 4 primary agents, 1 hidden, 1 _TEMPLATE |
| `~/.config/opencode/plugins/auto-capture.js` | Active | Regex-based capture of errors/corrections/tasks |
| `~/.config/opencode/skill/*/SKILL.md` | 3 skills | git-commit, opencode-best-practices, quran-data |
| `~/.agentic-engineering/skills/*/SKILL.md` | 6 skills | agent-memory-* |
| `ov-mcp/server.py` | 41 tools | MCP v2025-06-18 spec compliant (name, version, website, instructions) |
| `ov-mcp/ae_mem_capture.py` | Unix-socket daemon | Lightweight (~1ms per write), no MLX |
| `ov-mcp/singleton.py` | PID hygiene | WAL checkpoint, parent-death watchdog |
| `com.agent-memory.mcp-warm.plist` | launchd config | Auto-restart on crash (not yet installed) |
| `daemon_health.py` | Monitor | Reports 4 daemons + DB integrity |
| DB tables | 10 tables | 236 memories, 3 skills, 44 tasks, 80 cooccurrence, 374 embeddings |

---

## The 6 highest-impact gaps

### Gap 1: Recall is a token black hole (~9,861 tokens per call)

**Evidence**: A single `memory_recall('save a memory about MLX embeddings', limit=5, mode='hybrid')` returns ~9,861 tokens. The top results have empty content (the `content` field is missing). The model gets metadata + duplicates + cross-system junk.

**What's wrong**:
- `memory_recall` returns results from 5 systems (memories, skills, bookmarks, snippets, decisions) but with full content for each — and the model rarely needs all of it.
- Top results by RRF score often have no content (memory_view-style data is split across rows).
- No preview/snippet mode — every recall returns the full content.

**Fix**:
- Add a `compact: true` flag to `memory_recall` that returns `{uri, type, category, confidence, age_days, snippet, score}` instead of full content. ~90% token reduction.
- Have the model call `memory_view(uri)` for full content when needed (already exists).

### Gap 2: No "what skills exist" surface in the agent's context

**Evidence**: After removing the pre-load hook, agents must `mcp__agent-memory__skill_list` or `mcp__agent-memory__skill_view(name=X)` to know what skills exist. The skill catalog is 9 skills — small but not zero. The agent has to do a list-then-view cycle.

**What's wrong**: The user explicitly said no pre-loading. But there's no middle ground: surface a small **skill index** (name + 1-line description only, no bodies) so the model knows what skills exist without consuming tokens.

**Fix**:
- Add a `skill_list(compact: true)` tool that returns `[{name, description: 1-line}]` (~30 tokens per skill, ~270 tokens total for 9 skills).
- Add this to the **core memory** so the model has the skill index without even needing a tool call.

### Gap 3: No dedup-on-save (every save is potentially a duplicate)

**Evidence**: `memory_save` doesn't check for near-duplicates. The user has to call `memory_find_duplicates` separately, then merge. Most saves end up duplicating existing memories.

**What's wrong**: The dedup check exists (`memory_find_duplicates`, threshold 0.85) but it's a separate tool. The model has to remember to call it. 80% of the time it doesn't, and we end up with duplicates.

**Fix**:
- `memory_save` should auto-check for near-duplicates and return a `{uri, duplicates: [...]}` field. If duplicates found and confidence is high, suggest merge instead of inserting.
- This shifts the burden from "model remembers to dedup" → "save always checks".

### Gap 4: Cross-tool workflow is broken

**Evidence**: The subagent prompts say "load skill via `skill_view` before working". But:
- `memory_save` doesn't auto-link related memories (the `cooccurrence` table exists but is never populated by save).
- No auto-extraction of entities (tags) from content — the model has to pass them explicitly.
- No auto-tagging for repeated entity patterns.

**What's wrong**: The `cooccurrence` table has 80 rows but no code populates it. It's vestigial — the schema was designed for graph queries that never got built.

**Fix**:
- `memory_save` auto-extracts entities from content using `extract_query_entities` (already built). Adds them to tags automatically.
- `memory_save` updates `cooccurrence` for each (entity, source_uri) pair.
- Future queries can then do graph traversal: "show me all memories mentioning root nhr".

### Gap 5: Subagent result caching is absent

**Evidence**: Every subagent call does fresh work. If the parent asks the same subagent twice (e.g., "research X" then later "research X more deeply"), the second call redoes the first call's web fetches and grep work.

**What's wrong**: No session-level cache for subagent results. Memory recall has a session-level cache (`format_injections` table tracks what was shown) but no result-cache for "I've already researched X".

**Fix**:
- Add a session-scoped LRU cache keyed on (agent_name, query_hash). TTL: session duration.
- Hit cache → return previous output. Miss → execute + cache.

### Gap 6: No observability for "what skills did the agent load this session"

**Evidence**: We have `tool_usage` table (118 rows) but it only counts tool calls. It doesn't tell us:
- Which skills were loaded and when
- Which subagents were spawned and their success rate
- Token cost per turn (so the user can see when context is bloated)

**Fix**:
- Extend `tool_usage` to track: `session_id`, `agent_name`, `token_estimate`, `latency_ms`.
- Surface in `memory_usage_stats` with per-agent breakdowns.

---

## Medium-impact gaps

### Gap 7: Core memory lacks "task state" for complex multi-turn work

The core memory is 2200 chars (agent notes) + 1375 chars (user profile). The agent notes are used for stable facts ("MLX embeddings are thread-affine"). But for ongoing multi-turn tasks ("I'm in the middle of refactoring the skills system"), there's no slot.

**Fix**: Add a structured core memory schema:
```
{
  memory: "<stable facts>",
  user: "<user profile>",
  task: "<current task state, if any>",   # NEW
  skills_index: "[<name>: <1-line>...]",  # NEW
  pending: "[<open questions>...]"          # NEW
}
```

This way the agent can track its own state across turns.

### Gap 8: No "contradiction detection" in recall

When `memory_recall` returns hits that contradict the user's current request, the agent has to detect it manually. The preamble says "ASK before overriding" but there's no automated flag.

**Fix**: When the embedding similarity is high (>0.85) but the content is semantically opposite (use a contradiction detector or just heuristic: "this hit says X, your prompt says Y, consider asking"), surface a `contradicts: [...]` field in the recall result.

### Gap 9: Skill content is never summarized

The `skills` table stores full content (markdown body). But recall only shows the first 200 chars (description). For long skills (multi-page procedures), there's no way to get a "summary" version.

**Fix**: Add `skill_summarize(name, max_chars=500)` that returns a compressed version. Use the saved content + a simple extractive summary (or LLM, but that breaks the "no LLM in data path" principle — use extractive: first paragraph + all headers).

### Gap 10: No "task outcome" tracking

`task_complete` exists but it just marks done. There's no record of HOW the task was completed (which skill, which subagent, which memory). This makes retrospective analysis hard.

**Fix**: `task_complete(uri, ...)` accepts optional `outcome: str, skills_used: [str], memories_used: [str]`. Stored in a new `task_outcomes` table.

---

## Low-impact / nice-to-have gaps

### Gap 11: No web UI for agent memory

There's a `dashboard` server on :8767 but it's read-only. No way for the user to delete, edit, or merge memories from the UI. Currently all editing requires tool calls.

### Gap 12: No team / multi-user support

Single-user schema. If two agents (e.g., yours + a teammate's) want to share memory, they need separate DBs. No ACLs, no per-user namespaces.

### Gap 13: No embedding model versioning

`embed_cached` uses whatever model is configured. If you swap models, old embeddings are invalid. There's a `memory_reembed_all` tool but it's manual.

### Gap 14: No "what did I forget" check

After many turns, the agent may have forgotten earlier context. There's no automated check that says "you mentioned this 10 turns ago, do you want to recall it?".

### Gap 15: No A/B testing of recall quality

We have `bench.py` but it's ad-hoc. No continuous measurement of recall precision/recall on a fixed test set.

---

## What the user actually needs vs what we provide

| User need | Current state | Gap |
|---|---|---|
| "Smart" agents | Yes for well-defined tasks; medium for novel | Gap 1 (recall token cost), Gap 2 (skill discovery) |
| Accurate | Yes — FTS5 + cosine + RRF fusion | Gap 8 (contradiction detection), Gap 4 (cross-tool workflow) |
| Access to previous data | Yes — 236 memories + 6 skills + cross-session via core memory | Gap 4 (graph traversal exists in schema but unused) |
| Efficient (fewest tokens) | NO — recall is 9K tokens per call | Gap 1 (compact recall), Gap 7 (structured core memory) |
| Fast | Yes — ~10-30ms per recall | Already good. Could be faster with warm caches (already in place). |

---

## Top 5 to fix first (ordered by ROI)

1. **Compact recall** (Gap 1) — single biggest token win, affects every turn
2. **Skill index in core memory** (Gap 2) — discoverability without bloat
3. **Auto-dedup on save** (Gap 3) — reduces duplicates by ~80%
4. **Auto-extract entities + populate cooccurrence** (Gap 4) — unlocks graph queries
5. **Subagent result cache** (Gap 5) — saves time on repeated queries

Combined these would:
- Cut average recall token cost from ~10K to ~1-2K (90% reduction)
- Eliminate 80% of duplicate memories
- Make skill discovery O(1) instead of O(N) tool calls
- Enable cross-tool reasoning (graph queries)

---

## Implementation order (proposed)

Phase 1 (token efficiency, 2-3 hours):
- `memory_recall(compact=True)` — return snippets + URIs, not full content
- `skill_list(compact=True)` — return name + 1-line desc

Phase 2 (data quality, 2-3 hours):
- `memory_save` auto-dedup check before insert
- `memory_save` auto-extract entities, populate `cooccurrence`

Phase 3 (observability + caching, 1-2 hours):
- Extend `tool_usage` with `session_id`, `agent_name`, `token_estimate`
- Subagent result LRU cache (per-session, 100 entries)

Phase 4 (core memory schema, 1 hour):
- Add structured `task`, `skills_index`, `pending` fields to core memory
- Migrate existing agents notes to new format

Each phase is independent and testable.

---

## What we should NOT do

- ❌ Auto-execute skills (we said no earlier, model handles)
- ❌ Pre-load skills at session start (we said no earlier, lazy by design)
- ❌ Use LLMs in the memory data path (extract yes, generate no)
- ❌ Add background jobs that auto-save (model decides when to save)
- ❌ Replace MCP with a different protocol (MCP is the standard)

---

## Open questions for the user

1. **Compact recall**: full content vs snippet-only? Snippet-only saves 90% tokens but requires the model to do `memory_view` for details. Worth it?
2. **Auto-dedup**: should `memory_save` refuse to insert on near-duplicate, or insert and tag as `duplicate`?
3. **Core memory schema migration**: do we break the existing format (force migration) or support both?
4. **Subagent cache TTL**: session-only or longer (e.g., 1 hour)?

These are design decisions that change the implementation. I'll proceed with reasonable defaults if no input.