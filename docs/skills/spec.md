# Skills Spec v2

> Authoritative specification for skills stored in agent-memory.
> This document defines what a skill IS, how it MUST be structured, and
> how the system enforces the spec at write time. The companion
> `agent-memory-skill` skill (`~/.agentic-engineering/skills/agent-memory-skill/SKILL.md`)
> is the agent-facing version; this document is the implementation contract.

---

## 1. Purpose

A **skill** is a reusable multi-step procedure that:

1. **Auto-loads** when the agent's current query matches its triggers
   (no explicit `recall` call needed — the hybrid FTS5+vector search
   surfaces it)
2. **Persists forever** — skills do not decay (unlike memories)
3. **Composes** with other skills via a `requires` dependency list
4. **Self-describes** — the metadata alone tells the agent WHEN to
   invoke it, no body-read required

Skills are NOT for facts, decisions, or gotchas. Those go in
`memory_save`. Skills are for **procedures** (the "how").

---

## 2. The decision rule — memory vs skill

```
                  ┌────────────────────────────────────┐
                  │ Did you save the same fact /        │
                  │ gotcha 2+ times across sessions?    │
                  └───────────────┬────────────────────┘
                                  │ yes
                                  ▼
                  ┌────────────────────────────────────┐
                  │ Is it a multi-step procedure        │
                  │ (not a one-liner command)?          │
                  └───────────────┬────────────────────┘
                                  │ yes
                                  ▼
                            save as SKILL
                                  ▲
                                  │ upgrade path
                                  │
                  memory_save × N  ┘
```

If unsure, save as a memory first. Upgrade to a skill once you've saved
2+ memories on the same topic.

---

## 3. Schema

### Frontmatter (YAML, required)

```yaml
---
name: <kebab-case-identifier>          # required, 3-80 chars
description: <text>                    # required, 30-500 chars
when_to_use: <text>                    # optional separate field (alternative to embedded "Use when..." in description)
triggers: [keyword1, keyword2, ...]    # required, 3-10 entries
version: 1.0.0                         # optional, semver, default "1.0.0"
requires: [other-skill-name]           # optional, list of skill names this depends on
user_invocable: true                   # optional bool, default true (false = auto-loaded only)
---
```

### Body (Markdown, required)

```markdown
# <Skill Title>

One-line summary.

## When to use
- Bullet describing trigger condition
- Bullet describing another trigger condition

## When NOT to use
- Anti-pattern this skill would mishandle

## Steps
1. Step one — concrete action / command / decision
2. Step two — expected output / verification
3. Step three — what to do if it fails

## Verify
How to confirm the skill worked (curl, exit code, file presence, etc.)

## Common failures
- Failure mode → fix
- Failure mode → fix
```

### Database columns

The DB stores these separately (no frontmatter wrapping):

| Column | Type | Notes |
|---|---|---|
| `name` | TEXT PK | kebab-case, 3-80 chars |
| `content` | TEXT | markdown body, ≤8000 chars |
| `description` | TEXT | 30-500 chars, must include "Use when" hint |
| `triggers` | TEXT (JSON array) | 3-10 keywords |
| `source` | TEXT | origin (user / auto-import / test) |
| `created_at` | REAL | epoch seconds |
| `updated_at` | REAL | epoch seconds |
| `use_count` | INT | incremented on each load (skill_view hit) |
| `last_used_at` | REAL | epoch of last skill_view |
| `requires` | TEXT (JSON array) | other skill names this needs |
| `superseded_by` | TEXT | name of successor skill (if any) |
| `deprecated` | INT (0/1) | if 1, hidden from list by default |
| `user_invocable` | INT (0/1) | default 1, false = auto-loaded only |
| `version` | TEXT | semver |
| `simhash` | INT | 64-bit body fingerprint for near-dup detection |

---

## 4. Length policy

| Field | Min | Recommended | Hard max | Reason |
|---|---|---|---|---|
| `name` | 3 | 5-40 | 80 | Short = readable; long = search-hostile |
| `description` | 30 | 50-300 | 500 | Need enough context for agent to match intent |
| `content` (chars) | 100 | 1500-4000 | **8000** | 8000 chars ≈ 2000 tokens; 5 skills ≈ 10K tokens |
| `content` (lines) | 5 | 30-80 | **200** | Hard cap for context budget |
| `triggers` (count) | **3** | 3-7 | **10** | <3 = too narrow, >10 = generic noise |
| `requires` (count) | 0 | 0-3 | 10 | Deep dependency chains are a code smell |

**The 8000-char body cap is the critical one.** It exists because
agents load skills into context on every session start (or when triggers
match). A 50KB skill body is worse than no skill — it pollutes the
context window.

---

## 5. Naming conventions

| Rule | Example | Anti-example |
|---|---|---|
| kebab-case | `deploy-to-fly` | `Deploy To Fly`, `deploy_to_fly` (snake-case is OK but kebab is preferred) |
| Action verb prefix | `add-local-embedding`, `reset-ov-locks`, `debug-mcp-server` | `local-embedding`, `ov-locks` (vague noun) |
| No version suffix | `agent-memory-save` | `agent-memory-save-v2` (use the `version` field instead) |
| No project prefix | `deploy-to-fly` | `corpus-quran-deploy` (the trigger matcher scopes by content, not name) |
| No underscores in long names | `debug-mcp` | `debug_mcp_server_connection_failure` (too specific, will only match that exact phrase) |

---

## 6. Trigger design

Triggers are **what the user is likely to say or type** when this skill applies.

**Good triggers:**
- `["mlx", "apple silicon", "embeddings", "local llm"]` — matches "set up local embeddings on Mac"
- `["deploy", "fly.io", "production"]` — matches "deploy to fly"
- `["reset", "ov", "locks"]` — matches "the OV locks are stuck, reset them"

**Bad triggers:**
- `["add_local_embedding_skill"]` — implementation detail, not user language
- `["python", "code"]` — too generic, matches everything
- `["error", "bug", "fix"]` — too generic, no domain signal

**Trigger tuning rules:**
- Aim for **3-7** triggers. <3 is brittle; >10 means the skill is too broad.
- Include 1-2 single-word triggers AND 1-2 multi-word phrases
- The hybrid matcher (FTS5 + cosine) handles fuzzy match — you don't need every variant
- If the user typed it once, it's probably a trigger

---

## 7. Body design

### Structure (recommend, not enforce)

```markdown
# <Title>

<One-line summary>

## When to use
- <Trigger condition 1>
- <Trigger condition 2>

## When NOT to use
- <Anti-pattern>

## Steps
1. <Concrete action>
2. <Expected output>
3. <Failure recovery>

## Verify
<How to confirm>

## Common failures
- <Mode> → <fix>
```

### What goes in the body (DO)

- Specific commands the agent should run
- Exact API names, function signatures, file paths
- Concrete examples (worked for me when X)
- Decision branches ("if exit code is 1, try Y; if 137, try Z")
- Verification step ("confirm by running curl ... expecting 200")

### What does NOT go in the body (DON'T)

- **Project-specific trivia** that won't generalize
- **Long code dumps** — link to a file or `snippet_save` it instead
- **Speculative future plans** — skills document current truth
- **Multiple unrelated procedures** — split into separate skills
- **Tutorial-style prose** — the agent doesn't need "in this section we will..."

---

## 8. Enforcement (write-side)

The `skill_create` API applies the following validation:

### Hard reject (save fails with explicit error)

| Rule | Code |
|---|---|
| Missing `name` | `missing_name` |
| Name not kebab-case or >80 chars | `invalid_name` |
| Missing `description` | `missing_description` |
| Description <30 or >500 chars | `description_length_invalid` |
| Description has no "Use when" hint AND no `when_to_use` field | `missing_use_when_hint` |
| Empty body | `empty_body` |
| Body >8000 chars | `body_too_long` |
| Body >200 lines | `body_too_many_lines` |
| <3 triggers | `too_few_triggers` |
| >10 triggers | `too_many_triggers` |
| Creating with `deprecated=1` | `cannot_create_deprecated` |

### Soft warn (save succeeds, warning returned)

| Rule | Code |
|---|---|
| Description <50 chars | `description_awkward` |
| Body has no `## When to use` section | `body_no_when_section` |
| Body has no `## Steps` section | `body_no_steps_section` |
| Body starts without `#` heading | `body_no_heading` |
| Name doesn't start with a verb (heuristic) | `name_no_action_verb` |
| No `version` field | `missing_version` |
| `requires` references a non-existent skill | `requires_dangling` |

The response shape includes a `protocol` field:
```json
{
  "uri": "mem://skill/<name>",
  "warnings": ["body_no_when_section"],
  "errors": []
}
```

If `errors` is non-empty, the save is rolled back and the response
includes the list. The agent sees the error and fixes the skill.

---

## 9. Enforcement (read-side)

### `skill_list` (auto-include in agent context)

Returns only skills where:
- `deprecated=0` OR caller passes `include_deprecated=true`
- `name IN (active set)` — based on `superseded_by` chain (latest wins)

Returns shape:
```json
{
  "items": [
    {
      "name": "...",
      "description": "...",  // truncated to 200 chars for list view
      "triggers": [...],
      "version": "1.0.0"
    }
  ],
  "total": 7
}
```

Note: **list does NOT return full content**. The agent should call
`skill_view(name=...)` only for the specific skill it needs.

### `skill_search(query, ...)` (used at session start)

Hybrid FTS5 + cosine match against `(content + description + triggers)`.
Returns top N with description + triggers (no full content). Same
filter rules as `skill_list`.

### `skill_view(name)` (full content load)

Returns full content + description + triggers + version + requires +
superseded_by + deprecated + use_count + last_used_at. Increments
`use_count` and updates `last_used_at` on each view (so we can
identify dead skills later).

### Composition (requires)

If skill A's `requires` lists skill B, and the agent invokes A via
auto-match, the system also loads B into context (resolved recursively,
deduplicated). The agent sees both skills' full content.

---

## 10. Lifecycle

| Action | How |
|---|---|
| Mark deprecated | `skill_create(name=X, deprecated=true, superseded_by=Y)` |
| Find dead skills | `use_count=0 AND last_used_at IS NULL OR last_used_at < now-90d` |
| Update content | `skill_delete(name=X)` + `skill_create(name=X, content=new)` |
| Bump version | `skill_create(name=X, version=1.1.0, content=new)` (use_count persists per name) |

---

## 11. Agent-facing prompt

The agent prompt should be updated (in `AGENTS.md` and the
`agent-memory-skill` SKILL.md) to include:

```markdown
## When to write a skill (not a memory)

| Symptom | Action |
|---|---|
| Same fact saved as memory 2+ times | Promote to skill |
| Multi-step workflow just completed successfully | Save as skill immediately |
| Specialist ran a non-trivial procedure | Save as skill |
| Single one-liner or trivial command | Don't skill it |
| Project-specific trivia | Memory, not skill |
| Will need this procedure again | Skill |

## Skill template (use this)

\`\`\`yaml
---
name: <verb-first-kebab-case>           # e.g. deploy-to-fly, debug-mcp, reset-ov-locks
description: <one-line summary>. Use when <trigger condition>. Triggers: kw1, kw2, kw3.    # 50-300 chars
triggers: [kw1, kw2, kw3, kw4]            # 3-7 user-likely phrases
version: 1.0.0
---

# <Skill Title>

<One-line summary>

## When to use
- <trigger condition>

## When NOT to use
- <anti-pattern>

## Steps
1. <concrete action>
2. <expected output>
3. <failure recovery>

## Verify
<how to confirm>
\`\`\`

## Hard limits (the API will reject)

- name: 3-80 chars, kebab-case
- description: 30-500 chars, must include "Use when" or `when_to_use` field
- triggers: 3-10
- content body: ≤8000 chars / ≤200 lines
- empty body / missing name / missing description → rejected

## Soft warnings (save succeeds, agent sees)

- description <50 chars → `description_awkward`
- body has no `## When to use` section → `body_no_when_section`
- name doesn't start with a verb → `name_no_action_verb`
```

---

## 12. Tests

Existing tests in `ov_mcp/core/test_claude_skill_protocol.py` cover
the schema validator. v2 adds:

- `test_length_caps_rejected` — body >8000 chars rejected
- `test_too_few_triggers_rejected` — <3 triggers rejected
- `test_too_many_triggers_rejected` — >10 triggers rejected
- `test_deprecated_create_rejected`
- `test_round_trip_preserves_metadata` — name/version/use_count persist
- `test_skill_list_excludes_deprecated` — `skill_list` default hides deprecated
- `test_superseded_chain_resolves_to_latest` — walking superseded_by gives head
- `test_requires_chain_loads_dependencies` — invoking A loads B
- `test_use_count_increments_on_view` — view bumps the counter
- `test_search_excludes_deprecated_by_default`

---

## 13. Migration plan

Since the DB was wiped (clean start), no migration is needed. New
skills written from this point forward follow v2.

Existing skills at `~/.agentic-engineering/skills/*` and
`~/.config/opencode/skill/*` are unaffected — they're filesystem-only
and loaded by opencode's native skill loader, not by agent-memory.

---

## 14. Open questions

1. Should `skill_create` also auto-import into the filesystem skill
   dirs (so opencode's native loader sees them)? Currently no — they
   live separately. Decision deferred.
2. Should `skill_delete` be soft (archive) or hard? Currently hard.
   No audit trail needed — skills can always be recreated.
3. Should `user_invocable=false` skills still appear in `skill_list`?
   Probably yes, but tagged `(auto-load only)` so the agent doesn't
   try to invoke them via the `skill` tool.