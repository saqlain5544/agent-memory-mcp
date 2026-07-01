# Skill System Design — World-Class

## Problem statement

The agent-memory MCP needs a skill system that:
- Lets an agent **create** skills (procedural knowledge) at the right moments
- Lets an agent **load** skills on-demand based on context
- Is **mathematically and algorithmically sound**
- Is the **best in the world** by combining the best ideas from Claude skills, opencode skills, supermemory, MCP, and modern information retrieval.

## Format: YAML frontmatter + markdown body

Two existing systems (opencode, agentic-engineering) already converge on:

```markdown
---
name: <unique-id>
description: <one-line summary>
when_to_use: <trigger description>
triggers: [<keyword>, ...]
requires: [<other-skill>, ...]
version: <semver>
deprecated: <bool>
superseded_by: <name>
user_invocable: <bool>
---

<markdown body: procedure, examples, edge cases>
```

## When should an agent CREATE a skill?

Three classes of triggers:

1. **Explicit user request** — "remember this for next time", "save this as a skill".
2. **Pattern detection** — auto-capture: same procedure executed ≥3 times across sessions.
3. **Successful novel procedure** — first time a procedure worked, after the agent verifies the user wanted it. Don't auto-create on first try.

All three go through `skill_create()` which:
- Validates frontmatter (name, description, body required)
- Deduplicates via SimHash on body + name → reject if near-duplicate of existing skill
- Computes embedding lazily (first search)
- Writes to FTS5 + cosine index

## When should an agent LOAD a skill?

Multi-stage retrieval with confidence-based cascade:

| Stage | Cost | What | When used |
|---|---|---|---|
| 0 | ~0ms | Keyword match against `triggers[]` | Always (gates everything) |
| 1 | ~1ms | FTS5 BM25 over name + description + body | After stage 0 fires |
| 2 | ~50ms | Cosine rerank (MLX embedding) | After stage 1 returns ≥1 hit |
| 3 | ~0ms | LRU cache (top-20 most recently loaded) | Persistent across calls |

A skill is LOADED (its content returned to the agent's context) when its confidence exceeds a threshold. Confidence combines:
- Stage 0 keyword match score (binary, ±0.3)
- Stage 1 BM25 score (normalized, 0-1)
- Stage 2 cosine score (0-1)
- Trigger phrase match bonus (when query contains a literal trigger word: +0.2)

## When should an agent LOAD A SPECIFIC SKILL BY NAME?

User-invocable skills (`user_invocable: true`) bypass the trigger matcher. The user (or another agent) explicitly names the skill; the loader returns it directly from LRU or DB.

## Lifecycle

| State | Definition | Behavior |
|---|---|---|
| Fresh | created_at within 30d, no supersession | Auto-loadable on trigger match |
| Stable | 30d-90d, used recently | Auto-loadable, full score |
| Stale | 90d+ unused | Auto-flagged, demoted (confidence ×0.7) |
| Superseded | `superseded_by` set | Not loaded directly; loader suggests replacement |
| Deprecated | `deprecated: true` | Not loaded by trigger; manual load only |

## Mathematical foundations

### Trigger matching — combined score

```
score(skill, query) = (
    α * bm25_norm(skill, query)          # lexical, ~1ms via FTS5
  + β * cosine(query_emb, skill_emb)     # semantic, ~50ms via sqlite-vec
  + γ * trigger_match(query, skill.triggers)  # exact keyword match bonus
  - δ * staleness_penalty(skill)          # 0 to 0.3
) * freshness_factor(skill)
```

Default weights: α=0.4, β=0.5, γ=0.3, δ=0.1.

Confidence threshold for auto-loading: **0.55**.

### Reciprocal Rank Fusion (Cormack 2009)

Combining BM25 + cosine ranks with RRF: `score = Σ 1/(k + rank_i)`, k=60.
Proven robust in production IR (used by Elastic, Vespa, etc.).

### Dedup via SimHash (Charikar 2002)

64-bit fingerprint of body. Two skills with Hamming distance ≤ 3 are near-duplicates.
Sub-linear search via LSH banding.

### Caching — LRU with Belady bound

LRU achieves ≤2× the optimal offline cache (Belady's MIN algorithm) for any access pattern.
ARC (Adaptive Replacement Cache) learns from access patterns and beats LRU on scan-resistant workloads.
For a 20-skill cache, LRU is sufficient; ARC if memory permits.

### Embedding strategy

MLX on Apple Silicon, dim=384, ~30ms per embedding.
Lazy: compute on first search, cache forever in `embeddings` table.
For 100 skills, full embedding pass = 3 seconds (one-time).

### Why cosine over L2

Cosine is invariant to magnitude, which means embedding quality matters more than text length. For semantic similarity (the use case), cosine is the standard.

### Why BM25 over TF-IDF

BM25 has tunable saturation (k1) and length normalization (b). For short queries against skill descriptions, BM25 dominates plain TF-IDF (Robertson & Zaragoza 2009).

## Composition

Skills declare `requires: [other-skill]`. The loader does topological sort to determine load order. Cycle detection prevents infinite recursion. After loading a skill, any required skills are auto-loaded in dependency order.

## Performance budget

| Op | Target | Measured |
|---|---|---|
| Trigger match (cold) | <100ms | TBD |
| Trigger match (warm cache) | <5ms | TBD |
| Skill load (full content) | <10ms | TBD |
| Embedding (one skill) | <50ms | TBD |
| Dedup check (SimHash) | <1ms | TBD |

## Algorithm: trigger extraction

For a query Q, derive a trigger phrase set T(Q):
- All lowercase words from Q
- Strip stopwords (English ~150, configurable)
- Each remaining word is a candidate trigger

For a skill with `triggers: ["foo", "bar baz"]`:
- A trigger "foo" matches if "foo" ∈ T(Q)
- A trigger "bar baz" matches if BOTH "bar" ∈ T(Q) AND "baz" ∈ T(Q)

This means single-word triggers are easy; multi-word triggers require all words present.

## Plan

1. ✅ Research (existing skills, opencode, supermemory, MCP, math)
2. Design (this doc)
3. Extend `skills` table schema (frontmatter parsed fields)
4. Implement `skill_create(name, body, **frontmatter)` with validation + dedup
5. Implement `skill_load(query, **filters)` with multi-stage retrieval
6. Implement LRU cache (in-memory, 20 entries)
7. Implement SimHash dedup
8. Implement lifecycle (staleness, supersession)
9. Tests + benchmark
10. Hook into auto-capture for procedure detection