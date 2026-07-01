# Karpathy's LLM-Wiki vs. agent-memory — Analysis & Verdict

> Research notes compiled July 2026 from Karpathy's original tweet
> (April 2026), the starmorph community guide, and rohitg00's
> "LLM Wiki v2" extension. Goal: assess value of the pattern, compare
> it to our agent-memory implementation, and identify a better
> hybrid architecture.

---

## 1. What Karpathy actually proposed

Karpathy's April 2026 tweet described a personal knowledge base
pattern: drop source documents into a `raw/` directory, then have an
LLM incrementally compile them into a `wiki/` of `.md` files with
backlinks, concept pages, and an index. The LLM maintains everything;
humans mostly read. The IDE is Obsidian.

**Three layers** (per starmorph guide):

1. **`raw/`** — immutable source documents (articles, papers, repos,
   images, datasets). The LLM reads but never modifies.
2. **`wiki/`** — LLM-generated markdown. `index.md` is the catalog,
   `log.md` is the append-only operation log. Concept/entity/source/
   comparison subdirectories.
3. **`CLAUDE.md`** — schema + workflow rules the LLM follows on every
   ingest/query/lint.

**Three operations** the LLM performs:

- **Ingest** — read a new source, create/update related wiki pages,
  update index.
- **Query** — read index.md, navigate to relevant pages, synthesize
  answer with `[[wikilinks]]`.
- **Lint** — scan for contradictions, orphan pages, stale claims,
  supersession.

**Intellectual lineage** (per starmorph): Vannevar Bush's 1945
"Memex" essay. Bush's Memex failed because cross-references had to
be maintained by hand. LLM-Wiki solves this: "the cost of
maintenance is near zero."

---

## 2. What the community added (v2 by rohitg00)

The original has known limitations once the wiki grows past a few
hundred pages. rohitg00's "LLM Wiki v2" extension (April 2026)
addresses them:

| Limitation in v1 | v2 addition |
|---|---|
| All content equally valid forever | **Confidence scoring** (Ebbinghaus decay; reinforced on access) |
| Raw observations treated as facts | **Consolidation tiers**: working → episodic → semantic → procedural |
| Flat pages with wikilinks | **Typed knowledge graph**: entities + relations (uses / depends on / contradicts / supersedes) |
| Manual ingest / lint | **Hooks**: auto-ingest on new source, auto-lint on schedule, auto-save on query |
| Single user / agent | **Mesh sync** for multi-agent; private vs shared scoping |

Commenters (Ar9av, stevesolun, Arnav) added **5 systemic degradation
risks** even v2 doesn't fully solve:

1. **Cross-entity inference pollution** — hybrid retrieval pulls facts
   from Company A to answer questions about Company B. Needs
   `entity-bound evidence scoping` with scope tags per edge.
2. **Conjectures solidify into facts** — confidence 0.85 doesn't
   distinguish "verified from official docs" from "the agent guessed
   this last session." Needs **epistemic states**: `fact | verified_inference | hypothesis | speculation`.
3. **Contradictions as noise** — recency-weighted supersession
   destroys the cognitive signal. Needs **conflict-as-research**
   mechanism that spawns a structured task on contradiction.
4. **Decisions without reasoning paths** — distillation loses the
   "why." Needs **decision memory** with pros/cons/rejected
   alternatives/conditions.
5. **No router or timeline** — full-scope search at 100K+ objects is
   expensive. Needs **intent-based router** + **time-aware index** for
   "what did we think about X in 2024?" queries.

---

## 3. Karpathy LLM-Wiki vs. our agent-memory — head-to-head

| Dimension | LLM-Wiki (Karpathy) | agent-memory (us) |
|---|---|---|
| **Storage** | `.md` files on disk + Obsidian | SQLite + FTS5 + sqlite-vec |
| **Memory types** | One type: wiki pages | 6 systems: memories, skills, bookmarks, snippets, decisions, tasks |
| **Search** | Obsidian + QMD (BM25 + vector + LLM rerank) | FTS5 + sqlite-vec cosine + RRF fusion (hybrid) |
| **Knowledge graph** | Wikilinks (untyped) | `memory_links` table + `cooccurrence` table (entity graph with weights) |
| **Lifecycle** | None (v1) / confidence + decay (v2) | `memory_confidence` table: confidence, recall_count, last_recalled_at, last_decay_at, archived |
| **Supersession** | None (v1) / recency-weighted (v2) | `decay_memories()` archives unused; we DON'T have explicit supersession chains |
| **Maintenance** | Manual ingest, periodic lint | Auto-capture daemon (now removed); decay cron; trust the LLM via MCP `memory_save` |
| **Multi-agent** | Single agent (v1) / mesh sync (v2) | Single user, multiple agents via shared DB + per-call `source` attribution |
| **Source traceability** | `raw/` file paths cited inline | `source` field in memory row; confidence based on `recall_count` not source quality |
| **Contradiction handling** | Lint operation finds them | Not implemented |
| **Decision recording** | Stored as wiki pages | Stored in `decisions` table (with `superseded_by`) — but reasoning path not captured |
| **Procedural knowledge** | Wiki pages with steps | `skills` table (with v2 spec — frontmatter, triggers, requires, lifecycle) |
| **Episodic memory** | `log.md` (append-only) | `tool_usage` table + session logs in `format_injections` |
| **UI** | Obsidian (best-in-class for reading) | Custom dashboard (`localhost:7861`) with stats/search/filters |
| **Hot-path cost** | LLM call per ingest/query (~1-5s) | `memory_recall` is hybrid FTS5+vec, ~30ms (cached) |
| **Scale sweet spot** | <100K tokens of wiki | Same — but SQLite handles 100K memories fine |
| **Schema enforcement** | `CLAUDE.md` is a suggestion | Hard reject at write-time via `skill_validator.py` |
| **"use when" hint** | Convention only | Hard requirement (validated) |
| **Cross-process access** | Single user, single machine | MCP server, multi-process, REST dashboard |
| **Token throughput optimization** | Compiled wiki = cheap reads | Compiled memories = cheap reads + cosine recall |

---

## 4. Where Karpathy's pattern is GENUINELY better than ours

The pattern is **right about three things** that we underweight:

### 4.1 The `raw/` layer (immutable sources)
We have **no equivalent**. Our memories are saved statements, not
linked to source documents. When we look up a memory, we have no
way to verify "where did this come from." A memory that says
"MLX embeddings are thread-affine" — when was that verified? Which
test? Which version?

**Verdict:** We should add a `sources` table that holds immutable
source documents (with content_hash for dedup) and a `memory_sources`
many-to-many join table.

### 4.2 The `index.md` + `log.md` pattern
Our `tool_usage` table is close to `log.md` but lacks a *semantic*
index. We have FTS5 indices on memory content, but no human-readable
catalog the LLM reads at session start to navigate.

**Verdict:** Add a periodically-generated `system_index.md` to the
agent-memory MCP that lists the top 20 memories per category. The
LLM can `view(index)` once per session to orient itself without
needing to load all memories.

### 4.3 LLM-maintained cross-references
Wikilinks are **untyped** but the LLM writes them anyway. Our
`memory_links` table is typed (relation column) but largely unused
in production. The v2 commentary is right: we should auto-create
typed links when an agent writes a memory that references another
memory's concept.

**Verdict:** Wire memory_link creation into `memory_save` when the
new memory's content references an existing memory's excerpt.

---

## 5. Where our agent-memory is GENUINELY better than Karpathy's

### 5.1 Spec enforcement at write-time
Karpathy's pattern depends on the LLM following `CLAUDE.md` correctly.
We have **hard validation** (`skill_validator.py`) that rejects bad
skills. The pattern is fragile; the API is reliable.

### 5.2 Multiple memory systems (not just "wiki pages")
We have 6 distinct types: memories (facts), skills (procedures),
bookmarks (URLs), snippets (code), decisions (ADRs), tasks (work).
Each has its own schema, validation, and lifecycle. Karpathy's wiki
tries to flatten everything into markdown — but a code snippet and
an ADR have different structural requirements.

### 5.3 Decay & retrieval signal
Our `memory_confidence` table tracks recall_count and decays
unused memories. This is the **single most valuable property** of a
memory system — without it, the system becomes a junk drawer (the
exact complaint rohitg00 has about v1 wikis). Karpathy's pattern
relies on manual lint to remove stale pages; we rely on automatic
decay.

### 5.4 Hybrid search at 30ms
Our FTS5 + sqlite-vec + RRF fusion is ~30ms per query. Karpathy's
"read index.md, navigate" is correct but slow (multiple LLM calls).
For high-frequency recall, ours wins.

### 5.5 REST dashboard
We have a working HTTP dashboard with stats, search, filters, and
detail views. Karpathy uses Obsidian, which is excellent for reading
but not for analytics.

### 5.6 Schema migration system
We have proper versioned migrations (`db.py` `_run_migrations`).
Karpathy's wiki has no migration story — if you change `CLAUDE.md`,
you re-process every page.

---

## 6. Is there a BETTER system?

Yes — and it's essentially **the union of both, plus the v2+commentary
additions**. Here's the architecture I'd propose:

### 6.1 Core idea: **Memory Layers** (not flat pages)

```
┌─────────────────────────────────────────────────────────────┐
│ AGENT-MEMORY v2 — Hybrid of LLM-Wiki + agent-memory + v2    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Layer 0: SOURCE CORPUS (immutable)                         │
│  ─────────────────────────────────                          │
│  sources table: raw_text, content_hash, url, ingested_at     │
│  memory_sources M2M join: which memories cite which sources  │
│  NEVER MODIFIED after ingest. LLM reads only.              │
│                                                             │
│  Layer 1: OBSERVATIONS (raw, recent, decaying fast)         │
│  ─────────────────────────────────                          │
│  memories table: existing (uri, content, category, tags)     │
│  High decay rate (Ebbinghaus). Use case: "what just         │
│  happened?" NOT auto-promoted to layers above.              │
│                                                             │
│  Layer 2: EPISODES (consolidated from observations)          │
│  ──────────────────────────────────────────                 │
│  New episodes table OR use category="episode" with          │
│  supersession links. Compressed narrative of a session.     │
│  References sources. Decay medium.                          │
│                                                             │
│  Layer 3: SEMANTIC MEMORY (cross-session facts)              │
│  ──────────────────────────────────────────                 │
│  Existing memories table, category="insight"/"fact".        │
│  Decay slow. The "what we know" layer.                      │
│                                                             │
│  Layer 4: PROCEDURAL MEMORY (skills)                         │
│  ──────────────────────────────                            │
│  Existing skills table. No decay (until superseded).        │
│  The "how we do things" layer.                              │
│                                                             │
│  Layer 5: EPISTEMIC INDEX (catalog)                          │
│  ──────────────────────────────                            │
│  New auto-generated `index.md` in memory. Lists the top N    │
│  memories per category + how many sources back each.        │
│  Updated on every memory_save / decay. The LLM reads this    │
│  first at session start.                                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 Required additions to our current system

| Priority | Addition | Effort | Rationale |
|---|---|---|---|
| **P0** | Add `sources` table + `memory_sources` join table | 1 day | Karpathy's biggest miss in v1 |
| **P0** | Add `system_index` table (auto-generated catalog) | 0.5 day | LLM reads at session start |
| **P1** | Auto-create `memory_links` on save when content references another memory | 1 day | Make the knowledge graph actually populated |
| **P1** | Add `epistemic_state` column: `fact / verified_inference / hypothesis / speculation` | 0.5 day | Prevents guess-as-fact drift |
| **P1** | Add `evidence_scope` to memory_links: `entity_only / local_generalizable / global` | 0.5 day | Prevents cross-entity leakage |
| **P2** | Decision memory enhancement: capture `alternatives_considered`, `constraints`, `rejected_reason` | 1 day | Restore reasoning path |
| **P2** | Contradiction detection on memory_save | 2 days | Lint before commit, not after |
| **P3** | Router/planner for hybrid search at 100K+ scale | 3 days | Intent-aware retrieval |
| **P3** | Time-aware index (timeline view) | 2 days | "What did we think about X in 2024?" |

### 6.3 What NOT to adopt from LLM-Wiki

| Pattern | Why not |
|---|---|
| `.md` files on disk as primary storage | We already have SQLite — better for hybrid search, multi-process access, atomic writes. Markdown export can be a *view* on top. |
| Obsidian as the UI | Obsidian is great for personal reading but doesn't fit multi-agent/MCP workflows. Our dashboard is the right tool for our scale. |
| `CLAUDE.md` for schema enforcement | Suggestions are unreliable. Hard validation in `skill_validator.py` is better. |
| Pure LLM-driven maintenance | Cost + latency. Our hybrid (LLM writes via MCP, automatic decay cron) is more efficient. |

### 6.4 The mental model

Karpathy's framing: **"knowledge as a wiki you read."**
Our framing: **"knowledge as a database you query."**

The hybrid should be: **"knowledge as a database you query AND a markdown view you read."** Every memory has both an API representation (rows in tables, queryable) AND an export-to-markdown path (for Obsidian-style reading). The LLM works against the API; the human reads against the export.

---

## 7. Verdict & recommendation

**Does Karpathy's LLM-Wiki hold value?** YES — three specific things:
1. The `raw/` immutable sources concept is genuinely missing from us.
2. The LLM-maintained cross-references is a workflow we should automate.
3. The `index.md` navigation pattern is good for orienting the LLM at session start.

**Is there a better system?** YES — the hybrid described in §6. It's mostly our existing agent-memory with three P0 additions (sources table, system_index table, auto-link on save) and two P1 epistemic upgrades (epistemic_state column, evidence_scope column).

**Should we abandon our approach?** NO. Our agent-memory has better:
- Write-time validation (vs CLAUDE.md suggestions)
- Decay/retrieval signal (vs manual lint)
- Multi-system separation (skills/decisions/snippets vs flat wiki)
- Search latency (~30ms hybrid vs LLM-mediated navigation)
- Multi-process access (MCP server + dashboard)

**Where should we focus next?**
1. **P0: Add `sources` table** — this is the single highest-value gap. Without source traceability, we can't audit or verify anything we remember.
2. **P0: Add `system_index`** — saves LLM time at session start, gives us a navigation surface.
3. **P1: Auto-link on save** — populate the knowledge graph automatically. This is what rohitg00's v2 commentary correctly identifies as the unlock for the graph being useful.
4. **P1: Epistemic state column** — the cheapest prevention for "guess becomes fact" drift.

**What to ignore:**
- The "wiki" framing as primary storage. Markdown is a view, not the truth.
- The single-system vs multi-system debate. We have 6 systems for a reason.
- The "Obsidian as UI" position. Our dashboard is purpose-built.

---

## 8. Sources

- Karpathy tweet (April 2026): https://x.com/karpathy/status/2039805659525644595
- starmorph community guide: https://blog.starmorph.com/blog/karpathy-llm-wiki-knowledge-base-guide
- rohitg00 v2 extension: https://gist.github.com/rohitg00/2067ab416f7bbe447c1977edaaa681e2
- Original YouTube setup guide: https://www.youtube.com/watch?v=iXd0t60YmMw
- Hacker News thread on Karpathy's tweet: https://news.ycombinator.com/item?id=47640875