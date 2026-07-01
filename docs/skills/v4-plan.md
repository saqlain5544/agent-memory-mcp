# agent-memory v4.0 — Better Search, Faster LLM, Smarter Context

> Planning doc for v4.0. Designed July 1, 2026. Builds on v3.0+v3.1
> foundation. Estimated effort: ~5 days for implementation + tests.

---

## Goal

Make agent-memory the most relevant + fastest personal memory system
possible. Specifically:

1. **Search relevance**: beat naive cosine with hybrid retrieval + MMR
2. **Search latency**: stay under 50ms p99 for typical queries
3. **LLM speed**: cut LLM calls by 80% via content-hash cache + batching
4. **Context optimization**: 50% fewer tokens loaded per session via
   index-first navigation
5. **OpenCode harness**: make agent-memory the primary knowledge source

## Non-goals

- Beat Google. Google's scale, latency, and infrastructure is 5 orders of
  magnitude beyond what we can match on a single MacBook. We optimize
  for relevance-per-query at our scale (1K-100K memories), not web-scale
  ranking.

- Multi-modal search (images, audio). Not in our use case.

- Distributed retrieval. We have one DB, one process.

---

## 1. Better Semantic Engine

### Current state

`memory_save()` flow:
- FTS5 candidates (BM25) → top 200
- Cosine rerank via sqlite-vec → top limit
- Confidence Bayesian update → boost recalled memories

Problems:
- BM25 score is computed but never mixed with cosine — we use only cosine
- No MMR — 5 near-duplicates can rank top
- No query expansion — "MLX bugs" misses "machine learning framework crash"
- No reranking — first-stage ranking is final
- FTS5 score is binary "match or not" via MATCH operator

### v4.0 design

**Stage 1: Hybrid retrieval (BM25 + dense + entity + temporal)**

For each query, compute four signals per candidate:

1. **BM25 score** from FTS5 (proper, not just match/no-match)
2. **Dense cosine** from sqlite-vec (existing)
3. **Entity overlap** — Jaccard similarity between query entities and
   memory entities (uses our v3.1 entity extraction)
4. **Recency boost** — exponential decay based on `created_at` (newer = better)

Each signal normalized to [0, 1] via min-max within the candidate set.
Final score = weighted sum:

```
score = α·bm25 + β·cosine + γ·entity_overlap + δ·recency
       where α + β + γ + δ = 1
```

Default weights: α=0.4, β=0.4, γ=0.15, δ=0.05. Tunable via env vars.

**Stage 2: Reciprocal Rank Fusion (RRF)** for combining BM25 ranking with
dense ranking. Standard formula:

```
RRF(d) = Σ_i  weight_i / (k + rank_i(d))
```

k=60 is the standard constant. This handles the case where one signal
ranks doc highly and the other doesn't.

**Stage 3: MMR reranking for diversity**

After top-K retrieval, apply Maximal Marginal Relevance to avoid
returning 5 near-duplicates:

```
MMR(d) = λ·relevance(d) - (1-λ)·max_{d' ∈ selected} sim(d, d')
```

λ=0.7 (favor relevance). Default K=20 → return top-10 after MMR.

**Stage 4: Optional cross-encoder reranking**

For queries where Stage 1+2+3 returns ambiguous results, use a small
local cross-encoder (e.g., ms-marco-MiniLM) to rerank top-K. This adds
~200ms but dramatically improves relevance on hard queries.

Skip this for `latency_critical=true` queries.

### Implementation plan

**New file**: `ov_mcp/core/retrieval.py` — single module with:

```python
def hybrid_search(query, *, top_k=10, weights=None, mmr_lambda=0.7,
                 use_cross_encoder=False, latency_critical=False) -> list[dict]

def mmr_rerank(candidates, *, lambda_=0.7, top_k=10) -> list[dict]

def rrf_fuse(*ranked_lists, weights=None, k=60) -> list[tuple[str, float]]

def entity_overlap(query_entities, memory_entities) -> float

def recency_boost(created_at, *, half_life_days=180) -> float

def normalize_scores(scores: list[float]) -> list[float]  # min-max
```

### Why this is "state of the art"

- Hybrid BM25 + dense is the universal winning pattern (Elasticsearch,
  Vespa, Pinecone, Cohere all use it)
- RRF is the standard fusion method (Cormack et al. 2009)
- MMR (Carbonell & Goldstein 1998) is the standard diversity method
- Cross-encoder reranking is what production systems use for "best" results

Combined, this matches what Pinecone/Cohere/Vespa ship as "premium" tier.

---

## 2. LLM Integration Improvements

### Current state

- LFM2.5 1.2B loaded on first call: 600ms cold start
- Every memory_save triggers entity extraction (LLM call, ~600ms)
- Every memory_save triggers auto-classification (LLM call, ~200ms)
- No batching, no caching

### v4.0 improvements

**a) LLM warm cache (preload at MCP server startup)**
- Modify `llm.py` to optionally preload model on import
- Wire into `_init_db` or `DashboardServer.start` so the model is in memory
  before the first user request
- Eliminates 600ms cold start on every fresh process

**b) Content-hash LLM cache**
- Hash the (content + category + prompt_version) → cache LLM response
- Skip LLM call if cache hit (1ms vs 600ms)
- TTL: forever (deterministic for the same content)
- Storage: SQLite table `llm_cache` (uri, content_hash, model, output, created_at)

**c) Batched entity extraction**
- When `memory_save` is called multiple times in rapid succession
  (agent saving a batch), batch the LLM calls
- Use asyncio.gather to fire them concurrently against a single
  loaded model instance
- Reduces 5 saves × 600ms = 3000ms → 1 batch call × 800ms

**d) Structured output enforcement**
- LFM2.5 supports constrained JSON decoding via `response_format={"type":"json_schema",...}`
- Force entity extraction output to be valid JSON
- Eliminates regex parsing failures (~5% of outputs are malformed today)

**e) Adaptive LLM usage**
- Only call LLM entity extraction when content is > 100 chars AND
  category is in (insight, gotcha, decision, error, fact, lesson)
- Skip for trivial categories (log, debug, observation) — heuristic entity
  extraction is fine
- ~30% fewer LLM calls on typical workload

### Implementation plan

- `ov_mcp/core/llm.py`: add `warm_up()` function, structured output helper
- `ov_mcp/systems/entities.py`: integrate LLM cache + structured output
- `ov_mcp/systems/memories.py`: cache check before LLM call
- New table `llm_cache` (migration v25)

---

## 3. Context Optimization

### Current state

- `memory_search` returns items with content truncated to 200 chars
- No token budgeting per call
- `skill_list` returns metadata only (already good)
- `skill_view` returns full content (correct)

### v4.0 improvements

**a) Token-aware search results**
- Add `max_tokens` param to `memory_search` (default 4000)
- Use tiktoken or simple heuristic (chars/4) to truncate
- Per-result: ~200 char excerpt + 1-2 sentence summary
- Top-N items fit within `max_tokens` budget

**b) Index-first navigation promotion**
- Update `agent-memory-skill/SKILL.md` to recommend:
  1. `system_index_view()` first (orientation, ~2KB)
  2. `memory_search(q)` for specific retrieval (~30ms)
  3. `memory_view(uri)` for full content (only for top-3-5 hits)
  4. NEVER `memory_list()` to browse everything (token waste)

**c) Result deduplication**
- If 3 results are all variations of "MLX is thread-affine", return 1
- Use simhash or embedding distance for near-dup detection
- Show dedup count: "3 near-duplicates collapsed into 1 result"

**d) Compact response format**
- Default `format='compact'` — uri + title + excerpt + relevance score
- Optional `format='full'` — includes content + tags + sources
- Saves ~60% tokens vs current always-full response

### Implementation plan

- `ov_mcp/systems/memories.py:search()` — add `max_tokens`, `format` params
- `ov_mcp/systems/memories.py:result_dedup()` — near-dup collapse
- New format helper in `ov_mcp/shapes.py` for compact format

---

## 4. OpenCode Harness Updates

### Files to update

1. `~/.config/opencode/AGENTS.md` — global agent rules
2. `~/.agentic-engineering/AGENTS.md` — project rules
3. `~/.config/opencode/opencode.json` — MCP config, tool preferences
4. `~/.agentic-engineering/skills/agent-memory-skill/SKILL.md` — update with v4.0

### Key changes

**AGENTS.md**: explicit "use agent-memory first" directive:
- Before searching the filesystem → recall from agent-memory
- After learning anything useful → memory_save
- When working on a procedure → check skill_view first
- Session start → system_index_view (orientation)

**opencode.json**: 
- Preload agent-memory MCP at startup (already configured)
- Add warm cache: preheat LFM2.5 model on opencode start

**agent-memory-skill**: document v4.0 search engine:
- Hybrid retrieval (BM25 + dense)
- RRF fusion
- MMR diversity
- Token-aware results
- LLM cache
- "Use index-first navigation, not list-first"

---

## 5. Tests + Verification

### New tests

`ov_mcp/core/test_v4_search.py`:
- test_bm25_score_basic
- test_cosine_score_basic
- test_rrf_fusion_favors_both_signals
- test_mmr_diversity_no_near_duplicates
- test_hybrid_search_balances_bm25_and_dense
- test_entity_overlap_scoring
- test_recency_boost
- test_normalize_scores
- test_compact_format_saves_tokens

`ov_mcp/core/test_v4_llm.py`:
- test_llm_cache_hit_skips_call
- test_llm_cache_miss_stores_result
- test_structured_output_validates_json
- test_warm_up_loads_model_once

### Performance benchmarks

- Measure p50, p95, p99 latency for `memory_search` on 1K memories
- Measure LLM cache hit rate after 100 saves
- Measure token reduction with compact format

### Smoke test

End-to-end:
1. Save 50 memories across multiple categories
2. Query "MLX" — verify top result has both BM25 match AND dense match
3. Query with vague phrasing — verify HYDE/query-expansion kicks in
4. Save the same memory twice — verify second call is cache hit
5. Run hybrid search — verify results have diversity (not 5 near-duplicates)

---

## 6. Implementation Order

Day 1: retrieval.py core (RRF, MMR, hybrid scoring)
Day 2: integrate hybrid into memory_search; LLM cache + structured output
Day 3: token-aware results, compact format, OpenCode harness updates
Day 4: tests, benchmarks, smoke tests
Day 5: docs (v4.0 release notes, is-this-best-mcp.md update)

## 7. Risk + Mitigations

- **Risk**: MMR changes result ordering, might surprise users
  → **Mitigation**: `mmr_lambda=0.7` favors relevance, only mild diversity penalty
- **Risk**: Content-hash cache could store wrong output if model behavior changes
  → **Mitigation**: Include model name + prompt version in cache key
- **Risk**: HYDE/expansion adds latency
  → **Mitigation**: Opt-in only, off by default for `latency_critical=true`
- **Risk**: Cross-encoder reranking model not installed
  → **Mitigation**: Graceful skip, log warning, document install instructions

## 8. Acceptance Criteria

- p95 latency for `memory_search` < 50ms on 1K memories
- Top-1 result is "obviously relevant" on test queries (manual eval)
- LLM cache hit rate > 50% after a session with repeated saves
- Token reduction: compact format ≤ 50% of full format for same query
- 100% of existing tests still pass (no regressions)
- All new tests pass