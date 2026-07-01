"""agent-memory benchmark — measure latency, token cost, format, dedup.

Run from /Users/saqlain/.agentic-engineering/ov-mcp:
    python -m ov_mcp.bench

Reports:
- recall_latency_ms: mean / p95 across N queries
- tokens_per_recall: mean chars/recall response
- format_consistency: % of recalls returning markdown
- dedup_ratio: how often session dedup prevents re-injection
- distinct_entities_in_topN: diversity measure for top results

Compares runs by saving a JSON snapshot to /tmp/agent_memory_bench_<ts>.json.
Prints diff vs previous run.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")

# Force reimport
for k in list(sys.modules):
    if "ov_mcp" in k or "memory_backend" in k:
        del sys.modules[k]

import memory_backend as mb
from ov_mcp.format import format_recall, render
from ov_mcp.format.session import get_or_create_session, drop_session
from ov_mcp.format.budget import estimate_tokens
from ov_mcp.core.db import conn


# Quranic + code + general test queries — chosen to span domains
TEST_QUERIES = [
    # Quranic (will improve as we import sessions)
    ("quranic root analysis", "quran"),
    ("mercy in quran", "quran"),
    ("root r-h-m", "quran"),
    ("surah 2 verse 183", "quran"),
    ("root b-k-r", "quran"),
    ("ayah meaning", "quran"),
    # Code / system
    ("schema migration", "code"),
    ("agent-memory architecture", "code"),
    ("MCP tool format", "code"),
    ("retrieval augmented", "code"),
    # General
    ("memory recall precision", "general"),
    ("compaction injection", "general"),
    ("vector search HNSW", "general"),
    # Null/edge cases
    ("unfindable xyzzy query", "edge"),
    ("", "edge"),
]


# Quranic-specific queries — uses root names that actually exist in the corpus
# (verified by querying tags). Meant to exercise the entity-aware boost path.
# Each query has a specific Quranic root/surah/ayah that should be detected and
# used to surface tagged content higher in the ranking.
QURANIC_QUERIES = [
    ("root nhr", "quran:root"),  # river/forbid — exists
    ("root amn", "quran:root"),  # safety/faith — exists
    ("root alh", "quran:root"),  # god/divine — exists
    ("root rbb", "quran:root"),  # lord — exists
    ("root bny", "quran:root"),  # to build/son — exists
    ("root kfr", "quran:root"),  # disbelief — exists
    ("root qwl", "quran:root"),  # speech — exists
    ("root kwn", "quran:root"),  # being — exists
    ("quran root analysis nhr", "quran:root"),
    ("semantic analysis of root nhr", "quran:root"),
]


# Cross-domain benchmark — replaces domain-specific tests. Spans 5 domains
# so a single corpus's strong signal doesn't skew the whole picture. The
# same boost mechanism is exercised across all domains; per-domain
# metrics are reported separately.
#
# Total: 50 queries × 2 modes (memories, hybrid) = 100 measurements.
#
# Domains:
#   quran    — Quranic root/surah/ayah queries (10)
#   code     — Code module/function/file queries (10)
#   project  — Project ops (opencode import, AGENTS.md, project_tag) (10)
#   user     — User preferences / project-ops (10)
#   edge     — Unfindable, empty, very long, mixed (10)
CROSS_DOMAIN_QUERIES = [
    # ── Quranic (10) ─────────────────────────────────────────────
    ("root nhr", "quran"),  # exists in corpus
    ("root amn", "quran"),  # safety/faith
    ("root alh", "quran"),  # god/divine
    ("root rbb", "quran"),  # lord
    ("root bny", "quran"),  # to build/son
    ("root kfr", "quran"),  # disbelief
    ("root qwl", "quran"),  # speech
    ("root kwn", "quran"),  # being
    ("surah 2 verse 183", "quran"),  # surah + ayah
    ("ayah 2:183", "quran"),  # multi-group
    # ── Code (10) ────────────────────────────────────────────────
    ("module ov_mcp/memories.py", "code"),
    ("function search_memories", "code"),
    ("file ov_mcp/systems/cross_search.py", "code"),
    ("module ov_mcp.format", "code"),
    ("method save_memory", "code"),
    ("library ov_mcp.core", "code"),
    ("package agent_memory", "code"),
    ("module agents-md", "code"),
    ("function format_recall", "code"),
    ("file tag_schema.py", "code"),
    # ── Project ops (10) ─────────────────────────────────────────
    ("opencode import workflow", "project"),
    ("AGENTS.md rules", "project"),
    ("data pipeline design", "project"),
    ("schema migration", "project"),
    ("agent-memory architecture", "project"),
    ("MCP tool format", "project"),
    ("retrieval augmented", "project"),
    ("project_tag calculation", "project"),
    ("memory recall precision", "project"),
    ("compaction injection", "project"),
    # ── User / general (10) ──────────────────────────────────────
    ("how do I save a memory", "user"),
    ("what is the user tag", "user"),
    ("tag schema validation", "user"),
    ("memory deduplication", "user"),
    ("vector search HNSW", "user"),
    ("confidence weighting", "user"),
    ("session-based recall", "user"),
    ("cooccurrence graph", "user"),
    ("entity-aware boost", "user"),
    ("cross-system RRF", "user"),
    # ── Edge cases (10) ──────────────────────────────────────────
    ("unfindable xyzzy query", "edge"),
    ("", "edge"),
    ("5G", "edge"),  # looks like ayah, not
    ("2025:01", "edge"),  # looks like ayah, not
    ("surah 200", "edge"),  # out of range
    ("ayah 99:999", "edge"),  # out of range
    ("root", "edge"),  # no value
    ("quran root analysis", "edge"),  # should NOT match "analy"
    ("this is just a long sentence with no entities to extract at all really", "edge"),
    (".", "edge"),  # punctuation only
]


def run_benchmark(
    label: str = "current",
    queries: list | None = None,
    scope: str | None = "project",
) -> dict:
    """Run the benchmark suite, return aggregate stats.

    queries: optional override for the query set. Defaults to TEST_QUERIES.
    Pass QURANIC_QUERIES to focus on the corpus's actual domain coverage.

    scope: project filter. Default "project" filters to current project tag;
    pass None to search all projects (use this when testing cross-project
    content like opencode imports that carry a different project tag).
    """
    drop_session("bench-session")
    query_set = queries if queries is not None else TEST_QUERIES

    latencies_ms: list[float] = []
    token_counts: list[int] = []
    format_counts: dict[str, int] = {"markdown": 0, "json": 0, "empty": 0}
    per_query_log: list[dict] = []
    entity_boost_hits: list[int] = []
    distinct_entities_per_call: list[int] = []
    dedup_events: list[bool] = []
    empty_hits = 0
    total_hits = 0

    for query, domain in query_set:
        if not query:
            continue
        for mode in ("memories", "hybrid"):
            # Per-query session: each query gets a fresh dedup context so
            # `empty_hits` measures real coverage, not session-dedup bleed.
            session_id = f"bench-{mode}-{abs(hash((query, mode)))}"
            drop_session(session_id)
            t0 = time.perf_counter()
            try:
                res = mb.search_recall(query, limit=10, mode=mode, scope=scope)
            except Exception as e:
                print(f"  ERROR for {query!r}/{mode}: {e}")
                continue
            elapsed = (time.perf_counter() - t0) * 1000
            latencies_ms.append(elapsed)

            # Format via markdown path — convert dicts to Records
            from dataclasses import replace
            from ov_mcp.format.record import from_memory_row

            records = []
            for i, item in enumerate(res.get("combined", []), 1):
                rec = from_memory_row(dict(item))
                rec = replace(
                    rec,
                    rank=i,
                    total=len(res.get("combined", [])),
                    score=item.get("rrf_score") or item.get("score"),
                    provenance=f"rrf(k={res.get('rrf_k')})",
                )
                records.append(rec)
            fmt_result = format_recall(
                records,
                query=query,
                session_id=session_id,
                tier="t2_recall",
                format="markdown",
            )
            content = fmt_result.get("content", "")
            token_counts.append(fmt_result.get("tokens_used", 0))

            if not content:
                format_counts["empty"] += 1
            elif content.startswith("# memory_recall"):
                format_counts["markdown"] += 1
            else:
                format_counts["json"] += 1

            # Count distinct entities in top results (use parsed records)
            ents = set()
            for rec in records:
                for t in rec.tags:
                    if t.startswith("quran:") or t.startswith("code:"):
                        ents.add(t)
            distinct_entities_per_call.append(len(ents))

            # Dedup: did this query get deduped?
            dedup_events.append(fmt_result.get("session_deduped_count", 0) > 0)

            # Hit accounting
            total_hits += len(res.get("combined", []))
            # Count entity-boosted results (entity-aware Phase 2.4)
            boosted = sum(1 for r in res.get("combined", []) if r.get("entity_boosted"))
            entity_boost_hits.append(boosted)
            is_empty = not fmt_result.get("content")
            if is_empty:
                empty_hits += 1
                per_query_log.append(
                    {
                        "query": query,
                        "domain": domain,
                        "mode": mode,
                        "recall_hits": len(res.get("combined", [])),
                        "records": len(records),
                        "tokens_used": fmt_result.get("tokens_used"),
                        "session_deduped": fmt_result.get("session_deduped_count"),
                    }
                )

    # Aggregate
    stats = {
        "label": label,
        "ts": time.time(),
        "n_queries": len(latencies_ms),
        "recall_latency_ms": {
            "mean": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0,
            "p50": round(statistics.median(latencies_ms), 3) if latencies_ms else 0,
            "p95": round(statistics.quantiles(latencies_ms, n=20)[18], 3)
            if len(latencies_ms) > 1
            else 0,
            "min": round(min(latencies_ms), 3) if latencies_ms else 0,
            "max": round(max(latencies_ms), 3) if latencies_ms else 0,
        },
        "tokens_per_recall": {
            "mean": round(statistics.mean(token_counts), 1) if token_counts else 0,
            "p95": round(statistics.quantiles(token_counts, n=20)[18], 1)
            if len(token_counts) > 1
            else 0,
            "max": max(token_counts) if token_counts else 0,
        },
        "format_share": {
            k: round(100 * v / max(1, sum(format_counts.values())), 1)
            for k, v in format_counts.items()
        },
        "distinct_entities_per_call": {
            "mean": round(statistics.mean(distinct_entities_per_call), 2)
            if distinct_entities_per_call
            else 0,
            "max": max(distinct_entities_per_call) if distinct_entities_per_call else 0,
        },
        "dedup_events": sum(1 for e in dedup_events if e),
        "empty_hits": empty_hits,
        "empty_query_log": per_query_log,
        "entity_boost_total": sum(entity_boost_hits),
        "entity_boost_mean": round(
            sum(entity_boost_hits) / max(1, len(entity_boost_hits)), 2
        ),
        "total_hits": total_hits,
        "avg_hits_per_call": round(total_hits / max(1, len(latencies_ms)), 2),
        # Corpus state
        "n_memories": conn()
        .execute(
            "SELECT COUNT(*) FROM memories m "
            "LEFT JOIN memory_confidence mc ON mc.uri = m.uri "
            "WHERE COALESCE(mc.archived, 0) = 0"
        )
        .fetchone()[0],
        "n_cooccurrence": conn()
        .execute("SELECT COUNT(*) FROM cooccurrence")
        .fetchone()[0],
    }

    return stats


def print_stats(stats: dict, prev: dict | None = None) -> None:
    print(f"\n=== Benchmark: {stats['label']} ===")
    print(f"  n_queries: {stats['n_queries']}")
    print(
        f"  latency: mean={stats['recall_latency_ms']['mean']}ms p95={stats['recall_latency_ms']['p95']}ms max={stats['recall_latency_ms']['max']}ms"
    )
    print(
        f"  tokens/recall: mean={stats['tokens_per_recall']['mean']} max={stats['tokens_per_recall']['max']}"
    )
    print(f"  format: {stats['format_share']}")
    print(
        f"  distinct_entities/call: mean={stats['distinct_entities_per_call']['mean']} max={stats['distinct_entities_per_call']['max']}"
    )
    print(f"  dedup_events: {stats['dedup_events']}")
    print(f"  empty_hits: {stats['empty_hits']}/{stats['n_queries']}")
    print(f"  avg_hits/call: {stats['avg_hits_per_call']}")
    print(
        f"  entity_boost: total={stats.get('entity_boost_total', 0)} mean={stats.get('entity_boost_mean', 0)}"
    )
    print(
        f"  corpus: {stats['n_memories']} memories, {stats['n_cooccurrence']} cooc rows"
    )

    if prev:
        print(f"\n=== Diff vs {prev['label']} ===")
        for key in [
            "recall_latency_ms",
            "tokens_per_recall",
            "distinct_entities_per_call",
        ]:
            old = prev[key]["mean"]
            new = stats[key]["mean"]
            if old:
                delta = round(100 * (new - old) / old, 1)
                print(f"  {key} mean: {old} → {new} ({delta:+}%)")
        for key in ["empty_hits", "dedup_events"]:
            old = prev[key]
            new = stats[key]
            print(f"  {key}: {old} → {new}")
        for key in ["n_memories", "n_cooccurrence"]:
            print(f"  {key}: {prev[key]} → {stats[key]} ({stats[key] - prev[key]:+})")


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "current"
    stats = run_benchmark(label=label)

    # Save snapshot
    out_path = Path(f"/tmp/agent_memory_bench_{int(time.time())}.json")
    out_path.write_text(json.dumps(stats, indent=2))

    # Find most recent previous snapshot for diff
    snapshots = sorted(Path("/tmp").glob("agent_memory_bench_*.json"))
    prev = None
    if len(snapshots) > 1:
        prev_path = snapshots[-2]
        prev = json.loads(prev_path.read_text())

    print_stats(stats, prev)
    print(f"\nSnapshot saved: {out_path}")
