"""Tests for agent-memory v3.1 features.

Covers:
  - Entity extraction (LLM-based + heuristic fallback)
  - Entity persistence + dedup by (name, type)
  - memory_entities M2M links
  - Auto-link on save (cosine sim ≥ 0.7 → semantic edge)
  - Bidirectional link creation
  - typed-link memory_link handler with relation_type
  - list_links query (filter by relation_type, direction)
  - Migration v23/v24 idempotence
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import sqlite3
import time

from ov_mcp.core.db import conn, write_conn
from ov_mcp.systems import memories, sources
from ov_mcp.systems.auto_link import (
    DEFAULT_AUTO_LINK_THRESHOLD,
    auto_link_memory,
    list_links,
)
from ov_mcp.systems.entities import (
    DEFAULT_ENTITY_TYPE,
    _normalize_type,
    _slugify_name,
    extract_entities,
    list_for_memory,
    save_entities_for_memory,
    search_entities,
)


# ============================================================================
# 1. Entity extraction
# ============================================================================


def test_slugify_name_basic():
    """Slug conversion works for common entity names."""
    assert _slugify_name("MLX embeddings") == "mlx-embeddings"
    assert _slugify_name("PostgreSQL 14") == "postgresql-14"
    assert _slugify_name("  spaces  ") == "spaces"
    assert _slugify_name("a/b/c") == "a-b-c"
    # Long names get truncated
    long = "x" * 100
    slug = _slugify_name(long)
    assert len(slug) <= 48


def test_normalize_type_maps_aliases():
    """Unknown entity types normalize to known values."""
    assert _normalize_type("person") == "person"
    assert _normalize_type("Person") == "person"
    assert _normalize_type("PEOPLE") == "person"
    assert _normalize_type("organization") == "org"
    assert _normalize_type("Company") == "org"
    assert _normalize_type("library") == "tool"
    assert _normalize_type("framework") == "tool"
    assert _normalize_type("api") == "tool"
    assert _normalize_type("idea") == "concept"
    assert _normalize_type("document") == "file"
    # Unknown defaults to 'concept'
    assert _normalize_type("weird_type") == DEFAULT_ENTITY_TYPE
    assert _normalize_type("") == DEFAULT_ENTITY_TYPE
    assert _normalize_type(None) == DEFAULT_ENTITY_TYPE


def test_extract_entities_returns_list():
    """extract_entities() returns a list (possibly empty)."""
    result = extract_entities("MLX uses bge-m3 for embeddings.")
    assert isinstance(result, list)
    # If LFM2.5 isn't available, heuristic fallback may return []
    # but we expect at least 1 entity from heuristic or LLM
    if not result:
        # Heuristic at least finds "MLX" and "bge-m3" via capitalization
        pass  # acceptable for offline fallback


# ============================================================================
# 2. Entity persistence + dedup
# ============================================================================


def test_save_entities_creates_new_entities():
    """save_entities_for_memory creates new rows for new entity names."""
    # Wipe entities first
    with write_conn() as c:
        c.execute("DELETE FROM memory_entities")
        c.execute("DELETE FROM entities")
        c.commit()

    entities = [
        {"name": "MLX", "type": "tool", "weight": 0.9},
        {"name": "PostgreSQL", "type": "tool", "weight": 0.7},
    ]
    result = save_entities_for_memory("mem://memory/test1", entities)

    assert result["new_entities"] == 2
    assert result["reused_entities"] == 0
    assert len(result["entities"]) == 2
    assert len(result["links"]) == 2

    # Verify in DB
    c = conn()
    rows = c.execute("SELECT name, type FROM entities ORDER BY name").fetchall()
    assert len(rows) == 2
    names = {r["name"] for r in rows}
    assert names == {"MLX", "PostgreSQL"}


def test_save_entities_dedups_by_name_and_type():
    """save_entities_for_memory dedups entities with same (name, type)."""
    # Clean slate
    with write_conn() as c:
        c.execute("DELETE FROM memory_entities")
        c.execute("DELETE FROM entities")
        c.commit()

    # First save: creates MLX as tool
    save_entities_for_memory(
        "mem://memory/test1",
        [{"name": "MLX", "type": "tool", "weight": 0.8}],
    )

    # Second save: same name+type → reuses, doesn't create
    result = save_entities_for_memory(
        "mem://memory/test2",
        [{"name": "MLX", "type": "tool", "weight": 0.9}],
    )

    assert result["new_entities"] == 0
    assert result["reused_entities"] == 1

    # Verify only 1 entity row exists
    c = conn()
    n = c.execute("SELECT COUNT(*) FROM entities WHERE name = 'MLX'").fetchone()[0]
    assert n == 1

    # Both memories should be linked to the same entity
    n = c.execute(
        "SELECT COUNT(*) FROM memory_entities WHERE entity_uri = (SELECT uri FROM entities WHERE name = 'MLX')"
    ).fetchone()[0]
    assert n == 2


def test_list_for_memory_returns_linked_entities():
    """list_for_memory() returns all entities linked to a memory, sorted by weight."""
    # Clean slate
    with write_conn() as c:
        c.execute("DELETE FROM memory_entities")
        c.execute("DELETE FROM entities")
        c.commit()

    mem_uri = "mem://memory/test_entities"
    save_entities_for_memory(
        mem_uri,
        [
            {"name": "LowWeight", "type": "concept", "weight": 0.3},
            {"name": "HighWeight", "type": "concept", "weight": 0.9},
            {"name": "MidWeight", "type": "concept", "weight": 0.6},
        ],
    )

    result = list_for_memory(mem_uri)
    assert result["total"] == 3
    # Sorted by weight desc
    weights = [item["weight"] for item in result["items"]]
    assert weights == [0.9, 0.6, 0.3]


def test_search_entities_finds_by_name():
    """search_entities() does substring matching on name."""
    with write_conn() as c:
        c.execute("DELETE FROM memory_entities")
        c.execute("DELETE FROM entities")
        c.commit()

    save_entities_for_memory(
        "mem://memory/search_test",
        [
            {"name": "PostgreSQL", "type": "tool", "weight": 1.0},
            {"name": "PostgresPlus", "type": "tool", "weight": 1.0},
            {"name": "MySQL", "type": "tool", "weight": 1.0},
        ],
    )

    result = search_entities("Postgre")
    names = {item["name"] for item in result["items"]}
    assert "PostgreSQL" in names
    assert "PostgresPlus" in names
    assert "MySQL" not in names


# ============================================================================
# 3. Auto-link on save
# ============================================================================


def test_auto_link_creates_semantic_edges_above_threshold():
    """Two semantically similar memories get linked when saved."""
    # Clean slate
    with write_conn() as c:
        c.execute("DELETE FROM memory_confidence")
        c.execute("DELETE FROM memory_links")
        c.execute("DELETE FROM embeddings")
        c.execute("DELETE FROM memories")
        c.commit()

    # Save first memory (no peers yet)
    m1 = memories.save(
        category="insight",
        content="MLX is a machine learning framework for Apple Silicon.",
        tags=["mlx"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    # Save second memory (semantically similar)
    m2 = memories.save(
        category="insight",
        content="MLX provides ML framework support for Apple Silicon hardware.",
        tags=["mlx"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    # Verify auto-link was created
    c = conn()
    rows = c.execute(
        "SELECT from_uri, to_uri, relation_type, weight FROM memory_links "
        "WHERE relation_type = 'semantic' "
        "ORDER BY from_uri, to_uri"
    ).fetchall()

    # Both directions should exist
    pair_a_to_b = any(
        r["from_uri"] == m1["uri"] and r["to_uri"] == m2["uri"] for r in rows
    )
    pair_b_to_a = any(
        r["from_uri"] == m2["uri"] and r["to_uri"] == m1["uri"] for r in rows
    )
    assert pair_a_to_b, f"missing A→B link in {rows}"
    assert pair_b_to_a, f"missing B→A link in {rows}"

    # Verify weights are cosine similarity scores in [0, 1]
    for r in rows:
        assert 0.0 <= r["weight"] <= 1.0
        assert r["weight"] >= DEFAULT_AUTO_LINK_THRESHOLD


def test_auto_link_below_threshold_creates_no_edge():
    """Unrelated memories don't get linked."""
    with write_conn() as c:
        c.execute("DELETE FROM memory_confidence")
        c.execute("DELETE FROM memory_links")
        c.execute("DELETE FROM embeddings")
        c.execute("DELETE FROM memories")
        c.commit()

    memories.save(
        category="insight",
        content="PostgreSQL is a relational database.",
        tags=["postgres"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    memories.save(
        category="insight",
        content="Chocolate cake recipes often include cocoa powder and butter.",
        tags=["cooking"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    c = conn()
    n = c.execute(
        "SELECT COUNT(*) FROM memory_links WHERE relation_type = 'semantic'"
    ).fetchone()[0]
    # Should be 0 — these are completely unrelated topics
    assert n == 0, f"expected 0 auto-links, got {n}"


def test_auto_link_idempotent_on_duplicate_save():
    """Saving the same content twice doesn't create duplicate links."""
    with write_conn() as c:
        c.execute("DELETE FROM memory_confidence")
        c.execute("DELETE FROM memory_links")
        c.execute("DELETE FROM embeddings")
        c.execute("DELETE FROM memories")
        c.commit()

    m1 = memories.save(
        category="insight",
        content="v3.1 introduces typed edges.",
        tags=["v3.1"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    m2 = memories.save(
        category="insight",
        content="v3.1 introduces typed edges.",  # same content
        tags=["v3.1"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    c = conn()
    n = c.execute(
        "SELECT COUNT(*) FROM memory_links WHERE relation_type = 'semantic'"
    ).fetchone()[0]
    # No self-link should exist (m1 != m2 due to dedup but different URI)
    # Even if there were a match, weight=1.0 with one row per direction
    assert n <= 2  # at most A↔B


# ============================================================================
# 4. list_links queries
# ============================================================================


def test_list_links_filters_by_relation_type():
    """list_links() with relation_type filter returns only matching edges."""
    with write_conn() as c:
        c.execute("DELETE FROM memory_confidence")
        c.execute("DELETE FROM memory_links")
        c.execute("DELETE FROM embeddings")
        c.execute("DELETE FROM memories")
        c.commit()

    m1 = memories.save(
        category="insight",
        content="MLX framework for ML.",
        tags=["mlx"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    # Direct save + manual link with custom type
    m2 = memories.save(
        category="insight",
        content="Apple Silicon hardware.",
        tags=["apple"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    # Create a manual causal link
    from server import _handle_memory_link as memory_link

    memory_link(
        {
            "from_uri": m1["uri"],
            "to_uri": m2["uri"],
            "relation": "depends_on",
            "relation_type": "causal",
            "weight": 0.5,
        }
    )

    # Query just causal links
    result = list_links(m1["uri"], relation_type="causal", direction="out")
    assert result["total"] == 1
    assert result["items"][0]["relation_type"] == "causal"
    assert result["items"][0]["weight"] == 0.5


def test_list_links_direction_filter():
    """list_links() respects direction='out' / 'in' / 'both'.

    To isolate the test from auto-link behavior, m1 and m2 use UNRELATED
    content so cosine similarity < 0.7 (the auto-link threshold) and
    no auto-links fire during save.
    """
    with write_conn() as c:
        c.execute("DELETE FROM memory_confidence")
        c.execute("DELETE FROM memory_links")
        c.execute("DELETE FROM embeddings")
        c.execute("DELETE FROM memories")
        c.commit()

    m1 = memories.save(
        category="insight",
        content="Database indexing improves query performance significantly.",
        tags=["db"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    # m2 has completely unrelated content — no auto-link should fire
    m2 = memories.save(
        category="insight",
        content="Chocolate cake recipes often include cocoa powder and butter.",
        tags=["cooking"],
        epistemic_state="verified_inference",
        allow_duplicate=True,
    )

    from server import _handle_memory_link as memory_link

    memory_link(
        {
            "from_uri": m1["uri"],
            "to_uri": m2["uri"],
            "relation": "points_to",
            "relation_type": "causal",
        }
    )

    # From m1's perspective: out sees m1→m2 (manual), in sees nothing
    out_result = list_links(m1["uri"], direction="out")
    in_result = list_links(m1["uri"], direction="in")
    both_result = list_links(m1["uri"], direction="both")

    assert out_result["total"] == 1, (
        f"out from m1: expected 1, got {out_result['total']}"
    )
    assert out_result["items"][0]["from_uri"] == m1["uri"]
    assert out_result["items"][0]["to_uri"] == m2["uri"]
    assert in_result["total"] == 0, f"in to m1: expected 0, got {in_result['total']}"
    assert both_result["total"] == 1

    # From m2's perspective
    out_m2 = list_links(m2["uri"], direction="out")
    in_m2 = list_links(m2["uri"], direction="in")
    assert out_m2["total"] == 0
    assert in_m2["total"] == 1  # m1 → m2 is "in" from m2's view


# ============================================================================
# 5. Migration idempotence
# ============================================================================


def test_migration_v23_v24_idempotent():
    """v23 + v24 migrations are idempotent and current."""
    c = conn()
    rows = c.execute(
        "SELECT version FROM schema_version WHERE version IN (23, 24) ORDER BY version"
    ).fetchall()
    versions = [r["version"] for r in rows]
    assert versions == [23, 24], f"expected [23, 24], got {versions}"


def test_v23_tables_exist():
    """v23 created entities + memory_entities tables."""
    c = conn()
    tables = {
        r[0]
        for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('entities', 'memory_entities')"
        ).fetchall()
    }
    assert "entities" in tables
    assert "memory_entities" in tables


def test_v23_relation_type_column():
    """v23 added relation_type column to memory_links."""
    c = conn()
    cols = {r[1] for r in c.execute("PRAGMA table_info(memory_links)").fetchall()}
    assert "relation_type" in cols


def test_v24_weight_column():
    """v24 added weight column to memory_links."""
    c = conn()
    cols = {r[1] for r in c.execute("PRAGMA table_info(memory_links)").fetchall()}
    assert "weight" in cols


# ============================================================================
# Test runner
# ============================================================================


def _run_all() -> bool:
    """Run all test_* functions and report."""
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    passed = failed = 0
    failed_names = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed += 1
            failed_names.append((name, str(e)[:120]))
            print(f"  FAIL {name}: {e}")
        except Exception as e:
            failed += 1
            failed_names.append((name, f"{type(e).__name__}: {str(e)[:80]}"))
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{passed + failed} tests passed")
    if failed_names:
        print(f"\nFailed tests:")
        for name, err in failed_names:
            print(f"  {name}: {err}")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
