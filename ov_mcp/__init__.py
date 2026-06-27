"""ov_mcp — local-first persistent memory for LLM agents.

A focused, modular rewrite of the agent-memory MCP server. Replaces the
previous monolithic 2900-line memory_backend.py with a clean package
structure:

    ov_mcp/
    ├── shapes.py        Canonical response shapes
    ├── core/            Foundational infrastructure
    │   ├── db.py        SQLite + migrations + connection pool
    │   ├── embed.py     MLX embedding worker + LRU cache
    │   └── normalize.py Category/priority/due_at/slug/validation
    ├── systems/         One file per memory system
    │   ├── memories.py  Semantic text + FTS5 + dedupe-on-write
    │   ├── skills.py    Procedural knowledge + triggers
    │   ├── bookmarks.py Indexical URLs (no embedding)
    │   ├── snippets.py  Re-usable code blocks (no embedding)
    │   ├── decisions.py Structured ADR (Context/Options/Choice/Rationale)
    │   ├── tasks.py     Persistent todos with priority/due_at
    │   └── patterns.py  Live model-written regex capture patterns
    └── obs.py           Usage telemetry + health check + opencode enrichment

Public API (re-exported from each submodule):

    from ov_mcp import save_memory, list_memories, search_memories, ...
    from ov_mcp.shapes import shape_list, shape_search
    from ov_mcp.systems import memories, skills, bookmarks, ...
"""

from ov_mcp.shapes import (
    shape_delete,
    shape_error,
    shape_get,
    shape_item,
    shape_list,
    shape_search,
)

__all__ = [
    "shape_item",
    "shape_list",
    "shape_search",
    "shape_get",
    "shape_delete",
    "shape_error",
]
