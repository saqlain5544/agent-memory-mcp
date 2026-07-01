"""agent-memory MCP server — local-first, LLM-free, sub-20ms writes.

## What this is

The JSON-RPC stdio transport that exposes the 17 tools in
`list_tools()` (line 113). Each tool is a thin wrapper over a function
in `memory_backend.py` — this file owns the MCP wire format, the
write-approval gate, and the singleton lifecycle. Nothing else.

Pattern: pure protocol adapter. No business logic, no SQL, no
embedding model. If you find yourself reaching for `sqlite3` or
`mlx_embeddings` in this file, push it down to `memory_backend.py`.

## What this is NOT

- Not a daemon manager. The mcp-warm worker (preloads the MLX model
  so the first save isn't slow) lives in `scripts/start.sh`, not here.
- Not a backup tool. Daily snapshots are a LaunchAgent; see
  `~/Library/LaunchAgents/com.agentic-engineering.memory-backup.plist`.
- Not an HTTP server. The dashboard (port 8767) is a separate process
  in `~/.agentic-engineering/dashboard/`.
- Not the singleton. Singleton enforcement (PID file + parent-death
  watchdog) is in `singleton.py`; this file just uses it via a
  context manager in `main()`.
- Not a place for new memory operations. Add to `memory_backend.py`,
  then expose here. The 17 tools here are the full surface.

## Why these design choices

| Choice | Reason |
|---|---|
| stdio JSON-RPC, not HTTP | opencode's MCP transport is stdio. HTTP would add latency and break opencode's existing client. |
| Async `call_tool` → `_call_tool_sync` via `asyncio.to_thread` | MLX and SQLite are blocking. Offloading keeps the event loop responsive. |
| `_call_tool_sync` dispatch by string match | Simple, explicit, easy to grep. The dispatch table refactor (planned) would keep this and add per-tool handler modules. |
| Write-approval gate (`WRITE_APPROVAL`) | Some users want human-in-the-loop on memory writes. Off by default; staged in the `pending` table. |
| Singleton around `main()` | Prevents the zombie accumulation observed when opencode restarts without reaping children (see `singleton.py:1-15` for context). |

## Cross-references

- Tool list: `server.py:113-373` (`list_tools`).
- Tool dispatch: `server.py:383-590` (`_call_tool_sync`).
- Backend functions: `memory_backend.py` (this file imports as `mb`).
- Singleton: `singleton.py` — used in `main()` (line ~600).
- opencode config that launches this server:
  `~/.config/opencode/opencode.json:mcp.agent-memory`.
- Plugin docs: `https://opencode.ai/docs/plugins.md` (for the broader
  plugin pattern this server follows — but as a hosted MCP server, not
  a plugin-in-process).

Performance target: <50ms per write, <20ms per read.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

# Ensure no telemetry from MLX or anything else
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

# Make memory_backend importable when server.py is run directly
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import memory_backend as mb
from ov_mcp.core.normalize import scrub_private

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent


# v4.0: Warm the LLM model at server startup so the first user request
# doesn't pay the ~600ms cold-load cost. Set AGENT_MEMORY_NO_WARM=1
# to skip this (useful in tests).
if not os.environ.get("AGENT_MEMORY_NO_WARM"):
    try:
        from ov_mcp.core.llm import warm_up

        warm_up()  # safe to call multiple times
    except Exception as e:
        # Don't crash the server if warm-up fails — fall back to lazy load
        import sys as _sys

        print(
            f"[agent-memory] warm_up failed (continuing with lazy load): {e}",
            file=_sys.stderr,
        )


# Singleton enforcement: write PID file, watch parent (opencode) for death,
# clean shutdown (WAL checkpoint + pidfile removal). Fixes the zombie-server
# problem observed when opencode restarts without reaping children.
sys.path.insert(0, str(_THIS_DIR))
from singleton import Singleton  # noqa: E402


MEMORY_CHAR_LIMIT = int(os.environ.get("MEMORY_CHAR_LIMIT", "2200"))
USER_CHAR_LIMIT = int(os.environ.get("USER_CHAR_LIMIT", "1375"))
TASK_CHAR_LIMIT = int(os.environ.get("TASK_CHAR_LIMIT", "800"))
WRITE_APPROVAL = os.environ.get("MEMORY_WRITE_APPROVAL", "false").lower() == "true"

PENDING_DB = Path(
    os.environ.get(
        "MEMORY_PENDING_DB",
        str(Path.home() / ".agentic-engineering" / "memory-pending.sqlite3"),
    )
)


def _text(payload: Any) -> list[TextContent]:
    if not isinstance(payload, str):
        payload = json.dumps(payload, indent=2, default=str)
    return [TextContent(type="text", text=payload)]


def _err(name: str, arguments: dict, e: Exception) -> list[TextContent]:
    """Format an error response with tool name + arguments for debuggability.

    Critical audit finding: callers need to know WHICH tool call failed
    and with what arguments, not just the exception type. The
    arguments are JSON-serialized and truncated to 200 chars to keep
    the response bounded.
    """
    try:
        args_str = json.dumps(arguments or {}, default=str)[:200]
    except Exception:
        args_str = repr(arguments)[:200]
    return [
        TextContent(
            type="text",
            text=f"ERROR in {name}({args_str}): [{type(e).__name__}] {e}",
        )
    ]


# ---------------------------------------------------------------------------
# Pending writes (write-approval gate)
# ---------------------------------------------------------------------------

_stage_counter = 0
_stage_lock = threading.Lock()


def _stage(
    op: str, payload: dict, target_uri: Optional[str] = None, reason: str = ""
) -> str:
    """Stage a write for later approval. Returns the pending id.

    Uses microsecond timestamp + a process-local counter + pid to avoid
    collisions when multiple writes stage in the same millisecond.
    """
    global _stage_counter
    with _stage_lock:
        _stage_counter += 1
        seq = _stage_counter
    pid = f"pend-{int(time.time() * 1_000_000)}-{os.getpid()}-{seq}"
    with mb.write_conn() as conn:
        conn.execute(
            "INSERT INTO pending (id, op, target_uri, payload, reason) "
            "VALUES (?,?,?,?,?)",
            (pid, op, target_uri, json.dumps(payload), reason),
        )
        conn.commit()
    return pid


def _approve_pending(pid: str) -> dict:
    # Critical audit fix: the pending row is now DELETED only after
    # the underlying operation succeeds. Previously it was deleted
    # first, so any write failure silently lost the staged payload.
    #
    # Bug #1 fix: use write_conn() so concurrent approved writes
    # serialize under the shared write lock instead of racing.
    with mb.write_conn() as conn:
        row = conn.execute(
            "SELECT op, target_uri, payload FROM pending WHERE id=?", (pid,)
        ).fetchone()
        if row is None:
            raise ValueError(f"no pending write with id={pid}")
        op, target_uri, payload_str = row["op"], row["target_uri"], row["payload"]
        payload = json.loads(payload_str)

        # Run the operation FIRST. If it raises, the pending row stays
        # intact and the caller can retry.
        if op == "memory_save":
            result = mb.save_memory(**payload)
        elif op == "skill_create":
            result = mb.save_skill(**payload)
        elif op == "core_memory_set":
            result = mb.set_core_memory(**payload)
        else:
            raise ValueError(f"unknown op: {op}")

        # Success — now safe to remove the pending row.
        conn.execute("DELETE FROM pending WHERE id=?", (pid,))
        conn.commit()
        return result


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------
# MCP spec compliance:
#   - name: required, identifies the server to clients
#   - version: required, semantic version, surfaced via initialize handshake
#   - instructions: optional, natural-language description of capabilities
#     surfaced to clients (and to the model) at session start
#   - website_url: optional, links to documentation
#
# Capabilities (auto-derived from registered handlers):
#   - tools: yes (list_tools + call_tool registered below)
#   - resources: no (we don't expose readable resources — all data goes
#     through tools for write access control)
#   - prompts: no (we don't expose prompt templates — model uses skill
#     files for procedural knowledge)
#   - logging: no
#   - completions: no
SERVER_NAME = "agent-memory"
SERVER_VERSION = "11.0.0"
SERVER_INSTRUCTIONS = (
    "Local-first persistent memory layer for AI agents. "
    "6 systems (memories, skills, bookmarks, snippets, decisions, tasks) "
    "backed by SQLite + FTS5 + sqlite-vec KNN + MLX embeddings (bge-m3, 1024-dim). "
    "41 tools total. No LLM calls in the data path. No HTTP between components. "
    "~5-15ms per write, ~3-30ms per hybrid read. Apple Silicon optimized (MLX). "
    "Memory preamble: at session start, run core_memory_get + task_list + "
    "memory_recall in parallel. Save on the five triggers: solved problem "
    "(insight), gotcha, user correction, 3+ tool errors (error), hard limit "
    "(blocker). Promote 2+ memories on the same procedure to a skill with "
    "description (Claude protocol). Full tool reference at "
    "https://github.com/saqlain/agent-memory (or locally at "
    "~/.agentic-engineering/ov-mcp/docs/MCP_API.md)."
)
SERVER_WEBSITE_URL = "https://github.com/saqlain/agent-memory"

app = Server(
    name=SERVER_NAME,
    version=SERVER_VERSION,
    instructions=SERVER_INSTRUCTIONS,
    website_url=SERVER_WEBSITE_URL,
)


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        # ----- core memory -----
        Tool(
            name="core_memory_get",
            description=(
                "Return the bounded Hermes-style core memory snapshot "
                "({agent_memory: str, user: str, task: str}). Always injected "
                "into context. agent_memory is capped at 2200 chars (~800 tokens); "
                "user profile at 1375 chars; active-task focus at 800 chars."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="core_memory_set",
            description=(
                "Update bounded core memory. "
                "target='memory' for agent notes (2200 char limit); "
                "target='user' for user profile (1375 char limit); "
                "target='task' for the active-task focus — what is being "
                "worked on RIGHT NOW, immediate next step, blockers "
                "(800 char limit). Distinct from the `task` system (which "
                "is persistent todos). Returns an error if the new text "
                "exceeds the cap — consolidate before retrying."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["memory", "user", "task"],
                    },
                    "text": {"type": "string"},
                },
                "required": ["target", "text"],
                "additionalProperties": False,
            },
        ),
        # ----- memory CRUD -----
        Tool(
            name="memory_save",
            description=(
                "Save a persistent memory. Categories: solution | stunner | decision | "
                "error | blocker | custom. Tags for cross-cutting topics, context for "
                "project/file scope. ~5-15ms per write (in-process SQLite + MLX embed).\n\n"
                "**Dedup behavior (default 'tag')**: when a near-duplicate is "
                "detected, the new memory IS INSERTED but tagged with "
                "`duplicate: <existing_uri>` and `needs-review`. The response "
                "includes `duplicates: [{uri, similarity}]` and a `suggested_action` "
                "for the model to call memory_view / memory_delete / "
                "memory_merge on the worse one. Other modes: "
                "`bump` (silent dedup, legacy), `refuse` (reject the save).\n\n"
                "**Scope**: 'user' (cross-project, persistent) | 'project' (default, "
                "scoped to current project) | None (global, no container tag). The "
                "scope tag is auto-derived via sha256 so recall can filter to one.\n\n"
                "**v3.0+ Epistemic state** (optional): 'fact' (requires source citation), "
                "'verified_inference' (default), 'hypothesis', 'speculation'. Use 'fact' "
                "only when you have a source — the API rejects fact saves without sources.\n\n"
                "**v3.0+ Sources** (optional list of source_uris): cite provenance documents. "
                "Required when epistemic_state='fact'."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "context": {"type": "string"},
                    "source": {"type": "string"},
                    "scope": {
                        "type": "string",
                        "enum": ["user", "project"],
                        "description": "Container scope for the auto-tag. 'user' survives across projects; 'project' is filtered per-project. None = no container tag.",
                    },
                    "on_duplicate": {
                        "type": "string",
                        "enum": ["tag", "bump", "refuse"],
                        "default": "tag",
                        "description": "How to handle near-duplicates. 'tag' = insert as dup with needs-review; 'bump' = silent dedup; 'refuse' = reject.",
                    },
                    "allow_duplicate": {
                        "type": "boolean",
                        "default": False,
                        "description": "Skip dedup check entirely.",
                    },
                    "epistemic_state": {
                        "type": "string",
                        "enum": [
                            "fact",
                            "verified_inference",
                            "hypothesis",
                            "speculation",
                        ],
                        "default": "verified_inference",
                        "description": "v3.0+ confidence level. 'fact' requires source citation (rejected otherwise).",
                    },
                    "sources": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "v3.0+ list of source URIs this memory cites. Use source_save first to create them.",
                    },
                },
                "required": ["category", "content"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_search",
            description=(
                "v4.0 hybrid search (BM25 + dense cosine + entity overlap + recency, "
                "fused via RRF, MMR-diversified). Optionally filter by category. "
                "Top N with score. Returns `intent` field for routing decisions. "
                "Pass v4=false to use legacy cosine-only. ~30-100ms for 1K memories. "
                "Supports format='compact' for ~60% token savings and max_tokens "
                "for budgeted responses."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 25,
                    },
                    "v4": {
                        "type": "boolean",
                        "default": True,
                        "description": "Use v4.0 hybrid retrieval (default true)",
                    },
                    "use_mmr": {
                        "type": "boolean",
                        "default": True,
                        "description": "Apply MMR for diversity",
                    },
                    "mmr_lambda": {
                        "type": "number",
                        "default": 0.7,
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "format": {
                        "type": "string",
                        "enum": ["full", "compact"],
                        "default": "full",
                    },
                    "max_tokens": {
                        "type": "integer",
                        "description": "Cap total response tokens",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_recall",
            description=(
                "Broad cross-scope recall. COMPACT BY DEFAULT — returns "
                "title + summary + uri + tags[:5] only, not full content. "
                "Saves ~90% token cost. For full content of a specific "
                "result, call memory_record_get(uri). Pass compact=False for "
                "verbose (full content). Searches memories + skills + "
                "bookmarks + snippets + decisions. Returns `intent` field "
                "(keyword|semantic|question|entity) for adaptive routing. "
                "~3-10ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 8,
                        "minimum": 1,
                        "maximum": 25,
                    },
                    "scope": {"type": "string", "enum": ["project", "user"]},
                    "mode": {
                        "type": "string",
                        "enum": ["memories", "hybrid"],
                        "default": "hybrid",
                    },
                    "compact": {
                        "type": "boolean",
                        "default": True,
                        "description": "True (default) = title+summary+uri+tags only. False = full content.",
                    },
                    "tier": {
                        "type": "string",
                        "enum": ["t1_always", "t2_recall", "t3_deep"],
                        "default": "t2_recall",
                    },
                    "session_id": {"type": "string"},
                    "rewrite": {"type": "boolean", "default": False},
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "json"],
                        "default": "markdown",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_list",
            description=(
                "List recent memories from SQLite. Fast (no vector search). "
                "Optionally filter by category."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_delete",
            description="Soft-delete a memory by URI (sets archived=1).",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_delete_bulk",
            description="Soft-delete multiple memories in one transaction. Returns {succeeded, failed, total}; failed entries include uri + reason.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uris": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of memory URIs to archive",
                    },
                },
                "required": ["uris"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_link",
            description=(
                "Note a typed relation between two memories. v3.1: accepts "
                "relation_type (temporal|entity|causal|semantic) for typed-graph "
                "queries (MAGMA-style). The free-text relation field stays for "
                "backwards compat."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "from_uri": {"type": "string"},
                    "to_uri": {"type": "string"},
                    "relation": {"type": "string", "default": "related"},
                    "relation_type": {
                        "type": "string",
                        "enum": ["temporal", "entity", "causal", "semantic"],
                    },
                    "weight": {
                        "type": "number",
                        "default": 1.0,
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "required": ["from_uri", "to_uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_links",
            description=(
                "List typed links involving a memory. v3.1. Returns the typed "
                "edges (relation_type: temporal|entity|causal|semantic, weight) "
                "in either out, in, or both directions."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "memory_uri": {"type": "string"},
                    "relation_type": {
                        "type": "string",
                        "enum": ["temporal", "entity", "causal", "semantic"],
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["out", "in", "both"],
                        "default": "both",
                    },
                    "limit": {"type": "integer", "default": 50},
                },
                "required": ["memory_uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="entity_for_memory",
            description=(
                "List entities (people/orgs/concepts/tools/files) linked to a "
                "memory. v3.1. Extracted automatically on memory_save via LFM2.5."
            ),
            inputSchema={
                "type": "object",
                "properties": {"memory_uri": {"type": "string"}},
                "required": ["memory_uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="entity_memories",
            description=(
                "List memories that mention a given entity. v3.1. Returns up "
                "to `limit` memories ordered by entity weight desc."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "entity_uri": {"type": "string"},
                    "limit": {"type": "integer", "default": 50},
                },
                "required": ["entity_uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="entity_search",
            description=(
                "Search entities by name (substring match). v3.1. Returns "
                "entity URI + name + type + memory_count."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 20},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_find_duplicates",
            description=(
                "Find near-duplicate memories by pairwise cosine similarity "
                "(threshold 0.5..0.99, default 0.85). ~10-50ms for hundreds of memories."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "number",
                        "default": 0.85,
                        "minimum": 0.5,
                        "maximum": 0.99,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_merge",
            description=(
                "Mark `duplicate_uri` as a duplicate of `canonical_uri`. Bumps "
                "canonical's confidence, archives the duplicate."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "canonical_uri": {"type": "string"},
                    "duplicate_uri": {"type": "string"},
                },
                "required": ["canonical_uri", "duplicate_uri"],
                "additionalProperties": False,
            },
        ),
        # ----- skills -----
        Tool(
            name="skill_list",
            description=(
                "List all skills (progressive disclosure L0). Returns names + "
                "triggers + URIs. ~1ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="skill_view",
            description="Load full SKILL.md content by name.",
            inputSchema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="skill_create",
            description=("Create a new skill with full content + triggers. ~5ms."),
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "content": {"type": "string"},
                    "description": {
                        "type": "string",
                        "description": "Claude protocol: what + when to use",
                    },
                    "triggers": {"type": "array", "items": {"type": "string"}},
                    "source": {"type": "string"},
                },
                "required": ["name", "content"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="skill_delete",
            description="Delete a skill by name (hard delete).",
            inputSchema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        ),
        # ----- pending writes (write-approval gate) -----
        Tool(
            name="memory_pending",
            description=(
                "List staged writes awaiting approval (only used when MEMORY_WRITE_APPROVAL=true)."
            ),
            inputSchema={
                "type": "object",
                "properties": {"op": {"type": "string"}},
                "additionalProperties": False,
            },
        ),
        # ----- health / observability -----
        Tool(
            name="memory_health",
            description=(
                "Operational health check: DB reachable, embedding worker ready, "
                "schema version current, WAL/DB sizes, counts, last-24h usage, "
                "LLM model status (calls, latency, success rate, model ID). ~5ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_usage_stats",
            description=(
                "Aggregate tool_usage (LLM-call telemetry): per-tool call counts, "
                "latency percentiles (p50/p95/p99), success rate, recent rows. "
                "Args: since_ts (epoch s or ms; default now-24h), tool (filter), "
                "limit (default 25; max 200), enrich (best-effort join with opencode.db "
                "to attach model + agent + session_title per parent_pid). ~3-10ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "since_ts": {"type": ["number", "null"]},
                    "tool": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 25,
                        "minimum": 1,
                        "maximum": 200,
                    },
                    "enrich": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
        ),
        # ----- dashboard -----
        Tool(
            name="memory_dashboard_open",
            description=(
                "Open the Agent-Memory web dashboard in the default browser. "
                "Starts the dashboard server on port 7861 if not already running. "
                "The dashboard shows real-time stats, all memories, skills, "
                "bookmarks, snippets, decisions, tasks, settings, and LLM health. "
                "Use memory_dashboard_status to check if it's running."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_dashboard_status",
            description=(
                "Check if the Agent-Memory web dashboard is running. "
                "Returns {running, port, url, uptime}. Start it with "
                "memory_dashboard_open or `agent-memory dashboard` from CLI."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        # ----- bookmarks (memory system #2) -----
        Tool(
            name="bookmark_save",
            description=(
                "Save a URL bookmark (idempotent on URL — re-saving updates title/description/tags). "
                "Required: url (http/https), title. Optional: description, tags, source. "
                "Bookmarks are a separate memory system from `memory_save` — they're indexical "
                "(URL + title + tags), not semantic (no embedding). Use for external references "
                "you want to find later by URL or tag. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http:// or https:// URL"},
                    "title": {"type": "string"},
                    "description": {"type": "string", "default": ""},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "source": {"type": "string"},
                },
                "required": ["url", "title"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="bookmark_list",
            description=("List recent bookmarks (optionally filtered by tag). ~2ms."),
            inputSchema={
                "type": "object",
                "properties": {
                    "tag": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="bookmark_search",
            description=(
                "Text search over bookmark url+title+description+tags (LIKE-based, no embedding). "
                "~3ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 25,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="bookmark_delete",
            description="Soft-delete a bookmark by URI (sets archived=1).",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        # ----- snippets (memory system #3) -----
        Tool(
            name="snippet_save",
            description=(
                "Save a code snippet. Idempotent on (title, language) — re-saving "
                "updates code/description/tags. Distinct from `memory_save`: snippets "
                "are tagged by language, not embedded, and are designed for re-use "
                "(paste-ability) rather than semantic recall. Required: title, code. "
                "Optional: language (default 'text'), description, tags, source. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "code": {"type": "string"},
                    "language": {"type": "string", "default": "text"},
                    "description": {"type": "string", "default": ""},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "source": {"type": "string"},
                },
                "required": ["title", "code"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="snippet_list",
            description="List snippets (optionally filtered by language and/or tag). ~2ms.",
            inputSchema={
                "type": "object",
                "properties": {
                    "language": {"type": "string"},
                    "tag": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="snippet_search",
            description="Text search over snippet title+code+description+tags (~3ms).",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "language": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 25,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="snippet_delete",
            description="Soft-delete a snippet by URI (sets archived=1).",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        # ----- decisions (memory system #4 — ADR) -----
        Tool(
            name="decision_log_save",
            description=(
                "Save a structured decision (ADR). Required: title, choice. "
                "Optional: options (list), context, rationale, owner, status "
                "(proposed|accepted|deprecated|superseded, default accepted), tags. "
                "Idempotent on title — re-saving updates fields. Use for "
                "architecture / design / library decisions you want to revisit. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "choice": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "context": {"type": "string", "default": ""},
                    "rationale": {"type": "string", "default": ""},
                    "owner": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["proposed", "accepted", "deprecated", "superseded"],
                        "default": "accepted",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "choice"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="decision_log_get",
            description="Get a single decision by URI (full Context/Options/Choice/Rationale). ~1ms.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="decision_log_list",
            description="List decisions (optionally filtered by status / tag). ~2ms.",
            inputSchema={
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "tag": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="decision_log_update",
            description=(
                "Move a decision through the ADR lifecycle (status=proposed|accepted|"
                "deprecated|superseded). If supersedes=<other_uri>, the other decision "
                "is marked superseded-by this one. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["proposed", "accepted", "deprecated", "superseded"],
                    },
                    "supersedes": {"type": "string"},
                },
                "required": ["uri", "status"],
                "additionalProperties": False,
            },
        ),
        # ----- tasks (memory system #5) -----
        Tool(
            name="task_create",
            description=(
                "Create a persistent task. Required: title. Optional: description, owner, "
                "due_at (epoch seconds), priority (low|medium|high|critical, default medium), "
                "tags, source. Tasks survive session boundaries; agents surface them at "
                "session start via task_list(status='pending'). ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string", "default": ""},
                    "owner": {"type": "string"},
                    "due_at": {"type": "number"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                        "default": "medium",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "source": {"type": "string"},
                },
                "required": ["title"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_list",
            description=(
                "List tasks (optionally filtered by status / priority / owner / tag). "
                "Default order: critical → high → medium → low, then due_at, then created_at. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "priority": {"type": "string"},
                    "owner": {"type": "string"},
                    "tag": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_get",
            description="Get a single task by URI. ~1ms.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_update",
            description=(
                "Partial-update a task. Pass only the fields you want to change: "
                "status, priority, title, description, due_at, owner, add_tags. "
                "Setting status='done' auto-stamps completed_at. ~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "done", "cancelled"],
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                    },
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "due_at": {"type": "number"},
                    "owner": {"type": "string"},
                    "add_tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_complete",
            description="Mark a task done (shortcut for task_update with status='done'). ~2ms.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_delete",
            description="Soft-delete a task by URI (sets archived=1).",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_complete_bulk",
            description="Mark multiple tasks done in one transaction. Returns {succeeded, failed, total}.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uris": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of task URIs to mark done",
                    },
                },
                "required": ["uris"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_delete_bulk",
            description="Soft-delete multiple tasks in one transaction. Returns {succeeded, failed, total}.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uris": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of task URIs to archive",
                    },
                },
                "required": ["uris"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="task_search",
            description=(
                "Search tasks by title or description using FTS5. "
                "Returns ranked results with priority, status, due_at. "
                "Use to find tasks matching keywords like 'dashboard', "
                "'fix', 'deploy'. ~3ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 25,
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_approve",
            description="Approve a staged write by id (or 'all').",
            inputSchema={
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_record_get",
            description=(
                "Get full content for a single record by URI. Closes the "
                "progressive-disclosure loop: the model sees summary in "
                "T1/T2, then calls this for full content when needed. "
                "Returns {uri, found, system, content, tokens_estimate}. "
                "~2ms."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "tier": {"type": "string", "default": "t3_deep"},
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "json"],
                        "default": "markdown",
                    },
                    "session_id": {"type": "string"},
                },
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_session_summary",
            description=(
                "Observability: what was injected this session. Returns "
                "aggregate stats from format_injections (per session or "
                "overall) + active session list. Powers the /memory-stats "
                "slash command and external dashboards."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "since_minutes": {"type": "integer", "default": 1440},
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_reembed_all",
            description=(
                "Re-embed all active memories + bookmarks under the current "
                "MEMORY_EMBED_MODEL env var. Use after swapping embedding models. "
                "Returns {model, dim, memories: {reembedded, failed}, bookmarks: {...}, took_ms}."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "batch_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "default": 16,
                        "description": "Texts per worker call (1-64).",
                    },
                    "systems": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["memories", "bookmarks"]},
                        "description": "Which systems to re-embed. Default: both.",
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_reject",
            description="Reject a staged write by id (or 'all').",
            inputSchema={
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_settings_get",
            description="Get effective settings. Returns merged view: defaults <- global <- container overrides. Pass scope='global' or a container tag.",
            inputSchema={
                "type": "object",
                "properties": {"scope": {"type": "string", "default": "global"}},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_settings_update",
            description="Update one or more settings for a scope. Validated against SETTINGS_DEFAULTS types. Returns new effective view.",
            inputSchema={
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "default": "global"},
                    "settings": {"type": "object"},
                },
                "required": ["settings"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_settings_list",
            description="List all scopes that have at least one setting override.",
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_settings_reset",
            description="Delete settings for a scope. Pass keys=[] to delete specific keys, or omit to delete all.",
            inputSchema={
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "default": "global"},
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Specific keys to reset (omit for all).",
                    },
                },
                "required": ["scope"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="file_add",
            description="Index a file for RAG retrieval. Chunks content, embeds, stores in FTS5 + vec0. Idempotent on (path, content_hash).",
            inputSchema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {
                        "type": "string",
                        "description": "Override file content (for testing/streaming).",
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "scope": {"type": "string", "enum": ["user", "project"]},
                    "chunk_lines": {"type": "integer", "default": 50},
                    "source": {"type": "string"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="file_search",
            description="Search indexed file chunks. FTS5 keyword + cosine rerank. Returns path:line citations.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 50,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="file_list",
            description="List indexed files with chunk counts. Optional path_prefix filter.",
            inputSchema={
                "type": "object",
                "properties": {
                    "path_prefix": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="file_delete",
            description="Soft-archive a single file chunk by URI.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="file_delete_path",
            description="Soft-archive ALL chunks for a file path.",
            inputSchema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="files_clear",
            description="Archive ALL indexed files. Destructive — use with care. Returns {cleared: true}.",
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="files_ingest_directory",
            description="Walk a directory and index all supported files. Used by /files-init. Hard cap at 500 files by default.",
            inputSchema={
                "type": "object",
                "properties": {
                    "directory": {"type": "string"},
                    "extensions": {"type": "array", "items": {"type": "string"}},
                    "max_files": {"type": "integer", "default": 500},
                    "scope": {"type": "string", "default": "project"},
                    "chunk_lines": {"type": "integer", "default": 50},
                },
                "required": ["directory"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="cooccurrence_query",
            description="Find all URIs that mention a specific entity tag. Returns {items, total}.",
            inputSchema={
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 200,
                    },
                },
                "required": ["entity"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="cooccurrence_neighbors",
            description="Find URIs sharing entities with a given URI (1-3 hops). Returns {items, total, depth}.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "depth": {
                        "type": "integer",
                        "default": 1,
                        "minimum": 1,
                        "maximum": 3,
                    },
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 200,
                    },
                    "min_shared": {"type": "integer", "default": 1},
                },
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="cooccurrence_entities_for_uri",
            description="Return all entity tags linked to a given URI. Reverse lookup.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="cooccurrence_top_entities",
            description="Return the most-mentioned entities across the entire corpus.",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 200,
                    }
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="cooccurrence_stats",
            description="Corpus-level co-occurrence stats: n_edges, n_entities, n_uris.",
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        # --- Agent-friendly tools ---
        Tool(
            name="memory_pin",
            description="Pin a memory so it never decays or gets archived. Sets confidence=1.0 and clears decay timestamp. Use for critical decisions, gotchas, or reference data the agent must always remember.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_context",
            description="Get context-optimized dump for LLM injection. Returns only essential fields (uri, excerpt, confidence) in markdown or compact JSON. More token-efficient than memory_recall.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 5},
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "compact"],
                        "default": "markdown",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_summarize",
            description="Summarize memories related to a given URI via the co-occurrence knowledge graph. Returns neighborhood URIs, shared entities, and text excerpts.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "depth": {
                        "type": "integer",
                        "default": 1,
                        "minimum": 1,
                        "maximum": 3,
                    },
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_consolidate",
            description="Find near-duplicate pairs and suggest merges. Returns actionable recommendations the agent can execute via memory_merge. Does NOT auto-merge.",
            inputSchema={
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "number",
                        "default": 0.85,
                        "minimum": 0.5,
                        "maximum": 0.99,
                    }
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_diagnose",
            description="Run diagnostics: schema health, orphaned embeddings, vec0 coverage, stale memories, FTS5 bloat. Returns actionable recommendations.",
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_boost",
            description="Boost or reduce confidence for a specific memory. Positive amounts increase (cap 1.0), negative decrease (floor 0.1). Pinned memories (confidence=1.0) are protected.",
            inputSchema={
                "type": "object",
                "properties": {
                    "uri": {"type": "string"},
                    "amount": {"type": "number", "default": 0.2},
                },
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        # --- LLM-powered tools (small local MLX model, falls back to heuristics) ---
        Tool(
            name="memory_smart_tag",
            description="Use a small local MLX model (Qwen2.5-0.5B) to suggest relevant tags for memory content. Falls back to heuristic extraction if model unavailable.",
            inputSchema={
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_smart_excerpt",
            description="Generate a better excerpt using a small local model instead of first-N-chars truncation. Extracts the key point from the content.",
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 120},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
        ),
        # ── v3.0 sources + system_index ──
        Tool(
            name="source_save",
            description="Save an immutable source document that memories can cite. "
            "Dedups on content_hash. Sources are append-only — to modify, archive "
            "the old one and save a new one.",
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The full source text",
                    },
                    "title": {"type": "string"},
                    "url": {"type": "string"},
                    "content_type": {"type": "string", "default": "text/markdown"},
                    "ingested_by": {"type": "string"},
                    "metadata": {"type": "object"},
                },
                "required": ["content"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="source_view",
            description="Retrieve a source by URI. Returns full content + bumps view_count.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="source_list",
            description="List sources, newest first. Returns metadata only (no content).",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "default": 50},
                    "include_archived": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="source_search",
            description="FTS5 search over source title + content.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="source_archive",
            description="Soft-delete a source. The hard delete path is blocked; archive is the only way to retire a source.",
            inputSchema={
                "type": "object",
                "properties": {"uri": {"type": "string"}},
                "required": ["uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="source_for_memory",
            description="List all sources cited by a given memory (the M2M edge list).",
            inputSchema={
                "type": "object",
                "properties": {"memory_uri": {"type": "string"}},
                "required": ["memory_uri"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="system_index_view",
            description="Read the system_index — a lightweight catalog the LLM reads at session "
            "start for orientation (top memories per category, summaries). Auto-rebuilds "
            "if stale (>24h). Pass force_rebuild=true to skip the staleness check.",
            inputSchema={
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "force_rebuild": {"type": "boolean", "default": False},
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="system_index_rebuild",
            description="Force rebuild the entire system_index from scratch. Returns per-bucket stats.",
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        # ── v4.0 LLM cache ──
        Tool(
            name="llm_cache_stats",
            description=(
                "Return LLM cache statistics: total entries, by_function breakdown, "
                "hit counts. v4.0. Cache stores deterministic LLM outputs (entity "
                "extraction, category classification) keyed by content_hash so "
                "repeated saves of the same content skip the ~600ms LLM call."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        Tool(
            name="llm_cache_clear",
            description=(
                "Clear LLM cache entries. Pass function= to clear one function only. "
                "v4.0. Useful when prompt changes invalidate cached outputs."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "function": {
                        "type": "string",
                        "enum": ["extract_entities", "classify_category"],
                    },
                },
                "additionalProperties": False,
            },
        ),
        Tool(
            name="llm_warm_up",
            description=(
                "Preload the LLM model into memory. v4.0. The model is auto-warmed "
                "at server startup. Call this again if you need to force a re-warm "
                "(rare). Idempotent."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    import asyncio as _asyncio

    return await _asyncio.to_thread(_call_tool_sync, name, arguments)


# ---------------------------------------------------------------------------
# Tool handlers — one function per MCP tool.
#
# Each handler takes the raw `arguments` dict from the JSON-RPC request and
# returns a Python dict (which `_text()` JSON-encodes for the wire). Handlers
# that respect the write-approval gate check WRITE_APPROVAL inline and call
# `_staged()` instead of the backend function.
#
# Pattern: keep handlers small. If a handler grows past ~15 lines, it's
# probably doing two things and should be split. Adding a new tool = write
# one handler + register it in TOOL_HANDLERS below. No 180-line if/elif.
# ---------------------------------------------------------------------------


def _staged(op: str, payload: dict, target_uri: str, reason: str = "") -> dict:
    return {"status": "staged", "id": _stage(op, payload, target_uri, reason)}


def _handle_core_memory_get(args: dict) -> dict:
    return mb.get_core_memory_full()


def _handle_core_memory_set(args: dict) -> dict:
    target, text = args["target"], scrub_private(args["text"])
    # Include the env-driven char limits in the staged payload so an
    # approved write uses the SAME limits as the direct path. Without
    # this, an operator tightening MEMORY_CHAR_LIMIT via env would have
    # approved writes silently fall back to defaults.
    payload = {
        "target": target,
        "text": text,
        "memory_limit": MEMORY_CHAR_LIMIT,
        "user_limit": USER_CHAR_LIMIT,
        "task_limit": TASK_CHAR_LIMIT,
    }
    if WRITE_APPROVAL:
        return _staged("core_memory_set", payload, target)
    return mb.set_core_memory(
        target,
        text,
        memory_limit=MEMORY_CHAR_LIMIT,
        user_limit=USER_CHAR_LIMIT,
        task_limit=TASK_CHAR_LIMIT,
    )


def _handle_memory_save(args: dict) -> dict:
    payload = {
        "category": args["category"],
        "content": scrub_private(args["content"]),
        "tags": args.get("tags"),
        "source": args.get("source") or args.get("context"),
        "on_duplicate": args.get("on_duplicate", "tag"),
        "allow_duplicate": bool(args.get("allow_duplicate", False)),
        # Include scope so staged (write-approval) writes also tag the
        # memory with the container — direct path uses the same payload.
        "scope": args.get("scope"),
    }
    # v3.0+: epistemic state + source citations. Pass through to
    # mb.save_memory → ov_mcp.systems.memories.save. The save() function
    # handles defaults (verified_inference) and validation (fact grounding).
    if "epistemic_state" in args:
        payload["epistemic_state"] = args["epistemic_state"]
    if "sources" in args and args["sources"]:
        payload["sources"] = args["sources"]
    if WRITE_APPROVAL:
        return _staged(
            "memory_save",
            payload,
            target_uri=f"mem://memory/{args['category']}",
            reason=args.get("context", ""),
        )
    return mb.save_memory(**payload)


def _handle_memory_search(args: dict) -> dict:
    from ov_mcp.core.llm import classify_query_intent

    query = args["query"]
    intent = classify_query_intent(query)  # best-effort, always returns a string

    # v4.0: use hybrid retrieval (BM25 + dense + entity + recency + MMR)
    # by default. Pass v4=false to use the legacy cosine-only search.
    use_v4 = args.get("v4", True)
    if use_v4:
        result = mb.hybrid_search_v4(
            query=query,
            category=args.get("category"),
            limit=args.get("limit", 5),
            use_mmr=args.get("use_mmr", True),
            mmr_lambda=args.get("mmr_lambda", 0.7),
            mmr_top_k=args.get("mmr_top_k", 20),
            format=args.get("format", "full"),
            max_tokens=args.get("max_tokens"),
        )
    else:
        result = mb.search_memories(
            query=query,
            category=args.get("category"),
            limit=args.get("limit", 5),
        )
    result["intent"] = intent
    return result


def _handle_memory_recall(args: dict) -> dict:
    """Memory recall handler. Compact-by-default for token efficiency.

    Args:
        query: search query string
        limit: max records to return (default 8)
        scope: 'user' | 'project' | None
        mode: 'memories' | 'documents' | 'hybrid' (default 'hybrid')
        format: 'markdown' (default, LLM-friendly) | 'json' (legacy).
                 Override default with env var AGENT_MEMORY_DEFAULT_FORMAT=json
                 or pass format='json' explicitly per call.
        tier: 't1_always' | 't2_recall' | 't3_deep' — token budget (default 't2_recall')
        session_id: opencode session ID for re-injection dedup
        rewrite: if True, generate query variants (synonym + stem) and fuse
                 via cross-variant RRF (Phase 2.2). Addresses accuracy failure A6.
                 Default False (no behavior change); set AGENT_MEMORY_REWRITE=1
                 to enable by default.
        compact: True (default) keeps only title+summary+uri+tags[:5] (no
                 full content). Saves ~90% of token cost. The model calls
                 memory_view(uri) / skill_view(name=...) when full content
                 is needed. Override with AGENT_MEMORY_COMPACT=0 or pass
                 compact=False per call.
    """
    default_fmt = os.environ.get("AGENT_MEMORY_DEFAULT_FORMAT", "markdown")
    fmt = args.get("format", default_fmt)
    use_rewrite = (
        args.get("rewrite", False) or os.environ.get("AGENT_MEMORY_REWRITE") == "1"
    )
    # Compact by default; opt-out via parameter or env var.
    compact = args.get(
        "compact",
        os.environ.get("AGENT_MEMORY_COMPACT", "1") != "0",
    )
    use_rewritten_fn = use_rewrite
    session_id = args.get("session_id")

    # Compute query intent once (deterministic, ~0ms heuristic path).
    # Used for adaptive search strategy in the recall pipeline and
    # echoed back to the caller for downstream routing decisions.
    from ov_mcp.core.llm import classify_query_intent

    query = args["query"]
    intent = classify_query_intent(query)

    # Per-session cache lookup. Avoids the FTS5+vector+RRF pipeline on
    # repeated lookups (subagents often re-hit the same query).
    cache = None
    if session_id and os.environ.get("AGENT_MEMORY_RECALL_CACHE", "1") != "0":
        from ov_mcp.format.session import (
            SessionContext,
            _recall_cache_key,
            get_or_create_session,
        )

        ctx = get_or_create_session(session_id)
        cache = ctx.recall_cache
        # Include intent in cache key — deterministic per query, but future
        # improvements to the classifier could change the output for the same
        # query. Including it ensures correctness.
        cache_key = _recall_cache_key(
            query=query,
            limit=args.get("limit", 8),
            scope=args.get("scope"),
            mode=args.get("mode", "hybrid"),
            compact=bool(compact),
            rewritten=bool(use_rewritten_fn),
            tier=args.get("tier", "t2_recall"),
            intent=intent,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            # Return a shallow copy so mutating _cache doesn't corrupt
            # the cached entry for future callers. The cached payload
            # itself is immutable from our perspective; only the
            # observability flag is per-call.
            result = {**cached, "_cache": {"hit": True, "key": cache_key}}
            result.setdefault("intent", intent)
            return result

    if fmt == "json":
        if use_rewritten_fn:
            result = mb.search_recall_rewritten(
                query=query,
                limit=args.get("limit", 8),
                scope=args.get("scope"),
                mode=args.get("mode", "hybrid"),
            )
        else:
            result = mb.search_recall(
                query=query,
                limit=args.get("limit", 8),
                scope=args.get("scope"),
                mode=args.get("mode", "hybrid"),
            )
        result["intent"] = intent
        if cache is not None:
            cache.put(cache_key, result)
            result["_cache"] = {"hit": False, "key": cache_key}
        return result
    # Markdown format: convert search_recall results to Records, then format
    if use_rewritten_fn:
        search_result = mb.search_recall_rewritten(
            query=query,
            limit=args.get("limit", 8),
            scope=args.get("scope"),
            mode=args.get("mode", "hybrid"),
        )
    else:
        search_result = mb.search_recall(
            query=query,
            limit=args.get("limit", 8),
            scope=args.get("scope"),
            mode=args.get("mode", "hybrid"),
        )
    rendered = _format_recall_result(
        search_result,
        query=query,
        session_id=session_id,
        tier=args.get("tier", "t2_recall"),
        format="markdown",
        compact=compact,
    )
    rendered["intent"] = intent
    if cache is not None:
        cache.put(cache_key, rendered)
        rendered["_cache"] = {"hit": False, "key": cache_key}
    return rendered


def _format_recall_result(
    search_result: dict,
    *,
    query: str,
    session_id: str | None,
    tier: str,
    format: str,
    compact: bool = True,
) -> dict:
    """Convert search_recall() output to LLM-friendly Markdown.

    Bridges Layer 3 (search_recall returns per-system dicts) to Layer 4
    (Records + render). Each per-system item is converted via the
    appropriate adapter; then dedup, budget, render.
    """
    from dataclasses import replace

    from ov_mcp.format import format_recall as _format_recall
    from ov_mcp.format.record import (
        from_bookmark_row,
        from_decision_row,
        from_file_chunk_row,
        from_memory_row,
        from_skill_row,
        from_snippet_row,
    )

    adapter_map = {
        "memory": from_memory_row,
        "skill": from_skill_row,
        "bookmark": from_bookmark_row,
        "snippet": from_snippet_row,
        "decision": from_decision_row,
        "file_chunk": from_file_chunk_row,
    }

    records = []
    # combined has rank + rrf_score; iterate in rank order
    for i, item in enumerate(search_result.get("combined", []), 1):
        system = item.get("system") or "memory"
        row = {
            "uri": item.get("uri"),
            "title": item.get("title"),
            "excerpt": item.get("excerpt"),
            "content": item.get("content", ""),
            "category": item.get("category"),
            "tags": item.get("tags"),
        }
        adapter = adapter_map.get(system, from_memory_row)
        try:
            rec = adapter(row)
        except Exception:
            continue
        rec = replace(
            rec,
            rank=i,
            total=len(search_result.get("combined", [])),
            score=item.get("rrf_score") or item.get("score"),
            provenance=f"rrf({search_result.get('rrf_k', 60)})",
        )
        records.append(rec)

    return _format_recall(
        records,
        query=query,
        session_id=session_id,
        tier=tier,
        format=format,
        compact=compact,
    )


def _handle_memory_session_summary(args: dict) -> dict:
    """Observability: what was injected this session.

    Powers the /memory-stats slash command and external dashboards.
    Returns aggregate stats from format_injections (per session or
    overall) + active session list.

    Args:
        session_id: filter to one session; None for all
        since_minutes: only injections from last N minutes (default 1440 = 24h)
    """
    from ov_mcp.format.session import (
        active_sessions,
        read_injection_stats,
    )

    since_minutes = args.get("since_minutes", 1440)
    session_id = args.get("session_id")

    # Aggregate stats
    stats = read_injection_stats(session_id=session_id)
    stats["since_minutes"] = since_minutes

    # Add derived metrics
    shown = stats.get("n_shown") or 0
    deduped = stats.get("n_deduped") or 0
    total_inj = stats.get("total_injections") or 0
    if total_inj > 0:
        stats["dedup_ratio_pct"] = round(100 * deduped / total_inj, 1)
    if shown:
        stats["avg_tokens_per_shown"] = round(
            (stats.get("total_tokens") or 0) / shown, 1
        )

    # Active sessions (only if no specific session_id requested)
    if not session_id:
        stats["active_sessions"] = active_sessions()

    return stats


def _handle_memory_record_get(args: dict) -> dict:
    """T3: full content on-demand fetch for a specific URI.

    Closes the progressive disclosure loop — LLM sees summary in T1/T2,
    then calls this to get the full content only when needed.
    """
    from dataclasses import replace

    from ov_mcp.format import format_record as _format_record
    from ov_mcp.format.record import (
        from_bookmark_row,
        from_decision_row,
        from_file_chunk_row,
        from_memory_row,
        from_skill_row,
        from_snippet_row,
        from_task_row,
    )

    uri = args["uri"]
    tier = args.get("tier", "t3_deep")  # default to deep tier budget
    fmt = args.get("format", "markdown")
    session_id = args.get("session_id")

    # Dispatch by URI prefix (matches the existing make_uri convention)
    # uri format: mem://<system>/<name>[:<id>]
    SYSTEM_BY_PREFIX = {
        "mem://memory/": ("memory", from_memory_row),
        "mem://snippet/": ("snippet", from_snippet_row),
        "mem://bookmark/": ("bookmark", from_bookmark_row),
        "mem://decision/": ("decision", from_decision_row),
        "mem://skill/": ("skill", from_skill_row),
        "mem://task/": ("task", from_task_row),  # task has its own adapter
    }

    matched = None
    for prefix, (sys_name, adapter) in SYSTEM_BY_PREFIX.items():
        if uri.startswith(prefix):
            matched = (sys_name, adapter)
            break

    if matched is None:
        return {
            "uri": uri,
            "found": False,
            "error": f"unknown URI prefix (expected mem://<system>/...)",
        }

    sys_name, adapter = matched

    # Load the row by URI — simple per-system lookup
    row = _load_row_by_uri(sys_name, uri)
    if row is None:
        return {
            "uri": uri,
            "found": False,
            "error": f"no record at {uri!r}",
        }

    rec = adapter(dict(row))
    rec = replace(rec, rank=1, total=1, score=1.0, provenance="direct_lookup")

    rendered = _format_record(rec, tier="full")

    # Log injection (T3 deep retrieval — high token cost)
    if session_id:
        from ov_mcp.format import TIER_BUDGETS
        from ov_mcp.format.session import _persist_injection, get_or_create_session
        from ov_mcp.format.budget import estimate_tokens

        tokens = estimate_tokens(rendered)
        ctx = get_or_create_session(session_id)
        ctx.mark_shown([rec])
        _persist_injection(
            session_id=session_id,
            uri=uri,
            system=sys_name,
            format=fmt,
            tier=tier,
            tokens_estimate=tokens,
            was_shown=True,
            budget=TIER_BUDGETS.get(tier, TIER_BUDGETS["t3_deep"]),
            query="(direct_lookup)",
        )

    return {
        "uri": uri,
        "found": True,
        "system": sys_name,
        "tier": tier,
        "format": fmt,
        "content": rendered,
        "tokens_estimate": estimate_tokens(rendered),
    }


def _load_row_by_uri(system: str, uri: str) -> dict | None:
    """Direct per-system row lookup by URI. Best-effort — returns None on miss."""
    from ov_mcp.core.db import conn

    try:
        c = conn()
        if system == "memory":
            row = c.execute("SELECT * FROM memories WHERE uri = ?", (uri,)).fetchone()
        elif system == "skill":
            name = uri[len("mem://skill/") :]
            row = c.execute("SELECT * FROM skills WHERE name = ?", (name,)).fetchone()
        elif system == "snippet":
            row = c.execute("SELECT * FROM snippets WHERE uri = ?", (uri,)).fetchone()
        elif system == "bookmark":
            row = c.execute("SELECT * FROM bookmarks WHERE uri = ?", (uri,)).fetchone()
        elif system == "decision":
            row = c.execute("SELECT * FROM decisions WHERE uri = ?", (uri,)).fetchone()
        elif system == "file_chunk":
            row = c.execute("SELECT * FROM files WHERE uri = ?", (uri,)).fetchone()
        elif system == "task":
            row = c.execute("SELECT * FROM tasks WHERE uri = ?", (uri,)).fetchone()
        else:
            return None
        return dict(row) if row else None
    except Exception:
        return None


def _handle_memory_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_memories(
        category=args.get("category"),
        limit=args.get("limit", 50),
    )


def _handle_memory_delete(args: dict) -> dict:
    result = mb.delete_memory(args["uri"])
    # Drop co-occurrence rows so the graph doesn't dangle.
    try:
        mb.cooccurrence_clear_uri(args["uri"])
    except Exception:
        pass  # best-effort
    return result


def _handle_memory_delete_bulk(args: dict) -> dict:
    uris = args["uris"]
    result = mb.delete_memories_bulk(uris)
    # Drop co-occurrence rows for all deleted URIs.
    for uri in uris:
        try:
            mb.cooccurrence_clear_uri(uri)
        except Exception:
            pass
    return result


def _handle_memory_link(args: dict) -> dict:
    """Persist a typed relation between two memories.

    Stored in `memory_links` (added in migration v13). Idempotent on
    (from_uri, to_uri, relation) — re-linking is a no-op.

    v3.1: accepts `relation_type` (one of temporal|entity|causal|semantic)
    in addition to the free-text `relation` field. Both are stored;
    `relation_type` enables typed-graph queries (MAGMA-style).
    """
    from_uri = args["from_uri"]
    to_uri = args["to_uri"]
    relation = args.get("relation", "related")
    relation_type = args.get("relation_type")
    weight = float(args.get("weight", 1.0))

    # Validate relation_type
    allowed_types = {"temporal", "entity", "causal", "semantic"}
    if relation_type is not None and relation_type not in allowed_types:
        raise ValueError(
            f"relation_type {relation_type!r} not allowed; "
            f"choose from {sorted(allowed_types)}"
        )

    with mb.write_conn() as c:
        if relation_type:
            # v3.1 typed link. The existing UNIQUE constraint is on
            # (from_uri, to_uri, relation) — so we manually upsert on
            # (from_uri, to_uri, relation_type) by checking first.
            existing = c.execute(
                "SELECT id, weight FROM memory_links "
                "WHERE from_uri = ? AND to_uri = ? AND relation_type = ?",
                (from_uri, to_uri, relation_type),
            ).fetchone()
            if existing:
                if weight > existing["weight"]:
                    c.execute(
                        "UPDATE memory_links SET weight = ? WHERE id = ?",
                        (weight, existing["id"]),
                    )
            else:
                c.execute(
                    "INSERT INTO memory_links "
                    "(from_uri, to_uri, relation, relation_type, weight) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (from_uri, to_uri, relation, relation_type, weight),
                )
        else:
            # legacy free-text link
            c.execute(
                "INSERT OR IGNORE INTO memory_links (from_uri, to_uri, relation) "
                "VALUES (?, ?, ?)",
                (from_uri, to_uri, relation),
            )
        c.commit()

    return {
        "from": from_uri,
        "to": to_uri,
        "relation": relation,
        "relation_type": relation_type,
        "weight": weight,
        "linked": True,
    }


# ---- v3.1 Entities (named things extracted from memory content) -----


def _handle_entity_for_memory(args: dict) -> dict:
    """List all entities linked to a memory."""
    from ov_mcp.systems.entities import list_for_memory

    return list_for_memory(args["memory_uri"])


def _handle_entity_memories(args: dict) -> dict:
    """List memories that mention a given entity."""
    from ov_mcp.systems.entities import list_memories_for_entity

    return list_memories_for_entity(
        args["entity_uri"], limit=int(args.get("limit", 50))
    )


def _handle_entity_search(args: dict) -> dict:
    """Search entities by name."""
    from ov_mcp.systems.entities import search_entities

    return search_entities(args["query"], limit=int(args.get("limit", 20)))


# ---- v3.1 Auto-link (typed graph queries) -----------------------------


def _handle_memory_links(args: dict) -> dict:
    """List typed links involving a memory.

    Args:
      memory_uri: the memory
      relation_type (optional): filter by type
      direction: 'out' | 'in' | 'both'
      limit: max results
    """
    from ov_mcp.systems.auto_link import list_links

    return list_links(
        args["memory_uri"],
        relation_type=args.get("relation_type"),
        direction=args.get("direction", "both"),
        limit=int(args.get("limit", 50)),
    )


# ============================================================================
# Settings handlers — per-container tuning overrides (v7)
# ============================================================================
# Mirrors supermemory's /v3/settings but local-only. `scope` is either
# 'global' or a container_tag from `compute_container_tag(scope)`. Get
# returns the merged view (defaults <- global <- container overrides).
# Update validates types against SETTINGS_DEFAULTS and rejects unknown
# keys to prevent typo-driven silent misconfiguration.
# ============================================================================


def _handle_settings_get(args: dict) -> dict:
    scope = args.get("scope", "global")
    return {
        "scope": scope,
        "settings": mb.settings_get(scope),
    }


def _handle_settings_update(args: dict) -> dict:
    scope = args.get("scope", "global")
    settings = args.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be a dict, got {type(settings).__name__}")
    return {
        "scope": scope,
        "settings": mb.settings_update(scope, settings),
    }


def _handle_settings_list(args: dict) -> dict:
    scopes = mb.settings_list_scopes()
    return {
        "scopes": scopes,
        "defaults": mb.SETTINGS_DEFAULTS,
        "total": len(scopes),
    }


def _handle_settings_reset(args: dict) -> dict:
    scope = args.get("scope", "global")
    keys = args.get("keys")  # None = reset all
    if keys is not None and not isinstance(keys, list):
        raise ValueError(f"keys must be list or null, got {type(keys).__name__}")
    deleted = mb.settings_reset(scope, keys=keys)
    return {"scope": scope, "keys": keys, "deleted": deleted}


# ============================================================================
# File handlers — chunked file ingestion for RAG (v8)
# ============================================================================
# Mirrors supermemory's document ingestion but local-only. Each file is
# chunked (default 50 lines) and indexed for hybrid (FTS5 + cosine) search.
# Cross-recall includes files when `mode='hybrid'` or `mode='documents'`.
# ============================================================================


def _handle_file_add(args: dict) -> dict:
    return mb.file_add(
        path=args["path"],
        content=args.get("content"),
        tags=args.get("tags"),
        scope=args.get("scope"),
        chunk_lines=args.get("chunk_lines", 50),
        source=args.get("source"),
    )


def _handle_file_search(args: dict) -> dict:
    return mb.file_search(query=args["query"], limit=args.get("limit", 5))


def _handle_file_list(args: dict) -> dict:
    return mb.file_list(
        path_prefix=args.get("path_prefix"),
        limit=args.get("limit", 50),
    )


def _handle_file_delete(args: dict) -> dict:
    result = mb.file_delete(args["uri"])
    try:
        mb.cooccurrence_clear_uri(args["uri"])
    except Exception:
        pass
    return result


def _handle_file_delete_path(args: dict) -> dict:
    result = mb.file_delete_path(args["path"])
    # Drop co-occurrence rows for every chunk of this path.
    if isinstance(result, dict) and result.get("uris"):
        for uri in result["uris"]:
            try:
                mb.cooccurrence_clear_uri(uri)
            except Exception:
                pass
    return result


def _handle_files_clear(args: dict) -> dict:
    return mb.files_clear()


def _handle_files_ingest_directory(args: dict) -> dict:
    extensions = args.get("extensions")
    if extensions is not None:
        extensions = frozenset(extensions)
    return mb.files_ingest_directory(
        directory=args["directory"],
        extensions=extensions,
        max_files=args.get("max_files", 500),
        scope=args.get("scope", "project"),
        chunk_lines=args.get("chunk_lines", 50),
    )


# ============================================================================
# Co-occurrence handlers — cheap graph queries (v9)
# ============================================================================
# Replaces supermemory's full knowledge graph with a SQL-based
# co-occurrence index. 5 handlers: query, neighbors, entities_for_uri,
# top_entities, stats. Auto-populated on memory_save / file_add.
# ============================================================================


def _handle_cooccurrence_query(args: dict) -> dict:
    return mb.cooccurrence_query(
        entity=args["entity"],
        limit=args.get("limit", 20),
    )


def _handle_cooccurrence_neighbors(args: dict) -> dict:
    return mb.cooccurrence_neighbors(
        uri=args["uri"],
        depth=args.get("depth", 1),
        limit=args.get("limit", 20),
        min_shared=args.get("min_shared", 1),
    )


def _handle_cooccurrence_entities_for_uri(args: dict) -> dict:
    return {
        "uri": args["uri"],
        "entities": mb.cooccurrence_entities_for_uri(args["uri"]),
    }


def _handle_cooccurrence_top_entities(args: dict) -> dict:
    return mb.cooccurrence_top_entities(limit=args.get("limit", 20))


def _handle_cooccurrence_stats(args: dict) -> dict:
    return mb.cooccurrence_stats()


# ---- Agent-friendly handlers (v20) -----------------------------------------


def _handle_memory_pin(args: dict) -> dict:
    return mb.pin(args["uri"])


def _handle_memory_context(args: dict) -> str:
    return mb.get_context(
        args["query"],
        limit=args.get("limit", 5),
        format=args.get("format", "markdown"),
    )


def _handle_memory_summarize(args: dict) -> dict:
    return mb.summarize_neighborhood(
        args["uri"],
        depth=args.get("depth", 1),
        limit=args.get("limit", 5),
    )


def _handle_memory_consolidate(args: dict) -> dict:
    return mb.consolidate(threshold=args.get("threshold", 0.85))


def _handle_memory_diagnose(args: dict) -> dict:
    return mb.diagnose()


def _handle_memory_boost(args: dict) -> dict:
    return mb.boost(args["uri"], amount=args.get("amount", 0.2))


def _handle_memory_smart_tag(args: dict) -> dict:
    from ov_mcp.core.llm import suggest_tags, is_available, current_model

    content = args["content"]
    llm_used = is_available()
    if llm_used:
        tags = suggest_tags(content)
        return {"tags": tags, "source": "llm", "model": current_model()}
    # Heuristic fallback
    words = [w.strip(".,;:!?()[]{}\"'") for w in content.lower().split() if len(w) > 4]
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    top = sorted(freq, key=freq.get, reverse=True)[:5]
    return {"tags": top, "source": "heuristic"}


def _handle_memory_smart_excerpt(args: dict) -> dict:
    from ov_mcp.core.llm import generate_excerpt, is_available

    content = args["content"]
    max_chars = args.get("max_chars", 120)
    llm_used = is_available()
    excerpt = (
        generate_excerpt(content, max_chars)
        if llm_used
        else content[:max_chars].replace("\n", " ")
    )
    return {
        "excerpt": excerpt,
        "source": "llm" if llm_used else "truncation",
        "chars": len(excerpt),
    }


def _handle_memory_find_duplicates(args: dict) -> dict:
    return mb.find_duplicates(threshold=float(args.get("threshold", 0.85)))


def _handle_memory_merge(args: dict) -> dict:
    return mb.merge_duplicates(
        canonical_uri=args["canonical_uri"],
        duplicate_uri=args["duplicate_uri"],
    )


def _handle_skill_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_skills()


def _handle_skill_view(args: dict) -> dict:
    return mb.view_skill(args["name"])


def _handle_skill_create(args: dict) -> dict:
    payload = {
        "name": args["name"],
        "content": args["content"],
        "triggers": args.get("triggers"),
        "source": args.get("source"),
        "description": args.get("description"),
    }
    if WRITE_APPROVAL:
        return _staged(
            "skill_create",
            payload,
            target_uri=f"mem://skill/{args['name']}",
            reason=args.get("source", ""),
        )
    return mb.save_skill(**payload)


def _handle_skill_delete(args: dict) -> dict:
    return mb.delete_skill(args["name"])


def _handle_memory_pending(args: dict) -> dict:
    """Canonical `{items, total, filter}` shape. `filter.write_approval` is
    a runtime flag echoed back so callers know whether staged writes are
    enabled."""
    op_filter = args.get("op")
    conn = mb._conn()
    if op_filter:
        rows = conn.execute(
            "SELECT id, op, target_uri, reason, created_at "
            "FROM pending WHERE op=? ORDER BY created_at DESC",
            (op_filter,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, op, target_uri, reason, created_at "
            "FROM pending ORDER BY created_at DESC"
        ).fetchall()
    return {
        "items": [dict(r) for r in rows],
        "total": len(rows),
        "filter": {"op": op_filter, "write_approval": WRITE_APPROVAL},
    }


def _handle_memory_approve(args: dict) -> dict:
    if args["id"] == "all":
        ids = [r["id"] for r in mb._conn().execute("SELECT id FROM pending").fetchall()]
    else:
        ids = [args["id"]]
    results = []
    for pid in ids:
        try:
            results.append(
                {
                    "id": pid,
                    "status": "approved",
                    "applied": _approve_pending(pid),
                }
            )
        except Exception as e:
            results.append(
                {
                    "id": pid,
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                }
            )
    return {"results": results, "count": len(results)}


def _handle_memory_reject(args: dict) -> dict:
    ids = [] if args["id"] == "all" else [args["id"]]
    if args["id"] == "all":
        ids = [r["id"] for r in mb._conn().execute("SELECT id FROM pending").fetchall()]
    with mb.write_conn() as conn:
        for pid in ids:
            conn.execute("DELETE FROM pending WHERE id=?", (pid,))
        conn.commit()
    return {"rejected": ids, "count": len(ids)}


def _handle_memory_health(args: dict) -> dict:
    return mb.health_check()


def _handle_memory_reembed_all(args: dict) -> dict:
    from ov_mcp.core.embed import reembed_all

    return reembed_all(
        batch_size=args.get("batch_size", 16),
        systems=args.get("systems"),
    )


def _handle_memory_usage_stats(args: dict) -> dict:
    """Aggregate tool_usage. Args:
    since_ts: epoch seconds (default: now-24h)
    tool: filter to one tool
    limit: int (default 25)
    enrich: bool — best-effort join with opencode.db (default False)
    """
    since_ts = args.get("since_ts")
    if isinstance(since_ts, (int, float)) and since_ts > 1e12:
        # Accept milliseconds since epoch; convert to seconds.
        since_ts = float(since_ts) / 1000.0
    return mb.usage_stats(
        since_ts=float(since_ts) if since_ts is not None else None,
        tool=args.get("tool"),
        limit=int(args.get("limit", 25)),
        enrich=bool(args.get("enrich", False)),
    )


def _handle_memory_dashboard_open(args: dict) -> dict:
    """Start dashboard and open in browser."""
    from ov_mcp.dashboard import start_dashboard, DashboardServer

    s = start_dashboard(port=7861, open_browser=True)
    return s


def _handle_memory_dashboard_status(args: dict) -> dict:
    """Return dashboard status."""
    from ov_mcp.dashboard import dashboard_status

    return dashboard_status()


# ---- Bookmarks (memory system #2) ---------------------------------------


def _handle_bookmark_save(args: dict) -> dict:
    return mb.save_bookmark(
        url=args["url"],
        title=args["title"],
        description=args.get("description", ""),
        tags=args.get("tags"),
        source=args.get("source"),
    )


def _handle_bookmark_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_bookmarks(
        tag=args.get("tag"),
        limit=int(args.get("limit", 50)),
    )


def _handle_bookmark_search(args: dict) -> dict:
    return mb.search_bookmarks(query=args["query"], limit=int(args.get("limit", 5)))


def _handle_bookmark_delete(args: dict) -> dict:
    return mb.delete_bookmark(args["uri"])


# ---- Snippets (memory system #3) -----------------------------------------


def _handle_snippet_save(args: dict) -> dict:
    return mb.save_snippet(
        title=args["title"],
        code=args["code"],
        language=args.get("language", "text"),
        description=args.get("description", ""),
        tags=args.get("tags"),
        source=args.get("source"),
    )


def _handle_snippet_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_snippets(
        language=args.get("language"),
        tag=args.get("tag"),
        limit=int(args.get("limit", 50)),
    )


def _handle_snippet_search(args: dict) -> dict:
    return mb.search_snippets(
        query=args["query"],
        language=args.get("language"),
        limit=int(args.get("limit", 5)),
    )


def _handle_snippet_delete(args: dict) -> dict:
    return mb.delete_snippet(args["uri"])


# ---- Decisions (memory system #4 — ADR-shaped) ---------------------------


def _handle_decision_log_save(args: dict) -> dict:
    return mb.save_decision(
        title=args["title"],
        choice=args["choice"],
        options=args.get("options"),
        context=args.get("context", ""),
        rationale=args.get("rationale", ""),
        owner=args.get("owner"),
        status=args.get("status", "accepted"),
        tags=args.get("tags"),
    )


def _handle_decision_log_get(args: dict) -> dict:
    return mb.get_decision(args["uri"])


def _handle_decision_log_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_decisions(
        status=args.get("status"),
        tag=args.get("tag"),
        limit=int(args.get("limit", 50)),
    )


def _handle_decision_log_update(args: dict) -> dict:
    return mb.decision_log_update(
        uri=args["uri"],
        status=args["status"],
        supersedes=args.get("supersedes"),
    )


# ---- Tasks (memory system #5 — persistent todos) -------------------------


def _handle_task_create(args: dict) -> dict:
    priority = args.get("priority", "medium")
    due_at = args.get("due_at")
    title = args["title"]
    description = args.get("description", "")

    # Auto-enrich: classify priority if default + parse deadline from text
    if priority == "medium" and description:
        from ov_mcp.core.llm import classify_priority

        priority = classify_priority(f"{title}\n{description}")
    if due_at is None:
        from ov_mcp.core.llm import parse_deadline

        due_at = parse_deadline(f"{title}\n{description}") or None

    return mb.create_task(
        title=title,
        description=description,
        owner=args.get("owner"),
        due_at=due_at,
        priority=priority,
        tags=args.get("tags"),
        source=args.get("source"),
    )


def _handle_task_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_tasks(
        status=args.get("status"),
        priority=args.get("priority"),
        owner=args.get("owner"),
        tag=args.get("tag"),
        limit=int(args.get("limit", 50)),
    )


def _handle_task_get(args: dict) -> dict:
    return mb.get_task(args["uri"])


def _handle_task_update(args: dict) -> dict:
    return mb.update_task(
        uri=args["uri"],
        status=args.get("status"),
        priority=args.get("priority"),
        title=args.get("title"),
        description=args.get("description"),
        due_at=args.get("due_at"),
        owner=args.get("owner"),
        add_tags=args.get("add_tags"),
    )


def _handle_task_complete(args: dict) -> dict:
    return mb.update_task(uri=args["uri"], status="done")


def _handle_task_delete(args: dict) -> dict:
    return mb.delete_task(args["uri"])


def _handle_task_complete_bulk(args: dict) -> dict:
    return mb.complete_tasks_bulk(args["uris"])


def _handle_task_delete_bulk(args: dict) -> dict:
    return mb.delete_tasks_bulk(args["uris"])


def _handle_task_search(args: dict) -> dict:
    from ov_mcp.systems.tasks import search

    return search(
        query=args["query"],
        limit=int(args.get("limit", 25)),
    )


# ---- v3.0 Sources (immutable provenance documents) ---------------------


def _handle_source_save(args: dict) -> dict:
    """Save an immutable source. Dedups on content_hash.

    Args:
      content (required): the source document text
      title (optional): human-readable name
      url (optional): external URL if source is web-based
      content_type (default 'text/markdown'): MIME-like type
      ingested_by (optional): who/what ingested this (e.g., 'web-clipper')
      metadata (optional): JSON-serializable dict of additional fields
    """
    from ov_mcp.systems.sources import save as source_save

    return source_save(
        content=args["content"],
        title=args.get("title"),
        url=args.get("url"),
        content_type=args.get("content_type", "text/markdown"),
        ingested_by=args.get("ingested_by"),
        metadata=args.get("metadata"),
    )


def _handle_source_view(args: dict) -> dict:
    """Retrieve a source by URI. Returns content + bumps view_count."""
    from ov_mcp.systems.sources import view as source_view

    return source_view(args["uri"])


def _handle_source_list(args: dict) -> dict:
    """List sources, newest first. Metadata only (no content)."""
    from ov_mcp.systems.sources import list_all as source_list

    return source_list(
        limit=int(args.get("limit", 50)),
        include_archived=bool(args.get("include_archived", False)),
    )


def _handle_source_search(args: dict) -> dict:
    """FTS5 search over source title + content."""
    from ov_mcp.systems.sources import search as source_search

    return source_search(
        query=args["query"],
        limit=int(args.get("limit", 10)),
    )


def _handle_source_archive(args: dict) -> dict:
    """Soft-delete a source (sets archived=1)."""
    from ov_mcp.systems.sources import archive as source_archive

    return source_archive(args["uri"])


def _handle_source_for_memory(args: dict) -> dict:
    """List all sources cited by a memory."""
    from ov_mcp.systems.sources import for_memory

    return for_memory(args["memory_uri"])


# ---- v3.0 System Index (session-start orientation catalog) ------------


def _handle_system_index_view(args: dict) -> dict:
    """Read the system_index. Auto-rebuilds if stale (>24h) or if forced.

    Args:
      category (optional): filter by memory category (e.g., 'insight')
      force_rebuild (default False): rebuild even if fresh
    """
    from ov_mcp.systems.system_index import view as sysidx_view

    return sysidx_view(
        category=args.get("category"),
        force_rebuild=bool(args.get("force_rebuild", False)),
    )


def _handle_system_index_rebuild(args: dict) -> dict:
    """Force rebuild the entire system_index from scratch."""
    from ov_mcp.systems.system_index import build_index

    return build_index(trigger="manual")


# ---- v4.0 LLM cache (content-hash memoization) -----------------------------


def _handle_llm_cache_stats(args: dict) -> dict:
    """Return LLM cache statistics: total entries, by_function breakdown,
    hit counts. Useful for monitoring cache effectiveness.
    """
    from ov_mcp.core.llm_cache import stats

    return stats()


def _handle_llm_cache_clear(args: dict) -> dict:
    """Clear LLM cache entries. Pass function= to clear one function only."""
    from ov_mcp.core.llm_cache import clear

    return clear(function=args.get("function"))


def _handle_llm_warm_up(args: dict) -> dict:
    """Preload the LLM model into memory. Idempotent (safe to call multiple times)."""
    from ov_mcp.core.llm import warm_up, is_available

    loaded = warm_up()
    return {"loaded": loaded, "available": is_available()}


# Dispatch table — order is the same as `list_tools()` for human grep-ability.
TOOL_HANDLERS: dict[str, Callable[[dict], dict]] = {
    "core_memory_get": _handle_core_memory_get,
    "core_memory_set": _handle_core_memory_set,
    "memory_save": _handle_memory_save,
    "memory_search": _handle_memory_search,
    "memory_recall": _handle_memory_recall,
    "memory_list": _handle_memory_list,
    "memory_delete": _handle_memory_delete,
    "memory_delete_bulk": _handle_memory_delete_bulk,
    "memory_link": _handle_memory_link,
    "memory_links": _handle_memory_links,
    "entity_for_memory": _handle_entity_for_memory,
    "entity_memories": _handle_entity_memories,
    "entity_search": _handle_entity_search,
    "memory_find_duplicates": _handle_memory_find_duplicates,
    "memory_merge": _handle_memory_merge,
    "skill_list": _handle_skill_list,
    "skill_view": _handle_skill_view,
    "skill_create": _handle_skill_create,
    "skill_delete": _handle_skill_delete,
    "memory_pending": _handle_memory_pending,
    "memory_approve": _handle_memory_approve,
    "memory_record_get": _handle_memory_record_get,
    "memory_session_summary": _handle_memory_session_summary,
    "memory_reject": _handle_memory_reject,
    "memory_health": _handle_memory_health,
    "memory_reembed_all": _handle_memory_reembed_all,
    "memory_usage_stats": _handle_memory_usage_stats,
    "memory_dashboard_open": _handle_memory_dashboard_open,
    "memory_dashboard_status": _handle_memory_dashboard_status,
    "bookmark_save": _handle_bookmark_save,
    "bookmark_list": _handle_bookmark_list,
    "bookmark_search": _handle_bookmark_search,
    "bookmark_delete": _handle_bookmark_delete,
    "snippet_save": _handle_snippet_save,
    "snippet_list": _handle_snippet_list,
    "snippet_search": _handle_snippet_search,
    "snippet_delete": _handle_snippet_delete,
    "decision_log_save": _handle_decision_log_save,
    "decision_log_get": _handle_decision_log_get,
    "decision_log_list": _handle_decision_log_list,
    "decision_log_update": _handle_decision_log_update,
    "task_create": _handle_task_create,
    "task_list": _handle_task_list,
    "task_get": _handle_task_get,
    "task_update": _handle_task_update,
    "task_complete": _handle_task_complete,
    "task_delete": _handle_task_delete,
    "task_complete_bulk": _handle_task_complete_bulk,
    "task_delete_bulk": _handle_task_delete_bulk,
    "task_search": _handle_task_search,
    "memory_settings_get": _handle_settings_get,
    "memory_settings_update": _handle_settings_update,
    "memory_settings_list": _handle_settings_list,
    "memory_settings_reset": _handle_settings_reset,
    "file_add": _handle_file_add,
    "file_search": _handle_file_search,
    "file_list": _handle_file_list,
    "file_delete": _handle_file_delete,
    "file_delete_path": _handle_file_delete_path,
    "files_clear": _handle_files_clear,
    "files_ingest_directory": _handle_files_ingest_directory,
    "cooccurrence_query": _handle_cooccurrence_query,
    "cooccurrence_neighbors": _handle_cooccurrence_neighbors,
    "cooccurrence_entities_for_uri": _handle_cooccurrence_entities_for_uri,
    "cooccurrence_top_entities": _handle_cooccurrence_top_entities,
    "cooccurrence_stats": _handle_cooccurrence_stats,
    # Agent-friendly tools
    "memory_pin": _handle_memory_pin,
    "memory_context": _handle_memory_context,
    "memory_summarize": _handle_memory_summarize,
    "memory_consolidate": _handle_memory_consolidate,
    "memory_diagnose": _handle_memory_diagnose,
    "memory_boost": _handle_memory_boost,
    "memory_smart_tag": _handle_memory_smart_tag,
    "memory_smart_excerpt": _handle_memory_smart_excerpt,
    # v3.0 sources + system_index
    "source_save": _handle_source_save,
    "source_view": _handle_source_view,
    "source_list": _handle_source_list,
    "source_search": _handle_source_search,
    "source_archive": _handle_source_archive,
    "source_for_memory": _handle_source_for_memory,
    "system_index_view": _handle_system_index_view,
    "system_index_rebuild": _handle_system_index_rebuild,
    # v4.0 LLM cache
    "llm_cache_stats": _handle_llm_cache_stats,
    "llm_cache_clear": _handle_llm_cache_clear,
    "llm_warm_up": _handle_llm_warm_up,
}


def _call_tool_sync(name: str, arguments: dict) -> list[TextContent]:
    """Dispatch + record usage telemetry.

    Every call is timed and recorded in tool_usage. Failure paths are
    recorded as success=0 with the error message. The `_record_usage`
    helper is fail-safe — telemetry never breaks the call path.
    """
    started = time.perf_counter()
    try:
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            raise ValueError(f"unknown tool: {name}")
        payload_obj = handler(arguments)
        result = _text(payload_obj)
        payload = result[0].text if result else None
        mb._record_usage(
            tool=name,
            args=arguments or {},
            started_at=started,
            success=True,
            error=None,
            response_obj=payload,
        )
        return result
    except Exception as e:
        err_str = f"{type(e).__name__}: {e}"
        mb._record_usage(
            tool=name,
            args=arguments or {},
            started_at=started,
            success=False,
            error=err_str,
            response_obj=None,
        )
        return _err(name, arguments or {}, e)


async def main() -> None:
    # Singleton: PID file + parent-death watchdog + WAL checkpoint on exit.
    # The MCP server is stdio-spawned per opencode session, so multiple
    # instances can coexist briefly; the watchdog prevents the zombie
    # accumulation seen in production (3 stale server.py processes after
    # several opencode restarts).
    with Singleton("agent-memory-mcp", db_path=mb.DB_PATH):
        # Warm the MLX worker at startup so the first save isn't slow.
        mb._ensure_embed_worker()
        async with stdio_server() as (read_stream, write_stream):
            await app.run(
                read_stream, write_stream, app.create_initialization_options()
            )


if __name__ == "__main__":
    asyncio.run(main())
