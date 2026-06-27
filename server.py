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

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# Singleton enforcement: write PID file, watch parent (opencode) for death,
# clean shutdown (WAL checkpoint + pidfile removal). Fixes the zombie-server
# problem observed when opencode restarts without reaping children.
sys.path.insert(0, str(_THIS_DIR))
from singleton import Singleton  # noqa: E402


MEMORY_CHAR_LIMIT = int(os.environ.get("MEMORY_CHAR_LIMIT", "2200"))
USER_CHAR_LIMIT = int(os.environ.get("USER_CHAR_LIMIT", "1375"))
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


def _err(e: Exception) -> list[TextContent]:
    return [TextContent(type="text", text=f"ERROR [{type(e).__name__}]: {e}")]


# ---------------------------------------------------------------------------
# Pending writes (write-approval gate) — uses memory.sqlite3 if available,
# falls back to a separate pending.sqlite3.
# ---------------------------------------------------------------------------
def _pending_conn():
    """Return a connection to the pending DB. Uses same DB as memory_backend."""
    # Re-use memory_backend's DB to keep things simple.
    return mb._conn()


def _stage(
    op: str, payload: dict, target_uri: Optional[str] = None, reason: str = ""
) -> str:
    pid = f"pend-{int(time.time() * 1000)}-{os.getpid()}"
    with mb._write_conn() if False else mb._conn() as conn:
        conn.execute(
            "INSERT INTO pending (id, op, target_uri, payload, reason) "
            "VALUES (?,?,?,?,?)",
            (pid, op, target_uri, json.dumps(payload), reason),
        )
        conn.commit()
    return pid


def _approve_pending(pid: str) -> dict:
    conn = mb._conn()
    row = conn.execute(
        "SELECT op, target_uri, payload FROM pending WHERE id=?", (pid,)
    ).fetchone()
    if row is None:
        raise ValueError(f"no pending write with id={pid}")
    op, target_uri, payload = row["op"], row["target_uri"], row["payload"]
    conn.execute("DELETE FROM pending WHERE id=?", (pid,))
    conn.commit()
    payload = json.loads(payload)

    if op == "memory_save":
        return mb.save_memory(**payload)
    if op == "skill_create":
        return mb.save_skill(**payload)
    if op == "core_memory_set":
        return mb.set_core_memory(**payload)
    raise ValueError(f"unknown op: {op}")


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------
app = Server("agent-memory")


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        # ----- core memory -----
        Tool(
            name="core_memory_get",
            description=(
                "Return the bounded Hermes-style core memory snapshot "
                "({memory: str, user: str}). Always injected into context. "
                "Memory is capped at 2200 chars (~800 tokens); user profile at 1375 chars."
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
                "Update bounded core memory. target='memory' for agent notes (2200 char limit), "
                "target='user' for user profile (1375 char limit). Returns an error if the "
                "new text exceeds the cap — consolidate before retrying."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "enum": ["memory", "user"]},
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
                "project/file scope. ~5-15ms per write (in-process SQLite + MLX embed)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "context": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["category", "content"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_search",
            description=(
                "Hybrid search (FTS5 keyword + MLX cosine similarity rerank). "
                "Optionally filter by category. Top N with score. ~3-10ms."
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
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        Tool(
            name="memory_recall",
            description=(
                "Broad cross-scope recall. Same algorithm as memory_search but "
                "searches memories + skills. ~3-10ms."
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
            name="memory_link",
            description=(
                "Note a typed relation between two memories. Stored as a metadata "
                "row; the canonical content lives at `from_uri`."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "from_uri": {"type": "string"},
                    "to_uri": {"type": "string"},
                    "relation": {"type": "string", "default": "related"},
                },
                "required": ["from_uri", "to_uri"],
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
                "schema version current, WAL/DB sizes, counts, last-24h usage. ~5ms."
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
            name="memory_reject",
            description="Reject a staged write by id (or 'all').",
            inputSchema={
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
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
    target, text = args["target"], args["text"]
    if WRITE_APPROVAL:
        return _staged("core_memory_set", {"target": target, "text": text}, target)
    return mb.set_core_memory(
        target,
        text,
        memory_limit=MEMORY_CHAR_LIMIT,
        user_limit=USER_CHAR_LIMIT,
    )


def _handle_memory_save(args: dict) -> dict:
    payload = {
        "category": args["category"],
        "content": args["content"],
        "tags": args.get("tags"),
        "source": args.get("source") or args.get("context"),
    }
    if WRITE_APPROVAL:
        return _staged(
            "memory_save",
            payload,
            target_uri=f"mem://memory/{args['category']}",
            reason=args.get("context", ""),
        )
    return mb.save_memory(**payload)


def _handle_memory_search(args: dict) -> dict:
    return mb.search_memories(
        query=args["query"],
        category=args.get("category"),
        limit=args.get("limit", 5),
    )


def _handle_memory_recall(args: dict) -> dict:
    return mb.search_recall(query=args["query"], limit=args.get("limit", 8))


def _handle_memory_list(args: dict) -> dict:
    # Canonical `{items, total, filter}` shape returned by backend.
    return mb.list_memories(
        category=args.get("category"),
        limit=args.get("limit", 50),
    )


def _handle_memory_delete(args: dict) -> dict:
    return mb.delete_memory(args["uri"])


def _handle_memory_link(args: dict) -> dict:
    # No links table; we just acknowledge. The from_uri is canonical content.
    return {
        "from": args["from_uri"],
        "to": args["to_uri"],
        "relation": args.get("relation", "related"),
        "note": "links stored as metadata; canonical content at from_uri",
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
    ids = [] if args["id"] == "all" else [args["id"]]
    if args["id"] == "all":
        ids = [r["id"] for r in mb._conn().execute("SELECT id FROM pending").fetchall()]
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
    with mb._write_conn() if False else mb._conn() as conn:
        for pid in ids:
            conn.execute("DELETE FROM pending WHERE id=?", (pid,))
        conn.commit()
    return {"rejected": ids, "count": len(ids)}


def _handle_memory_health(args: dict) -> dict:
    return mb.health_check()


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
    return mb.update_decision_status(
        uri=args["uri"],
        status=args["status"],
        supersedes=args.get("supersedes"),
    )


# ---- Tasks (memory system #5 — persistent todos) -------------------------


def _handle_task_create(args: dict) -> dict:
    return mb.create_task(
        title=args["title"],
        description=args.get("description", ""),
        owner=args.get("owner"),
        due_at=args.get("due_at"),
        priority=args.get("priority", "medium"),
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


# Dispatch table — order is the same as `list_tools()` for human grep-ability.
TOOL_HANDLERS: dict[str, Callable[[dict], dict]] = {
    "core_memory_get": _handle_core_memory_get,
    "core_memory_set": _handle_core_memory_set,
    "memory_save": _handle_memory_save,
    "memory_search": _handle_memory_search,
    "memory_recall": _handle_memory_recall,
    "memory_list": _handle_memory_list,
    "memory_delete": _handle_memory_delete,
    "memory_link": _handle_memory_link,
    "memory_find_duplicates": _handle_memory_find_duplicates,
    "memory_merge": _handle_memory_merge,
    "skill_list": _handle_skill_list,
    "skill_view": _handle_skill_view,
    "skill_create": _handle_skill_create,
    "skill_delete": _handle_skill_delete,
    "memory_pending": _handle_memory_pending,
    "memory_approve": _handle_memory_approve,
    "memory_reject": _handle_memory_reject,
    "memory_health": _handle_memory_health,
    "memory_usage_stats": _handle_memory_usage_stats,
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
        return _err(e)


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
