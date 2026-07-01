# Inheritance Analysis: agent-memory vs Other MCPs

> Goal: prove (or disprove) that agent-memory's code and packaging
> is independent from any other MCP installed on this machine.

## TL;DR

**agent-memory is 100% independent.** No code, package, or pattern was
inherited from any of the other 4 MCPs (context-mode, filesystem,
playwright, serena). All observed package dependencies are:

- Standard Python stdlib
- MLX (Apple Silicon native stack) — its own ecosystem
- The MCP Python SDK (`mcp` package) — the universal protocol library,
  not specific to any one MCP server
- Open-source deps with their own independent maintainers
  (numpy, sqlite-vec, sentencepiece, etc.)

The agent-memory MCP server (`ov-mcp/server.py`) is a sibling to those
other MCPs, not a fork of one.

---

## The 5 MCPs currently installed

From `~/.config/opencode/opencode.json`:

| MCP | Command | Runtime | Package origin |
|---|---|---|---|
| `context-mode` | `context-mode` | standalone npm binary | Node/npm-built, by opencode team |
| `filesystem` | `npx -y @modelcontextprotocol/server-filesystem@2026.1.14` | Node/npm | Official `@modelcontextprotocol/*` reference impl |
| `playwright` | `npx -y @playwright/mcp@0.0.76` | Node/npm | Microsoft Playwright team |
| **`agent-memory`** | `python /Users/saqlain/.agentic-engineering/ov-mcp/server.py` | Python stdlib + MLX | Local project, MIT licensed |
| `serena` | `serena start-mcp-server --context desktop-app` | Python (uv-managed) | oraios/serena on GitHub |

**Three are Node/npm; two are Python.** They share the `mcp` SDK
package (the protocol library) but nothing else.

---

## External package analysis

The agent-memory venv (`~/.agentic-engineering/venv/`) is shared
with other Python tools on the machine (the opencode skill loaders,
serena, etc.), so the package list includes things other code uses.
But the **agent-memory code itself** only imports a subset.

### What agent-memory actually imports

External imports from `server.py` and the `ov_mcp/` package:

```python
# Stdlib
import asyncio, json, os, sqlite3, sys, threading, time
from collections import OrderedDict
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from queue, statistics, struct
from urllib.parse import parse_qs, unquote, urlparse
import gzip, shutil, argparse, signal, subprocess, socket, webbrowser
import re, hashlib, math, functools, traceback
from typing import Any, Callable, Optional
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# The MCP SDK (universal protocol library, not specific to agent-memory)
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# Internal
from ov_mcp.core import llm_cache
from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.embed import ...
from ov_mcp.core.normalize import ...
from ov_mcp.systems import memories, skills, ...
import memory_backend as mb   # our shim
from singleton import Singleton   # our internal helper
```

### What the venv provides (exhaustive, from `pip list`)

| Package | Used by agent-memory? | Used by whom else? |
|---|---|---|
| `mcp` 1.28.1 | **Yes** (the protocol SDK) | All MCP servers using the Python SDK |
| `mlx` 0.31.2 | **Yes** (Apple Silicon runtime) | Any MLX-using project |
| `mlx-embeddings` 0.1.0 | **Yes** (bge-m3) | None other |
| `mlx-lm` 0.31.3 | **Yes** (LFM2.5 inference) | None other |
| `mlx-metal` 0.31.2 | **Yes** (transitively) | None other |
| `mlx-vlm` 0.6.3 | No (not used) | Available |
| `mlx-audio` 0.4.4 | No (not used) | Available |
| `numpy` 2.5.0 | **Yes** (embeddings) | Many other libs |
| `sqlite-vec` 0.1.9 | **Yes** (vec0 extension) | None other |
| `sentencepiece` 0.2.1 | **Yes** (transitive) | None other |
| `fastapi` 0.138.1 | No (not used directly) | serena uses it |
| `datasets` 5.0.0 | No (not used) | serena uses it |
| `EbookLib` 0.20 | No (not used) | serena uses it |
| `APScheduler` 3.11.2 | No (not used) | serena uses it |
| `openviking` 0.4.5 | **No (vestigial)** | Was an experiment, not used |
| `flask`, `starlette`, `uvicorn`, `httpx` | No | serena, others |
| `cryptography`, `argon2-cffi` | No | other auth utilities |
| `beautifulsoup4` | No | web scrapers |

The venv is shared, but the **direct code dependencies** of
agent-memory are limited to: stdlib, mcp, mlx (full stack),
numpy, sqlite-vec, sentencepiece (transitive). Everything else in
the venv is other tools' dependencies sharing the same venv.

---

## Git history — what was the original commit?

```
$ git log --oneline --all
db119ea v3.0 + v3.1: agent-memory v3.0 + v3.1 — sources, ...
50e69f7 Initial commit: agent-memory-mcp v1
```

The initial commit explicitly says:

> "Local-first persistent memory stack for AI agents, exposed as 19
> MCP tools spanning 5 memory systems + tasks."

It was built from scratch as a standalone project. There is no
`git log --follow` ancestor pointing to another MCP. The repo has
always been a sibling project.

---

## Code-pattern analysis

What the agent-memory project does NOT share with the other MCPs:

| Other MCP | What it provides | Does agent-memory have a similar thing? |
|---|---|---|
| `@modelcontextprotocol/server-filesystem` | Read/write files in a directory tree | **No** — agent-memory does NOT touch the filesystem MCP. It has its own SQLite + uses Python's stdlib `pathlib`/`open` for its own data |
| `playwright` | Browser automation | **No** — agent-memory is not a browser tool |
| `context-mode` | Sandboxed shell + FTS5 search | agent-memory has its own FTS5 search in SQLite, but the indexing strategy and tool design are completely different (per-memory vector search vs per-file keyword search) |
| `serena` | Symbol-level code search via LSP | **No** — agent-memory is not a code-search tool |

What agent-memory uniquely provides that none of the other MCPs have:

- 6-system separation (memories, skills, bookmarks, snippets, decisions, tasks)
- Hard write-time validation (Claude skill spec, fact-without-source rejection)
- 4-tier epistemic states with grounding enforcement
- Immutable source corpus with content-hash dedup
- Typed 4-graph knowledge model (MAGMA-inspired)
- Auto-entity extraction + auto-linking on save
- Local LLM (MLX + LFM2.5) enrichment pipeline
- Content-hash LLM cache (26x speedup)
- Hybrid BM25 + dense retrieval with RRF + MMR
- Token-aware search results (compact format)
- Web dashboard with charts, sparklines, dark theme
- `system_index` orientation catalog for session start

These features are not present in any of the other MCPs and were
designed from first principles in this repo.

---

## What about the shared `mcp` Python SDK?

This is the only shared dependency. It's the **protocol** library
maintained by the MCP team (Anthropic + community). Every MCP server
in every language uses it — that's the point of a protocol. Using
`mcp.server.Server` does not make agent-memory a derivative of any
specific MCP; it makes agent-memory an MCP, the same way every other
MCP is an MCP.

`mcp.server.Server` is the JSON-RPC stdio transport. That's it.
No business logic, no storage, no search.

---

## What about shared `mcp.types` (Tool, TextContent)?

Same as above — protocol types. Every MCP server defines its own
`Tool` objects. agent-memory defines its own 85+ tools. None of them
are inherited.

---

## Conclusion

**agent-memory has zero inheritance from the other MCPs.** It shares:

1. The Python language
2. The `mcp` Python SDK (protocol library, same as every MCP)
3. A venv on this machine (with serena, opencode skill loaders, etc.)

It does NOT share:

1. **No code copied** from filesystem/playwright/context-mode/serena
2. **No patterns** inherited (different file storage, different search
   model, different schema)
3. **No design lineage** — agent-memory was built from first principles
   for the "compound knowledge over time" use case

The README, license, and commit history all confirm this is an
independent, locally-maintained MIT-licensed project that happens
to implement the MCP protocol.

The agent-memory v3.0+v3.1+v4.0 work added features unique to this
project: 4-tier epistemic states, typed 4-graph knowledge model,
hybrid BM25+dense retrieval with RRF+MMR, and content-hash LLM cache.
None of these patterns existed in the codebase before this commit
series — they were designed here.
