"""Canonical response shape helpers — single source of truth.

Every public function in ov_mcp should emit one of these shapes so callers
(LLM agents, scripts, dashboards) can rely on stable field names.

Shape registry
--------------
- **Single item (create/save/update)**: `{type, uri, created_at, updated_at, updated, ...}`
- **List**: `{items, total, filter}` (filter echoes back what was filtered on)
- **Search**: `{items, total, query, took_ms}`
- **Get by id**: `{uri, found, data}`
- **Delete**: `{uri, status, deleted_at}`
- **Error**: `{error, uri?, hint?}`

See `docs/MCP_API.md` for the full canonical reference and examples.
"""

from __future__ import annotations

import time
from typing import Any, Literal, Optional


_TypeLiteral = Literal[
    "memory", "skill", "bookmark", "snippet", "decision", "task", "file", "file_chunk"
]


def shape_item(
    *,
    type_: _TypeLiteral,
    uri: str,
    created_at: float,
    updated: bool = False,
    **fields: Any,
) -> dict:
    """Canonical single-item shape returned by create/save/update handlers.

    Always includes type, uri, created_at, updated_at, updated.
    Type-specific fields are passed via **fields.
    """
    return {
        "type": type_,
        "uri": uri,
        "created_at": created_at,
        "updated_at": created_at,  # overwritten below when known
        "updated": updated,
        **fields,
    }


def shape_list(
    items: list[dict],
    *,
    total: Optional[int] = None,
    filter: Optional[dict] = None,
) -> dict:
    """Canonical list shape: `{items, total, filter}`."""
    return {
        "items": list(items),
        "total": total if total is not None else len(items),
        "filter": filter or {},
    }


def shape_search(
    items: list[dict],
    *,
    query: str,
    took_ms: float,
    total: Optional[int] = None,
) -> dict:
    """Canonical search shape: `{items, total, query, took_ms}`."""
    return {
        "items": list(items),
        "total": total if total is not None else len(items),
        "query": query,
        "took_ms": round(took_ms, 3),
    }


def shape_get(uri: str, data: Optional[dict]) -> dict:
    """Canonical get-by-id shape: `{uri, found, data}`."""
    return {"uri": uri, "found": data is not None, "data": data}


def shape_delete(uri: str, *, status: str = "archived") -> dict:
    """Canonical delete shape: `{uri, status, deleted_at}`."""
    return {"uri": uri, "status": status, "deleted_at": time.time()}


def shape_error(
    error: Exception,
    *,
    uri: Optional[str] = None,
    hint: Optional[str] = None,
) -> dict:
    """Canonical error shape: `{error, uri?, hint?}`."""
    out = {"error": f"{type(error).__name__}: {error}"}
    if uri:
        out["uri"] = uri
    if hint:
        out["hint"] = hint
    return out
