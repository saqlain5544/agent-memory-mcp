"""JSON response helpers — keep handlers small.

Handlers return dicts; this module shapes them into HTTP responses with
the right status, content-type, and JSON encoding.

Convention:
  - Return dict for success → 200 OK, JSON body
  - Return (dict, status) tuple for non-200 success (e.g., 201 Created)
  - Raise HTTPError(status, message) for client errors
  - Return None for 204 No Content
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any, Optional, Tuple, Union

from ov_mcp.dashboard.router import HTTPError

ResponseData = Union[None, dict, list, str, bytes, Tuple[Any, int]]


def send(handler: BaseHTTPRequestHandler, data: ResponseData) -> None:
    """Write a JSON or raw response from a handler."""
    status = 200
    body: bytes

    if data is None:
        handler.send_response(204)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return

    if isinstance(data, tuple):
        data, status = data

    if isinstance(data, bytes):
        body = data
        handler.send_response(status)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.end_headers()
        handler.wfile.write(body)
        return

    body = json.dumps(data, default=str).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def ok(data: Any = None, status: int = 200) -> ResponseData:
    """Return success response. `ok()` with no args → {}."""
    if data is None:
        return {}, status
    return data, status


def created(data: dict) -> ResponseData:
    """201 Created."""
    return data, 201


def bad_request(message: str, code: Optional[str] = None) -> None:
    raise HTTPError(400, message, code)


def not_found(message: str = "Not found", code: Optional[str] = None) -> None:
    raise HTTPError(404, message, code)


def server_error(message: str, code: Optional[str] = None) -> None:
    raise HTTPError(500, message, code)


def safe_call(handler_fn, *args, **kwargs) -> ResponseData:
    """Wrap a handler call with error catching. Returns dict with 'error' on failure."""
    try:
        return handler_fn(*args, **kwargs)
    except HTTPError:
        raise  # let it bubble up
    except Exception as e:
        return {"error": "internal_error", "detail": str(e)[:200]}
