"""Dashboard HTTP server — declarative router + thin handler.

Architecture:
  - Each route module exposes `register(router)` which adds its endpoints
  - `DashboardHandler.dispatch(req)` looks up the route and calls the handler
  - Handlers return dicts (success), raise HTTPError (client errors), or
    return None (204)

Public API (unchanged):
  - start_dashboard(port, open_browser=False) -> dict
  - stop_dashboard() -> dict
  - dashboard_status() -> dict
  - DashboardServer (class)

Port: 7861, zero external deps.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ov_mcp.dashboard.router import HTTPError, Router
from ov_mcp.dashboard import responses

# ── Globals ───────────────────────────────────────────────────────────────
_server: Optional[HTTPServer] = None
_server_thread: Optional[threading.Thread] = None
_server_lock = threading.Lock()
_started_at: float = 0.0
_pid_file: str = ""
DEFAULT_PORT = 7861

# ── Template loader ──────────────────────────────────────────────────────
_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "templates", "index.html")
_STATIC_ROOT = os.path.join(os.path.dirname(__file__), "static")


def _load_template() -> bytes:
    """Load the SPA HTML template from disk."""
    with open(_TEMPLATE_PATH) as f:
        return f.read().encode()


_TEMPLATE = _load_template()

# ── Router ────────────────────────────────────────────────────────────────
_router = Router()


def _register_all_routes() -> None:
    """Register every dashboard endpoint. Lazy-imported so each module is
    loaded only once and only when the dashboard starts."""
    from ov_mcp.dashboard.routes import (
        bookmarks,
        decisions,
        entities,
        llm as llm_route,
        memories,
        metadata,
        overview,
        search,
        settings,
        skills,
        snippets,
        sources,
        system_index,
        tasks,
        links,
    )

    # ── Built-in handlers ────────────────────────────────────────────────
    _router.get("/static/:rest", _serve_static_handler)
    _router.get("/", _serve_spa_handler)
    _router.get("/api/health", _health_handler)

    # ── Domain endpoints ────────────────────────────────────────────────
    overview.register(_router)
    memories.register(_router)
    skills.register(_router)
    bookmarks.register(_router)
    snippets.register(_router)
    decisions.register(_router)
    tasks.register(_router)
    settings.register(_router)
    llm_route.register(_router)
    search.register(_router)
    metadata.register(_router)
    sources.register(_router)
    system_index.register(_router)
    entities.register(_router)
    links.register(_router)


# ── Static + SPA serving ─────────────────────────────────────────────────
def _serve_static_handler(req, params):
    """Serve a static file from the static directory."""
    rest = params.get("rest", "")
    safe = os.path.normpath(rest).lstrip(os.sep)
    if safe.startswith("..") or os.path.isabs(safe):
        responses.not_found("Invalid path")
    full = os.path.join(_STATIC_ROOT, safe)
    if not os.path.isfile(full):
        responses.not_found(f"No such file: {safe}")
    ext = os.path.splitext(full)[1].lower()
    mime = {
        ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".json": "application/json",
        ".woff2": "font/woff2",
    }.get(ext, "application/octet-stream")
    with open(full, "rb") as f:
        body = f.read()
    return (body, 200, mime)


def _serve_spa_handler(req, params):
    """Return the SPA template bytes."""
    return (_TEMPLATE, 200, "text/html; charset=utf-8")


def _health_handler(req, params):
    return responses.ok({"status": "ok", "uptime": _uptime()})


# ── Request handler ──────────────────────────────────────────────────────
class DashboardHandler(BaseHTTPRequestHandler):
    """Dispatch HTTP requests to the registered router."""

    def log_message(self, format, *args):
        pass  # silent

    # ── Entry points ────────────────────────────────────────────────────
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_PATCH(self):
        self._dispatch("PATCH")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS"
        )
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ── Dispatch ────────────────────────────────────────────────────────
    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = (
            {k: v[0] for k, v in parse_qs(parsed.query).items()} if parsed.query else {}
        )
        body = self._read_body() if method in ("POST", "PUT", "PATCH") else None

        req = {
            "method": method,
            "path": path,
            "query": query,
            "body": body,
            "headers": dict(self.headers),
        }

        handler_fn, params = _router.resolve(method, path)

        # SPA catch-all: any non-API path returns the template
        if handler_fn is None and (path == "/" or not path.startswith("/api")):
            handler_fn, params = _serve_spa_handler, {}

        if handler_fn is None:
            responses.send(
                self,
                (
                    {"error": "not_found", "detail": f"No route for {method} {path}"},
                    404,
                ),
            )
            return

        try:
            result = handler_fn(req, params)
        except HTTPError as e:
            responses.send(self, ({"error": e.code, "detail": e.message}, e.status))
            return
        except Exception as e:
            responses.send(
                self, ({"error": "internal_error", "detail": str(e)[:200]}, 500)
            )
            return

        # Special case: tuple with (data, status, mime) for raw bytes
        if (
            isinstance(result, tuple)
            and len(result) == 3
            and isinstance(result[0], bytes)
        ):
            body_bytes, status, mime = result
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)
            return

        responses.send(self, result)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length == 0:
            return None
        raw = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        if "application/json" in ctype:
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {
                    "_raw": raw.decode("utf-8", errors="replace"),
                    "_parse_error": True,
                }
        return raw


# ── Server lifecycle ──────────────────────────────────────────────────────
def _uptime() -> str:
    if not _started_at:
        return "0s"
    secs = int(time.time() - _started_at)
    if secs < 60:
        return f"{secs}s"
    mins, secs = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {secs}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins}m"


def _check_port(port: int = DEFAULT_PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect(("127.0.0.1", port))
            return True
        except (ConnectionRefusedError, OSError):
            return False


def _kill_port(port: int = DEFAULT_PORT) -> bool:
    try:
        result = subprocess.run(
            ["lsof", "-ti", f":{port}"], capture_output=True, text=True, timeout=5
        )
        pids = result.stdout.strip().split()
        if not pids:
            return False
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        return True
    except Exception:
        return False


class DashboardServer:
    """Static facade around the dashboard server lifecycle."""

    @staticmethod
    def start(port: int = DEFAULT_PORT) -> bool:
        global _server, _server_thread, _started_at, _pid_file
        with _server_lock:
            if _server is not None:
                return False
            _register_all_routes()
            _server = HTTPServer(("127.0.0.1", port), DashboardHandler)
            _server_thread = threading.Thread(target=_server.serve_forever, daemon=True)
            _server_thread.start()
            _started_at = time.time()
            _pid_file = os.path.expanduser("~/.agentic-engineering/dashboard.pid")
            with open(_pid_file, "w") as f:
                f.write(str(os.getpid()))
        return True

    @staticmethod
    def stop() -> bool:
        global _server, _server_thread
        with _server_lock:
            if _server is None:
                return False
            _server.shutdown()
            _server.server_close()
            _server = None
            _server_thread = None
        if _pid_file and os.path.exists(_pid_file):
            try:
                os.remove(_pid_file)
            except OSError:
                pass
        return True

    @staticmethod
    def status() -> dict:
        running = _server is not None or _check_port()
        port = _server.server_address[1] if _server else DEFAULT_PORT
        return {
            "running": running,
            "port": port,
            "uptime": _uptime() if running else "0s",
            "url": f"http://localhost:{port}",
        }

    @staticmethod
    def open_browser():
        webbrowser.open(
            f"http://localhost:{_server.server_address[1] if _server else DEFAULT_PORT}"
        )


def start_dashboard(port: int = DEFAULT_PORT, open_browser: bool = False) -> dict:
    ok = DashboardServer.start(port)
    if ok and open_browser:
        DashboardServer.open_browser()
    return DashboardServer.status()


def stop_dashboard() -> dict:
    was_running = False
    if _server is not None:
        was_running = True
        DashboardServer.stop()
    if _check_port():
        _kill_port()
        was_running = True
    return {"stopped": was_running, "running": _check_port()}


def dashboard_status() -> dict:
    running = _server is not None or _check_port()
    port = _server.server_address[1] if _server else DEFAULT_PORT
    return {
        "running": running,
        "port": port,
        "uptime": _uptime() if running else "0s",
        "url": f"http://localhost:{port}",
    }
