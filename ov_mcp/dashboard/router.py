"""Declarative router for the dashboard.

Routes are registered with `router.add(method, pattern, handler)` where
pattern may contain `:name` path parameters. Patterns are compiled to
regex once at registration time.

Handler signature: `handler(req, params) -> dict | bytes`
- `req` is a dict with: method, path, query (dict), body (parsed JSON or raw bytes), headers
- `params` is a dict of extracted path params
- Return value: dict → JSON response, bytes → raw response, None → empty 204
- Raise `HTTPError(status, message)` to short-circuit with a custom error

Example:
    router = Router()
    router.add("GET", "/api/tasks/:uri", tasks.handle_get)
    router.add("POST", "/api/tasks", tasks.handle_create)
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# Pattern: literal segments + :name for params
# e.g. /api/memory/:uri → matches /api/memory/foo
# Captures go into the params dict by name.
_PARAM = re.compile(r":([a-zA-Z_][a-zA-Z0-9_]*)")
_LITERAL = re.compile(r"^[a-zA-Z0-9_/.-]+$")


class HTTPError(Exception):
    """Raise from a handler to short-circuit with a custom HTTP error."""

    def __init__(self, status: int, message: str, code: Optional[str] = None):
        self.status = status
        self.message = message
        self.code = code or _status_to_code(status)
        super().__init__(message)


class Route:
    __slots__ = ("method", "pattern", "regex", "param_names", "handler")

    def __init__(self, method: str, pattern: str, handler: Callable):
        self.method = method.upper()
        self.pattern = pattern
        self.param_names: List[str] = []
        self.regex = self._compile(pattern)
        self.handler = handler

    def _compile(self, pattern: str) -> re.Pattern:
        parts = []
        for segment in pattern.split("/"):
            if not segment:
                continue
            m = _PARAM.fullmatch(segment)
            if m:
                self.param_names.append(m.group(1))
                parts.append(r"(.+?)")  # greedy path param captures multiple segments
            elif _LITERAL.match(segment):
                parts.append(re.escape(segment))
            else:
                # Allow wildcards
                if "*" in segment:
                    parts.append(re.escape(segment).replace(r"\*", ".*"))
                    self.param_names.append("__wildcard")
                else:
                    raise ValueError(f"Invalid route segment: {segment!r}")
        regex = "^/" + "/".join(parts) + "/?$"
        return re.compile(regex)

    def match(self, method: str, path: str) -> Optional[Dict[str, str]]:
        if method.upper() != self.method:
            return None
        m = self.regex.match(path.rstrip("/") or "/")
        if not m:
            return None
        return dict(zip(self.param_names, m.groups()))


class Router:
    """A tiny route registry."""

    def __init__(self):
        self._routes: List[Route] = []

    def add(self, method: str, pattern: str, handler: Callable) -> "Router":
        self._routes.append(Route(method, pattern, handler))
        return self

    def get(self, pattern: str, handler: Callable) -> "Router":
        return self.add("GET", pattern, handler)

    def post(self, pattern: str, handler: Callable) -> "Router":
        return self.add("POST", pattern, handler)

    def put(self, pattern: str, handler: Callable) -> "Router":
        return self.add("PUT", pattern, handler)

    def patch(self, pattern: str, handler: Callable) -> "Router":
        return self.add("PATCH", pattern, handler)

    def delete(self, pattern: str, handler: Callable) -> "Router":
        return self.add("DELETE", pattern, handler)

    def resolve(
        self, method: str, path: str
    ) -> Tuple[Optional[Callable], Dict[str, str]]:
        """Find the first matching route. Returns (handler, params) or (None, {})."""
        for route in self._routes:
            params = route.match(method, path)
            if params is not None:
                return route.handler, params
        return None, {}

    def routes(self) -> List[Tuple[str, str, Callable]]:
        """List all (method, pattern, handler) for introspection."""
        return [(r.method, r.pattern, r.handler) for r in self._routes]


# ── HTTP status text ─────────────────────────────────────────────────────
_STATUS_TEXT = {
    200: "OK",
    201: "Created",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


def _status_to_code(status: int) -> str:
    return _STATUS_TEXT.get(status, "Error").upper().replace(" ", "_")


# ── Method-not-allowed helper ────────────────────────────────────────────
def allowed_methods_for(router: Router, path: str) -> List[str]:
    """Return list of HTTP methods that have a route for this path."""
    methods = []
    for route in router._routes:
        if route.match("GET", path)[0] is not None or route.regex.match(
            path.rstrip("/") or "/"
        ):
            methods.append(route.method)
    return sorted(set(methods))
