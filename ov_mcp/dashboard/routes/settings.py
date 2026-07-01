"""GET /api/settings, POST /api/settings — configuration."""

from ov_mcp.dashboard import responses


def _coerce(value, default):
    """Coerce a string value to the type of `default`."""
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.lower() in ("true", "1", "yes", "on")
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def handle_get(req, params):
    try:
        from ov_mcp.systems import settings as _s

        return responses.ok({"settings": _s.get()})
    except Exception as e:
        return responses.ok({"settings": {}, "error": str(e)[:200]})


def handle_update(req, params):
    from ov_mcp.dashboard.router import HTTPError

    body = req.get("body") or {}
    key = body.get("key", "")
    value = body.get("value")
    if not key:
        responses.bad_request("key required")
    try:
        from ov_mcp.systems import settings as _s

        current = _s.get()
        if key not in current:
            responses.bad_request(f"unknown key: {key}", code="UNKNOWN_KEY")
        coerced = _coerce(value, current[key])
        result = _s.update("global", {key: coerced})
        return responses.ok(
            {"key": key, "value": coerced, "saved": True, "result": result}
        )
    except HTTPError:
        raise
    except Exception as e:
        responses.server_error(str(e)[:200])


def register(router):
    router.get("/api/settings", handle_get)
    router.post("/api/settings", handle_update)
