"""GET /api/system-index — system index for session-start orientation.

v3.0 endpoint. Returns a lightweight catalog of the top items in each
(category, epistemic_state) bucket — the LLM reads this once per
session to know what's in memory without loading hundreds of items.

Auto-rebuilds if stale (>24h). Pass force_rebuild=true to skip the
staleness check.
"""

from ov_mcp.systems.system_index import view, build_index


def handle(req, params):
    return view(
        category=req["query"].get("category"),
        force_rebuild=req["query"].get("force_rebuild", "false") == "true",
    )


def handle_rebuild(req, params):
    return build_index(trigger="manual")


def register(router):
    router.get("/api/system-index", handle)
    router.post("/api/system-index/rebuild", handle_rebuild)
