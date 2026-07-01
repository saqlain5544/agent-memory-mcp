"""GET /api/llm — LLM model health."""

from ov_mcp.dashboard import responses


def handle(req, params):
    try:
        from ov_mcp.core.llm import model_health

        return responses.ok(model_health())
    except Exception as e:
        return responses.ok(
            {"model": "unavailable", "available": False, "error": str(e)[:100]}
        )


def register(router):
    router.get("/api/llm", handle)
