"""Agent-Memory Web Dashboard.

Serves a rich single-page dashboard on port 7861 with:
- Overview stats (counts, sizes, health)
- Memory browser with search/filter
- Skills, bookmarks, snippets, decisions viewers
- Task board with status/priority filters
- Settings manager
- LLM health monitor
- Cross-system search (FTS5 + LIKE across all 6 systems)
- Metadata: memory access patterns, recall frequency
"""

from ov_mcp.dashboard.server import (
    DashboardServer,
    DEFAULT_PORT,
    start_dashboard,
    stop_dashboard,
    dashboard_status,
)

__all__ = [
    "DashboardServer",
    "DEFAULT_PORT",
    "start_dashboard",
    "stop_dashboard",
    "dashboard_status",
]
