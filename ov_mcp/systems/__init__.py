"""Memory system registry — re-export every public function for `from ov_mcp import X`.

Each system has a CRUD-style interface:
    save(...)      create or update
    list_all(...)  canonical list shape `{items, total, filter}`
    search(...)    canonical search shape `{items, total, query, took_ms}`
    get(...)       canonical `{uri, found, data}`
    delete(...)    canonical `{uri, status, deleted_at}`
"""

from ov_mcp.systems.bookmarks import delete as bookmark_delete
from ov_mcp.systems.bookmarks import list_all as bookmark_list
from ov_mcp.systems.bookmarks import save as bookmark_save
from ov_mcp.systems.bookmarks import search as bookmark_search
from ov_mcp.systems.cross_search import search_recall as memory_recall
from ov_mcp.systems.decisions import (
    get as decision_log_get,
    list_all as decision_log_list,
    save as decision_log_save,
    search as decision_log_search,
    update_status as decision_log_update,
)
from ov_mcp.systems.memories import (
    delete_memory,
    find_duplicates,
    get_core_memory,
    get_core_memory_full,
    list_recent as list_memories,
    merge_duplicates,
    save as save_memory,
    search as search_memories,
    set_core_memory,
)
from ov_mcp.systems.patterns import list_patterns as list_capture_patterns
from ov_mcp.systems.skills import (
    delete as skill_delete,
    list_all as skill_list,
    save as skill_create,
    search as search_skills,
    view as skill_view,
)
from ov_mcp.systems.snippets import (
    delete as snippet_delete,
    list_all as snippet_list,
    save as snippet_save,
    search as snippet_search,
)
from ov_mcp.systems.tasks import (
    create as task_create,
    delete as task_delete,
    get as task_get,
    list_all as task_list,
    update as task_update,
)

__all__ = [
    # memories
    "save_memory",
    "search_memories",
    "list_memories",
    "memory_delete",
    "find_duplicates",
    "merge_duplicates",
    "memory_recall",
    "get_core_memory",
    "get_core_memory_full",
    "set_core_memory",
    # skills
    "skill_list",
    "skill_view",
    "skill_create",
    "skill_delete",
    "search_skills",
    # bookmarks
    "bookmark_save",
    "bookmark_list",
    "bookmark_search",
    "bookmark_delete",
    # snippets
    "snippet_save",
    "snippet_list",
    "snippet_search",
    "snippet_delete",
    # decisions
    "decision_log_save",
    "decision_log_get",
    "decision_log_list",
    "decision_log_update",
    "decision_log_search",
    # tasks
    "task_create",
    "task_list",
    "task_get",
    "task_update",
    "task_delete",
    # patterns (cross-cutting)
    "list_capture_patterns",
]
