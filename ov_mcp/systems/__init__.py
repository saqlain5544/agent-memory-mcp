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
from ov_mcp.systems.cooccurrence import (
    clear_uri as cooccurrence_clear_uri,
    entities_for_uri as cooccurrence_entities_for_uri,
    neighbors as cooccurrence_neighbors,
    query as cooccurrence_query,
    record as cooccurrence_record,
    stats as cooccurrence_stats,
    top_entities as cooccurrence_top_entities,
)
from ov_mcp.systems.files import (
    add as file_add,
    clear as files_clear,
    delete as file_delete,
    delete_path as file_delete_path,
    ingest_directory as files_ingest_directory,
    list_all as file_list,
    search as file_search,
)
from ov_mcp.systems.cross_search import search_recall as memory_recall
from ov_mcp.systems.cross_search import (
    search_recall_rewritten as memory_recall_rewritten,
)
from ov_mcp.systems.decisions import (
    get as decision_log_get,
    list_all as decision_log_list,
    save as decision_log_save,
    search as decision_log_search,
    update_status as decision_log_update,
)
from ov_mcp.systems.settings import (
    get as settings_get,
    update as settings_update,
    list_scopes as settings_list_scopes,
    reset as settings_reset,
)
from ov_mcp.systems.query_rewrite import rewrite_query as query_rewrite
from ov_mcp.systems.memories import (
    decay_memories,
    delete_bulk as memory_delete_bulk,
    delete_memory,
    boost,
    consolidate,
    diagnose,
    get_context,
    pin,
    summarize_neighborhood,
    importance_score,
    context_prune,
    search_decomposed,
    find_duplicates,
    get_core_memory,
    get_core_memory_full,
    list_recent as list_memories,
    merge_duplicates,
    save as save_memory,
    search as search_memories,
    hybrid_search_v4,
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
    complete_bulk as task_complete_bulk,
    create as task_create,
    delete as task_delete,
    delete_bulk as task_delete_bulk,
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
    "decay_memories",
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
    "task_complete_bulk",
    "task_delete_bulk",
    # memories bulk
    "memory_delete_bulk",
    # patterns (cross-cutting)
    "list_capture_patterns",
    # settings (per-container overrides)
    "settings_get",
    "settings_update",
    "settings_list_scopes",
    "settings_reset",
    # files (chunked file ingestion for RAG)
    "file_add",
    "file_search",
    "file_list",
    "file_delete",
    "file_delete_path",
    "files_clear",
    "files_ingest_directory",
    # cooccurrence (cheap graph index)
    "cooccurrence_record",
    "cooccurrence_query",
    "cooccurrence_neighbors",
    "cooccurrence_entities_for_uri",
    "cooccurrence_top_entities",
    "cooccurrence_clear_uri",
    "cooccurrence_stats",
    # query rewriting (Phase 2.2)
    "query_rewrite",
]
