"""memory_backend.py — backward-compatibility shim.

This file exists so that any existing imports of `import memory_backend as mb`
continue to work after the refactor into the `ov_mcp` package. New code
should import from `ov_mcp` directly:

    from ov_mcp import save_memory, list_memories, search_memories, ...
    from ov_mcp.shapes import shape_list, shape_search
    from ov_mcp.obs import usage_stats, health_check
    from ov_mcp.systems import memories, skills, bookmarks, ...

The full API surface is re-exported here so server.py doesn't need to change.
"""

# Re-export every public function so `mb.save_memory(...)` still works.
from ov_mcp.core.db import (
    DB_PATH,
    conn,
    write_conn,
)
from ov_mcp.core.embed import (
    EMBED_CONTENT_CAP,
    EMBED_DIM,
    EMBED_MODEL,
    content_hash,
    cosine_sim,
    embed,
    embed_cached,
    ensure_embed_worker,
    pack_vector,
    unpack_vector,
)
from ov_mcp.core.normalize import (
    CATEGORIES,
    DECISION_STATUSES,
    MEMORY_CHAR_LIMIT,
    TASK_PRIORITIES,
    TASK_STATUSES,
    USER_CHAR_LIMIT,
    coerce_tags,
    make_uri,
    name_from_url,
    normalize_category,
    normalize_due_at,
    normalize_priority,
    require_nonempty_string,
    slug,
    validate_capture_pattern,
)
from ov_mcp.obs import (
    USAGE_DISABLED,
    approve_pending,
    health_check,
    list_pending,
    record_usage,
    usage_stats,
)
from ov_mcp.shapes import (
    shape_delete,
    shape_error,
    shape_get,
    shape_item,
    shape_list,
    shape_search,
)
from ov_mcp.systems import (
    bookmark_delete,
    bookmark_list,
    bookmark_save,
    bookmark_search,
    cooccurrence_clear_uri,
    cooccurrence_entities_for_uri,
    cooccurrence_neighbors,
    cooccurrence_query,
    cooccurrence_record,
    cooccurrence_stats,
    cooccurrence_top_entities,
    decay_memories,
    decision_log_get,
    decision_log_list,
    decision_log_save,
    decision_log_search,
    decision_log_update,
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
    file_add,
    file_delete,
    file_delete_path,
    file_list,
    file_search,
    files_clear,
    files_ingest_directory,
    find_duplicates,
    get_core_memory,
    get_core_memory_full,
    list_capture_patterns,
    list_memories,
    memory_delete_bulk,
    memory_recall,
    merge_duplicates,
    save_memory,
    search_memories,
    hybrid_search_v4 as hybrid_search_v4,
    search_skills,
    memory_recall_rewritten as search_recall_rewritten,
    set_core_memory,
    settings_get,
    settings_list_scopes,
    settings_reset,
    settings_update,
    skill_create,
    skill_delete,
    skill_list,
    skill_view,
    snippet_delete,
    snippet_list,
    snippet_save,
    snippet_search,
    query_rewrite,
    task_complete_bulk,
    task_create,
    task_delete,
    task_delete_bulk,
    task_get,
    task_list,
    task_update,
)


# Backward-compat aliases — old names that handlers in server.py still use.
# The canonical names are the ones exposed by ov_mcp.* modules; these
# exist so the shim continues to support every previously-public name.
list_bookmarks = bookmark_list
list_snippets = snippet_list
list_decisions = decision_log_list
list_tasks = task_list
list_skills = skill_list
save_bookmark = bookmark_save
save_snippet = snippet_save
save_decision = decision_log_save
save_skill = skill_create
create_task = task_create
update_task = task_update
delete_bookmark = bookmark_delete
delete_snippet = snippet_delete
delete_task = task_delete
delete_skill = skill_delete
delete_decision = decision_log_update  # legacy alias
delete_memories_bulk = memory_delete_bulk
complete_tasks_bulk = task_complete_bulk
delete_tasks_bulk = task_delete_bulk
view_skill = skill_view
search_bookmarks = bookmark_search
search_snippets = snippet_search
search_decisions = decision_log_search
search_recall = memory_recall  # legacy name → memory_recall
get_task = task_get
get_decision = decision_log_get
find_duplicates = find_duplicates  # already correct name
merge_duplicates = merge_duplicates  # already correct name

# Backward-compat: keep underscored private names too
_norm_category = normalize_category
_validate_pattern = validate_capture_pattern
_pack_vector = pack_vector
_unpack_vector = unpack_vector
_ensure_embed_worker = ensure_embed_worker
_embed = embed
_cosine_sim = cosine_sim
_conn = conn
_write_conn = write_conn
_record_usage = record_usage
_get_stats = usage_stats  # legacy alias
_shape_item = shape_item
_shape_list = shape_list
_shape_search = shape_search
_shape_get = shape_get
_shape_delete = shape_delete
_shape_error = shape_error
_make_uri = make_uri
_slug = slug
_make_name_from_url = name_from_url
_embed_cached = embed_cached
_content_hash = content_hash
_normalize_priority = normalize_priority
_normalize_due_at = normalize_due_at
_validate_capture_pattern = validate_capture_pattern

# Find duplicates helper was moved to systems module; re-export at top-level
from ov_mcp.systems.patterns import list_patterns as _list_capture_patterns

# Trigger Python to recognize as a package (helps some tooling)
__all__ = [
    name
    for name in dir()
    if not name.startswith("_")
    or name
    in (
        "_shape_item",
        "_shape_list",
        "_shape_search",
        "_shape_get",
        "_shape_delete",
        "_shape_error",
        "_make_uri",
        "_slug",
        "_make_name_from_url",
        "_embed_cached",
        "_content_hash",
        "_normalize_priority",
        "_normalize_due_at",
        "_validate_capture_pattern",
        "_norm_category",
        "_pack_vector",
        "_unpack_vector",
        "_ensure_embed_worker",
        "_embed",
        "_cosine_sim",
        "_conn",
        "_write_conn",
        "_record_usage",
        "_get_stats",
        "_list_capture_patterns",
    )
]
