"""Files system: chunked + indexed file content for RAG.

Mirrors supermemory's document ingestion but local-only. Each file is
split into line-based chunks (default 50 lines) and stored as one row per
chunk. Cross-system `memory_recall` includes files when `mode='hybrid'` or
`mode='documents'`.

Schema (v8 migration in ov_mcp/core/db.py):
- `files` table — one row per chunk (uri, path, content_hash, chunk_index,
  chunk_start/end, content, excerpt, tags, source, metadata)
- `files_fts` — FTS5 mirror (path, content, tags) kept in sync via triggers
- `embeddings` (shared) — uri-keyed vector for cosine rerank

Chunking is line-based (50 lines per chunk by default). Future work: AST-
aware chunking for code (would match supermemory's "code AST-aware" claim).
For now, paragraph-then-line splitting keeps it simple and language-agnostic.

Re-indexing the same path is idempotent: same content_hash per chunk =
same URI = ON CONFLICT DO NOTHING. Different content at the same path
replaces old chunks atomically (soft-archive old, insert new).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.embed import (
    EMBED_CONTENT_CAP,
    EMBED_MODEL,
    content_hash,
    cosine_sim,
    embed_cached,
    pack_vector,
    unpack_vector,
)
from ov_mcp.core.normalize import (
    coerce_tags,
    compute_container_tag,
    make_uri,
    scrub_private,
)
from ov_mcp.core.schema import files as _files_table, embeddings as _emb_table
from ov_mcp.shapes import shape_item, shape_list, shape_search


# ============================================================================
# Defaults
# ============================================================================

DEFAULT_CHUNK_LINES = 50
MAX_FILE_BYTES = 2_000_000  # skip files > 2 MB (avoid OOM on embedding)
SUPPORTED_EXTENSIONS = frozenset(
    {
        # Code
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".rb",
        ".php",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".swift",
        ".m",
        ".scala",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".sql",
        ".html",
        ".css",
        ".scss",
        ".sass",
        ".vue",
        ".svelte",
        # Data / config
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".csv",
        ".tsv",
        ".ini",
        ".env.example",
        # Docs / prose
        ".md",
        ".mdx",
        ".rst",
        ".txt",
        ".org",
        # Build / infra
        ".dockerfile",
        "Dockerfile",
        ".gitignore",
        ".gitattributes",
        "Makefile",
        "justfile",
    }
)
BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".avi",
        ".webm",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".o",
        ".a",
        ".class",
        ".pyc",
        ".pyo",
        ".wasm",
        ".lock",
    }
)


# ============================================================================
# Helpers
# ============================================================================


def _is_supported(path: str) -> bool:
    """Quick check: supported by extension OR filename match.

    Handles compound extensions (e.g., .env.example) by checking
    all suffix combinations, not just Path.suffix (which only returns
    the LAST segment).
    """
    p = Path(path)
    name = p.name
    if name in SUPPORTED_EXTENSIONS:
        return True
    # Check suffixes: for file.env.example, suffixes = ['.env', '.example']
    # Check each suffix individually AND the full compound suffix.
    suffixes = p.suffixes
    for s in suffixes:
        if s.lower() in SUPPORTED_EXTENSIONS:
            return True
    # Also check the combined suffix string (e.g., '.env.example')
    combined = "".join(suffixes).lower()
    if combined and combined in SUPPORTED_EXTENSIONS:
        return True
    if p.suffix.lower() in BINARY_EXTENSIONS:
        return False
    # Unknown extension: treat as text by default (small files only).
    return True


def _read_file(path: str) -> Optional[str]:
    """Read file content, with size + binary guards. Returns None on skip."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    if size > MAX_FILE_BYTES:
        return None
    if size == 0:
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def _chunk_lines(text: str, lines_per_chunk: int) -> list[tuple[int, int, str]]:
    """Split `text` into (start_line, end_line, content) chunks.

    1-based line numbers, inclusive. Chunks never exceed lines_per_chunk
    lines. Empty chunks are dropped (e.g. trailing newlines).
    """
    lines = text.splitlines()
    chunks: list[tuple[int, int, str]] = []
    for i in range(0, len(lines), lines_per_chunk):
        block = lines[i : i + lines_per_chunk]
        if not block:
            continue
        start = i + 1
        end = i + len(block)
        chunk_text = "\n".join(block)
        if chunk_text.strip():
            chunks.append((start, end, chunk_text))
    return chunks


def _chunk_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()


def _file_meta(path: str, full_hash: str, n_chunks: int) -> dict:
    try:
        st = os.stat(path)
        return {
            "size": st.st_size,
            "mtime": st.st_mtime,
            "full_hash": full_hash,
            "n_chunks": n_chunks,
        }
    except OSError:
        return {"full_hash": full_hash, "n_chunks": n_chunks}


# ============================================================================
# add — chunk + embed + insert
# ============================================================================


def add(
    path: str,
    content: Optional[str] = None,
    tags: Optional[list[str]] = None,
    *,
    scope: Optional[str] = None,
    chunk_lines: int = DEFAULT_CHUNK_LINES,
    source: Optional[str] = None,
) -> dict:
    """Chunk + embed + index a file. Idempotent on content_hash per chunk.

    Parameters
    ----------
    path : str
        Absolute or cwd-relative path. Read from disk unless `content`
        is provided.
    content : str | None
        Override the file content (useful for testing or stdin pipelines).
    tags : list[str] | None
        Free-form tags. Auto-derived from extension if not given.
    scope : 'user' | 'project' | None
        Container-tag scope (mirrors memory_save). Default 'project'.
    chunk_lines : int
        Lines per chunk. Default 50.
    source : str | None
        Provenance label (e.g. 'files-init:2026-06-29').

    Returns
    -------
    `{uri, path, chunks_added, chunks_skipped, content_hash, error}`.
    """
    if not _is_supported(path):
        return {
            "uri": None,
            "path": path,
            "chunks_added": 0,
            "chunks_skipped": 0,
            "content_hash": None,
            "error": "unsupported_extension",
        }

    if content is None:
        content = _read_file(path)
    if content is None:
        return {
            "uri": None,
            "path": path,
            "chunks_added": 0,
            "chunks_skipped": 0,
            "content_hash": None,
            "error": "read_failed",
        }
    if not content.strip():
        return {
            "uri": None,
            "path": path,
            "chunks_added": 0,
            "chunks_skipped": 0,
            "content_hash": None,
            "error": "empty_file",
        }

    content = scrub_private(content)
    full_hash = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()

    # Auto-tags from extension
    p = Path(path)
    ext_tag = p.suffix.lstrip(".") if p.suffix else "noext"
    base_tags = ["file", ext_tag]
    tags = coerce_tags(tags) + [t for t in base_tags if t not in coerce_tags(tags)]
    tags = list(dict.fromkeys(tags))

    # Container-tag scoping
    if scope in ("user", "project"):
        ctag = compute_container_tag(scope)
        if ctag not in tags:
            tags = [ctag, *tags]

    # Chunk
    chunks = _chunk_lines(content, chunk_lines)
    if not chunks:
        return {
            "uri": None,
            "path": path,
            "chunks_added": 0,
            "chunks_skipped": 0,
            "content_hash": full_hash,
            "error": "no_chunks",
        }

    meta = _file_meta(path, full_hash, len(chunks))
    added = 0
    skipped = 0

    now = time.time()
    with write_conn() as c:
        # Soft-archive any existing chunks for this path so re-indexing
        # with different content doesn't leave stale rows behind. The
        # docstring promises this; the original impl only checked
        # `existing` and either skipped or inserted, so stale chunks
        # lingered in the search corpus (audit F1).
        c.execute(
            f"UPDATE {_files_table.name} SET {_files_table.c.archived} = 1, "
            f"{_files_table.c.updated_at} = ? "
            f"WHERE {_files_table.c.path} = ? AND {_files_table.c.archived} = 0",
            (now, path),
        )
        for chunk_index, (start, end, chunk_text) in enumerate(chunks):
            chunk_h = _chunk_hash(f"{path}:{chunk_index}:{chunk_text}")
            uri = make_uri("file", f"{full_hash[:16]}-{chunk_index}")

            # Dedupe: same content_hash for same (path, chunk_index) already
            # exists → skip (caller's call to add is idempotent).
            existing = c.execute(
                f"SELECT {_files_table.c.uri} FROM {_files_table.name} "
                f"WHERE {_files_table.c.content_hash} = ? AND {_files_table.c.path} = ? "
                f"AND {_files_table.c.chunk_index} = ? AND {_files_table.c.archived} = 0",
                (chunk_h, path, chunk_index),
            ).fetchone()
            if existing:
                skipped += 1
                continue

            excerpt = chunk_text[:200].replace("\n", " ")

            # Embed (truncate for embedding, full content stored)
            embed_text = (
                chunk_text
                if len(chunk_text) <= EMBED_CONTENT_CAP
                else chunk_text[:EMBED_CONTENT_CAP] + "…[truncated]"
            )
            try:
                vec = embed_cached(embed_text)
                c.execute(
                    f"INSERT OR REPLACE INTO {_emb_table.name} "
                    f"({_emb_table.c.uri}, {_emb_table.c.vector}, "
                    f"{_emb_table.c.dim}, {_emb_table.c.model}) "
                    f"VALUES (?, ?, ?, ?)",
                    (uri, pack_vector(vec), len(vec), EMBED_MODEL),
                )
            except Exception:
                # Embedding unavailable — still store the chunk for FTS5.
                vec = None

            c.execute(
                f"""
                INSERT INTO {_files_table.name} ({_files_table.c.uri},
                    {_files_table.c.path}, {_files_table.c.content_hash},
                    {_files_table.c.chunk_index}, {_files_table.c.chunk_start},
                    {_files_table.c.chunk_end}, {_files_table.c.content},
                    {_files_table.c.excerpt}, {_files_table.c.tags},
                    {_files_table.c.source}, {_files_table.c.metadata},
                    {_files_table.c.created_at}, {_files_table.c.updated_at})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uri,
                    path,
                    chunk_h,
                    chunk_index,
                    start,
                    end,
                    chunk_text,
                    excerpt,
                    json.dumps(tags),
                    source,
                    json.dumps(meta),
                    now,
                    now,
                ),
            )
            added += 1
        c.commit()

    # Record co-occurrence for each chunk that has entity-prefixed tags.
    # Best-effort; failures don't break the save path.
    try:
        from ov_mcp.systems.cooccurrence import record as _cooccurrence_record

        # Use the file-level tags (shared across all chunks). Recording
        # the same (entity, uri) for each chunk would dedupe naturally
        # via UNIQUE(entity, source_uri), but we only need ONE row per
        # (entity, file) — record once on the first chunk.
        if chunks:
            first_uri = make_uri("file", f"{full_hash[:16]}-0")
            _cooccurrence_record(first_uri, tags, source_type="file")
    except Exception:
        pass

    # Return the canonical URI of the FIRST chunk (so callers can reference
    # the file by one handle).
    first_uri = make_uri("file", f"{full_hash[:16]}-0") if chunks else None
    return {
        "uri": first_uri,
        "path": path,
        "chunks_added": added,
        "chunks_skipped": skipped,
        "content_hash": full_hash,
        "n_chunks": len(chunks),
        "tags": tags,
    }


# ============================================================================
# search — FTS5 + cosine rerank
# ============================================================================


def search(query: str, limit: int = 5) -> dict:
    """Search indexed file chunks. FTS5 first, cosine rerank second.

    Returns items shaped `{uri, path, chunk_start, chunk_end, excerpt,
    score}` — easy to render as `path:line` citations.
    """
    t0 = time.perf_counter()
    c = conn()
    # Use FTS5 for keyword candidate selection (audit F3). The v8
    # migration built files_fts + triggers; this is the first reader
    # to actually use it. Wrap each query token in quotes so a query
    # like "test foo" is a phrase, not OR-joined. Fall back to LIKE
    # on FTS5 syntax error (malformed query like unbalanced quotes).
    # Sanitize: strip NUL bytes (crash FTS5/SQLite).
    query = query.replace("\x00", "")
    try:
        # Quote each token; FTS5 treats the whole string as a MATCH expr.
        # Escape double-quotes by doubling them (FTS5 convention) so user
        # input containing quotes doesn't break the FTS5 query string.
        def _fts5_quote(t: str) -> str:
            return '"' + t.replace('"', '""') + '"'

        quoted = " ".join(_fts5_quote(t) for t in query.split() if t)
        if not quoted:
            quoted = f'"{query}"'
        candidates = c.execute(
            """
            SELECT f.uri, f.path, f.chunk_index, f.chunk_start, f.chunk_end,
                   f.excerpt, f.tags, f.content
            FROM files_fts fts
            JOIN files f ON f.id = fts.rowid
            WHERE files_fts MATCH ?
              AND f.archived = 0
            ORDER BY rank
            LIMIT ?
            """,
            (quoted, max(limit * 8, 40)),
        ).fetchall()
    except sqlite3.OperationalError:
        # Malformed FTS5 query (e.g. unbalanced quote) — fall back to
        # LIKE so the caller still gets results.
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        candidates = c.execute(
            """
            SELECT uri, path, chunk_index, chunk_start, chunk_end, excerpt, tags, content
            FROM files
            WHERE archived = 0
              AND (path LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\' OR tags LIKE ? ESCAPE '\\')
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (like, like, like, max(limit * 8, 40)),
        ).fetchall()

    if not candidates:
        return shape_search([], query=query, took_ms=(time.perf_counter() - t0) * 1000)

    # Semantic rerank (graceful degradation if embed worker is down)
    scored: list[tuple[float, dict]] = []
    try:
        qvec = embed_cached(query)
        cand_dicts = [dict(r) for r in candidates]
        uris = [c["uri"] for c in cand_dicts]
        placeholders = ",".join("?" * len(uris))
        emb_rows = c.execute(
            f"SELECT uri, vector FROM embeddings WHERE uri IN ({placeholders})",
            uris,
        ).fetchall()
        emb_map = {r["uri"]: unpack_vector(r["vector"]) for r in emb_rows}
        for cand in cand_dicts:
            vec = emb_map.get(cand["uri"])
            if vec is None:
                cand["score"] = 0.5  # FTS5 hit but no embedding → neutral
            else:
                cand["score"] = float(cosine_sim(qvec, vec))
            scored.append((cand["score"], cand))
        scored.sort(key=lambda x: -x[0])
    except Exception:
        # Embedding unavailable — FTS5 hits only, score = 0.5 placeholder
        scored = [(0.5, dict(r)) for r in candidates]

    items = []
    for score, item in scored[:limit]:
        try:
            item["tags"] = json.loads(item["tags"]) if item.get("tags") else []
        except json.JSONDecodeError:
            item["tags"] = []
        item["score"] = score
        items.append(item)

    return shape_search(items, query=query, took_ms=(time.perf_counter() - t0) * 1000)


# ============================================================================
# list — discover what's indexed
# ============================================================================


def list_all(path_prefix: Optional[str] = None, limit: int = 50) -> dict:
    """List indexed files (one row per file, with chunk count).

    Returns `{items, total}` shape. Each item: `{path, n_chunks,
    full_hash, last_indexed, source}`.
    """
    c = conn()
    if path_prefix:
        like = f"{path_prefix}%"
        rows = c.execute(
            f"""
            SELECT {_files_table.c.path},
                   COUNT(*) AS n_chunks,
                   MIN({_files_table.c.created_at}) AS first_indexed,
                   MAX({_files_table.c.created_at}) AS last_indexed,
                   MAX({_files_table.c.source}) AS source
            FROM {_files_table.name}
            WHERE {_files_table.c.archived} = 0 AND {_files_table.c.path} LIKE ?
            GROUP BY {_files_table.c.path}
            ORDER BY last_indexed DESC
            LIMIT ?
            """,
            (like, limit),
        ).fetchall()
    else:
        rows = c.execute(
            f"""
            SELECT {_files_table.c.path},
                   COUNT(*) AS n_chunks,
                   MIN({_files_table.c.created_at}) AS first_indexed,
                   MAX({_files_table.c.created_at}) AS last_indexed,
                   MAX({_files_table.c.source}) AS source
            FROM {_files_table.name}
            WHERE {_files_table.c.archived} = 0
            GROUP BY {_files_table.c.path}
            ORDER BY last_indexed DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return shape_list(
        [dict(r) for r in rows], filter={"path_prefix": path_prefix, "limit": limit}
    )


# ============================================================================
# delete — soft-archive by uri or by path
# ============================================================================


def delete(uri: str) -> dict:
    """Soft-archive a single chunk by uri. Also drops its embedding."""
    with write_conn() as c:
        c.execute(
            f"UPDATE {_files_table.name} SET {_files_table.c.archived} = 1 "
            f"WHERE {_files_table.c.uri} = ?",
            (uri,),
        )
        c.execute(
            f"DELETE FROM {_emb_table.name} WHERE {_emb_table.c.uri} = ?",
            (uri,),
        )
        c.commit()
    return shape_item(type_="file", uri=uri, created_at=time.time(), updated=True)


def delete_path(path: str) -> dict:
    """Soft-archive ALL chunks for a path. Returns count archived."""
    with write_conn() as c:
        rows = c.execute(
            f"SELECT {_files_table.c.uri} FROM {_files_table.name} "
            f"WHERE {_files_table.c.path} = ? AND {_files_table.c.archived} = 0",
            (path,),
        ).fetchall()
        uris = [r["uri"] for r in rows]
        if uris:
            placeholders = ",".join("?" * len(uris))
            c.execute(
                f"UPDATE {_files_table.name} SET {_files_table.c.archived} = 1 "
                f"WHERE {_files_table.c.uri} IN ({placeholders})",
                uris,
            )
            c.execute(
                f"DELETE FROM {_emb_table.name} WHERE {_emb_table.c.uri} IN ({placeholders})",
                uris,
            )
        c.commit()
    return {"path": path, "archived": len(uris), "uris": uris}


def clear() -> dict:
    """Archive ALL indexed files. Use with care — this drops searchability."""
    with write_conn() as c:
        c.execute(f"UPDATE {_files_table.name} SET {_files_table.c.archived} = 1")
        c.execute(
            f"DELETE FROM {_emb_table.name} WHERE {_emb_table.c.uri} IN "
            f"(SELECT {_files_table.c.uri} FROM {_files_table.name} "
            f"WHERE {_files_table.c.archived} = 1)"
        )
        c.commit()
    return {"cleared": True}


# ============================================================================
# Bulk ingest — for /files-init
# ============================================================================


def ingest_directory(
    directory: str,
    *,
    extensions: Optional[frozenset[str]] = None,
    max_files: int = 500,
    scope: str = "project",
    chunk_lines: int = DEFAULT_CHUNK_LINES,
    skip_dirs: Optional[frozenset[str]] = None,
) -> dict:
    """Walk `directory` and index files matching the extension filter.

    Used by /files-init slash command. Cheap (FTS5 + per-chunk embedding);
    may take seconds for large repos. Hard cap `max_files` to avoid
    runaway indexing on huge directories.
    """
    if skip_dirs is None:
        skip_dirs = frozenset(
            {
                "node_modules",
                ".git",
                "dist",
                "build",
                ".next",
                "__pycache__",
                ".venv",
                "venv",
                "target",
                ".gradle",
                ".idea",
                ".vscode",
                ".DS_Store",
                ".cache",
            }
        )
    ext_filter = extensions or SUPPORTED_EXTENSIONS

    indexed = 0
    skipped = 0
    errors: list[dict] = []
    seen: set[str] = set()

    base = Path(directory).resolve()
    if not base.is_dir():
        return {
            "directory": str(base),
            "indexed": 0,
            "errors": [{"path": str(base), "error": "not_a_directory"}],
        }

    for root, dirs, files in os.walk(base):
        # Prune skip_dirs in-place (mutating `dirs` affects os.walk)
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in files:
            if indexed >= max_files:
                return {
                    "directory": str(base),
                    "indexed": indexed,
                    "skipped": skipped,
                    "errors": errors,
                    "stopped_reason": "max_files_reached",
                }
            full_path = os.path.join(root, fname)
            # Dedup by absolute path
            if full_path in seen:
                continue
            seen.add(full_path)

            p = Path(full_path)
            if p.suffix.lower() not in ext_filter and p.name not in ext_filter:
                skipped += 1
                continue

            result = add(
                full_path,
                scope=scope,
                chunk_lines=chunk_lines,
                source=f"ingest_directory:{directory}",
            )
            if result.get("error"):
                errors.append({"path": full_path, "error": result["error"]})
            else:
                indexed += 1

    return {
        "directory": str(base),
        "indexed": indexed,
        "skipped": skipped,
        "errors": errors[:20],  # cap error list
    }


__all__ = [
    "add",
    "search",
    "list_all",
    "delete",
    "delete_path",
    "clear",
    "ingest_directory",
    "DEFAULT_CHUNK_LINES",
    "SUPPORTED_EXTENSIONS",
    "MAX_FILE_BYTES",
]
