"""Embedding worker (MLX), LRU cache, content_hash, vector pack/unpack.

The MLX model is thread-affine — one worker thread owns it. Callers queue
embed requests via `_embed_cached()` (which adds LRU caching).

The LRU cache uses sha256-keyed deduplication to avoid recomputing
embeddings for identical content within a process.
"""

from __future__ import annotations

import hashlib
import os
import queue
import struct
import threading
import time
from collections import OrderedDict
from typing import Optional

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

EMBED_MODEL = os.environ.get("MEMORY_EMBED_MODEL", "mlx-community/bge-m3-mlx-4bit")
# Informational only — actual dim comes from len(vec) at runtime.
# bge-m3 = 1024, bge-base-en = 768, bge-small-en = 384.
EMBED_DIM = 1024

# Embedding-side content length cap. bge-small-en-v1.5 max_length=512 tokens;
# ~3.5 chars/token for English text → ~1800 chars. Round down to 1500.
EMBED_CONTENT_CAP = 1500

# Audit H4: was hardcoded 30s magic number, inconsistent with
# ensure_embed_worker's 60s. Share one constant. Configurable via env
# so users with slow MLX backends can extend it.
_EMBED_RESULT_TIMEOUT_S = float(os.environ.get("AGENT_MEMORY_EMBED_TIMEOUT_S", "60.0"))

# ----------------------------------------------------------------------------
# Worker state (thread-affine)
# ----------------------------------------------------------------------------

_embed_model = None
_embed_tokenizer = None
_embed_ready = threading.Event()
_embed_queue: "queue.Queue[tuple[list[str], queue.Queue]]" = queue.Queue()

# LRU cache: maps sha256(text) → embedding vector. Bounded by BOTH
# entry count AND bytes (memory/battery). Default cap: 256 entries or
# 16 MB, whichever comes first. On a 64-bit Python list of 1024 floats,
# each entry is ~28 KB boxed; 256 entries ≈ 7 MB (audit estimate).
# Configurable via env for users with smaller RSS budgets.
import os as _os

_EMBED_CACHE_MAX = int(_os.environ.get("AGENT_MEMORY_EMBED_CACHE_ENTRIES", "256"))
_EMBED_CACHE_MAX_BYTES = int(
    _os.environ.get("AGENT_MEMORY_EMBED_CACHE_BYTES", str(16 * 1024 * 1024))
)
_embed_cache: "OrderedDict[str, list[float]]" = OrderedDict()
_embed_cache_bytes = 0  # running total of cache byte usage
_embed_cache_lock = threading.Lock()


def _vec_bytes(v: list[float]) -> int:
    """Estimate memory cost of one cached vector. Python list of floats
    is ~28 bytes/float (boxing + pointer). Use this for the byte cap."""
    return len(v) * 28


def _embed_worker() -> None:
    global _embed_model, _embed_tokenizer
    from mlx_embeddings import load, generate
    import mlx.core as mx

    _embed_model, _embed_tokenizer = load(EMBED_MODEL)
    _embed_ready.set()
    while True:
        item = _embed_queue.get()
        if item is None:
            return
        texts, result_q = item
        try:
            raw = generate(_embed_model, _embed_tokenizer, texts=texts, max_length=512)
            arr = (
                raw.last_hidden_state
                if hasattr(raw, "last_hidden_state")
                else mx.array(raw)
            )
            if arr.ndim == 3:
                arr = mx.mean(arr, axis=1)
            mx.eval(arr)
            vectors = arr.tolist()
            result_q.put({"ok": True, "vectors": vectors})
        except Exception as e:
            result_q.put({"ok": False, "error": f"{type(e).__name__}: {e}"})


def ensure_embed_worker() -> None:
    """Idempotent — starts the worker thread on first call, returns immediately after."""
    if _embed_ready.is_set():
        return
    t = threading.Thread(target=_embed_worker, name="mlx-embed-worker", daemon=True)
    t.start()
    if not _embed_ready.wait(timeout=60):
        raise RuntimeError("MLX embed worker failed to start in 60s")


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts. Returns list of 384-dim vectors."""
    ensure_embed_worker()
    result_q: "queue.Queue[dict]" = queue.Queue()
    _embed_queue.put((texts, result_q))
    r = result_q.get(timeout=_EMBED_RESULT_TIMEOUT_S)
    if not r["ok"]:
        raise RuntimeError(f"embed error: {r['error']}")
    return r["vectors"]


def embed_cached(text: str) -> list[float]:
    """Embed with LRU cache. Identical content within this process reuses
    the cached vector (saves ~2ms per call on cache hit).

    Thread-safe via `_embed_cache_lock`. Concurrent callers can hit the
    same key (duplicate embed calls), but cannot corrupt the OrderedDict
    or raise KeyError mid-eviction.

    Cache key is `(text_hash, EMBED_MODEL)` — defensive against the
    (theoretical) case where MEMBED_MODEL changes mid-process and the
    worker reloads a different model. Without model identity, stale
    vectors from a previous model would be returned. Costs nothing
    in practice since EMBED_MODEL is module-level and immutable per
    process.
    """
    h = (content_hash(text), EMBED_MODEL)
    with _embed_cache_lock:
        if h in _embed_cache:
            _embed_cache.move_to_end(h)
            return _embed_cache[h]
    vec = embed([text])[0]
    with _embed_cache_lock:
        _embed_cache[h] = vec
        global _embed_cache_bytes
        _embed_cache_bytes += _vec_bytes(vec)
        # Evict by entry count AND by bytes — whichever is the
        # binding constraint. Bounded loop because we just added
        # 1 entry so at most 1 eviction is needed per call (the
        # byte cap can require more, hence the while loop).
        while (
            len(_embed_cache) > _EMBED_CACHE_MAX
            or _embed_cache_bytes > _EMBED_CACHE_MAX_BYTES
        ):
            if not _embed_cache:
                break
            _, old_vec = _embed_cache.popitem(last=False)
            _embed_cache_bytes -= _vec_bytes(old_vec)
        return vec


def content_hash(text: str) -> str:
    """SHA-256 hex of content. Used for cheap exact-match dedupe."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------
# Vector pack / unpack (for SQLite BLOB storage)
# ----------------------------------------------------------------------------


def pack_vector(vec: list[float]) -> bytes:
    """Pack float32 vector to BLOB."""
    return struct.pack(f"{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    """Unpack float32 BLOB to list of floats."""
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


# Process metadata (used by observability layer for usage attribution).
# Captured at module import time; survives the worker's lifetime.
OWN_PID = os.getpid()
PARENT_PID = os.getppid()
SOURCE_CWD = os.getcwd()


def cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors.

    BGE-M3 produces unit-length vectors, so norms should be ≈1.0.
    For non-unit vectors or zero vectors, norms are computed explicitly.
    Uses an epsilon guard (1e-10) instead of exact float equality against 0.
    Mismatched dimensions return 0.0 (defensive — should never happen).
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na < 1e-10 or nb < 1e-10:
        return 0.0  # zero vector guard (epsilon, not == 0.0)
    return dot / (na * nb)


# ============================================================================
# Batch re-embed (model upgrade path)
# ============================================================================


def reembed_all(batch_size: int = 16, systems: Optional[list[str]] = None) -> dict:
    """Re-embed all active content under the current EMBED_MODEL.

    Use case: when swapping embedding models (e.g., bge-small → bge-m3),
    the stored vectors are incompatible. Call this once after switching
    `MEMORY_EMBED_MODEL` and restarting the MCP server.

    Args:
        batch_size: how many texts to embed per worker call (1-32; 16 is a
            good balance of throughput vs memory on Apple Silicon).
        systems: which systems to re-embed. Default ["memories", "bookmarks",
            "skills"]. Pass an explicit list to limit scope.

    Returns:
        `{model, dim, memories: {...}, bookmarks: {...}, skills: {...}, took_ms}`.

    Note: this does NOT modify content_hash (which is content-only, model-
    independent). It DOES overwrite the embedding row's vector and update
    the `model` and `dim` fields to match the current EMBED_MODEL.
    """
    import json as _json
    from ov_mcp.core.db import conn, write_conn

    if systems is None:
        systems = ["memories", "bookmarks", "skills"]

    ensure_embed_worker()
    t0 = time.perf_counter()

    # Clear the LRU embed cache so re-embedded vectors with the new model
    # don't get shadowed by stale cache entries from the previous model.
    global _embed_cache, _embed_cache_bytes
    with _embed_cache_lock:
        _embed_cache.clear()
        _embed_cache_bytes = 0

    result: dict = {
        "model": EMBED_MODEL,
        "dim": EMBED_DIM,
        "memories": {"reembedded": 0, "skipped": 0, "failed": 0},
        "bookmarks": {"reembedded": 0, "skipped": 0, "failed": 0},
        "skills": {"reembedded": 0, "skipped": 0, "failed": 0},
        "took_ms": 0,
    }

    # ----- Memories -----
    # Critical memory/battery fix: previous code did
    # `SELECT uri, content FROM memories` which loaded EVERY memory
    # into RAM (10k×1KB = 10MB, 100k = 100MB). Now stream via
    # OFFSET/LIMIT pagination so peak memory is O(batch_size * len(content))
    # rather than O(N * len(content)).
    if "memories" in systems:
        active_mem = set(
            r[0]
            for r in conn()
            .execute("SELECT uri FROM memory_confidence WHERE archived=0")
            .fetchall()
        )
        if not active_mem:
            active_mem = set()  # empty; will skip everything

        offset = 0
        while True:
            mem_rows = (
                conn()
                .execute(
                    "SELECT uri, content FROM memories ORDER BY uri LIMIT ? OFFSET ?",
                    (batch_size * 4, offset),  # 4x batch for fewer round-trips
                )
                .fetchall()
            )
            if not mem_rows:
                break
            mem_targets = [
                (r["uri"], r["content"])
                for r in mem_rows
                if r["uri"] in active_mem and r["content"]
            ]
            for i in range(0, len(mem_targets), batch_size):
                batch = mem_targets[i : i + batch_size]
                try:
                    texts = [c[:EMBED_CONTENT_CAP] for _, c in batch]
                    vectors = embed(texts)
                    with write_conn() as wc:
                        for (uri, _), vec in zip(batch, vectors):
                            wc.execute(
                                "INSERT OR REPLACE INTO embeddings "
                                "(uri, vector, dim, model, created_at) "
                                "VALUES (?, ?, ?, ?, strftime('%s','now'))",
                                (uri, pack_vector(vec), len(vec), EMBED_MODEL),
                            )
                        wc.commit()
                    result["memories"]["reembedded"] += len(batch)
                except Exception as e:
                    result["memories"]["failed"] += len(batch)
            offset += len(mem_rows)

    # ----- Bookmarks -----
    if "bookmarks" in systems:
        # Audit M3: stream via OFFSET/LIMIT like the memories branch.
        # Previous code loaded all bookmarks into RAM — peak memory
        # was O(N × avg_text_len) instead of O(batch × avg_text_len).
        bm_offset = 0
        while True:
            bm_rows = (
                conn()
                .execute(
                    "SELECT b.uri, b.title, b.description, b.tags "
                    "FROM bookmarks b WHERE b.archived=0 "
                    "ORDER BY b.uri LIMIT ? OFFSET ?",
                    (batch_size * 4, bm_offset),
                )
                .fetchall()
            )
            if not bm_rows:
                break
            bm_targets: list[tuple[str, str]] = []
            for r in bm_rows:
                tags = _json.loads(r["tags"]) if r["tags"] else []
                parts = [r["title"] or "", r["description"] or "", " ".join(tags)]
                text = " ".join(p.strip() for p in parts if p and p.strip())
                bm_targets.append((r["uri"], text))
            for i in range(0, len(bm_targets), batch_size):
                batch = bm_targets[i : i + batch_size]
                try:
                    texts = [t[:EMBED_CONTENT_CAP] for _, t in batch]
                    vectors = embed(texts)
                    with write_conn() as wc:
                        for (uri, _), vec in zip(batch, vectors):
                            wc.execute(
                                "INSERT OR REPLACE INTO embeddings "
                                "(uri, vector, dim, model, created_at) "
                                "VALUES (?, ?, ?, ?, strftime('%s','now'))",
                                (uri, pack_vector(vec), len(vec), EMBED_MODEL),
                            )
                        wc.commit()
                    result["bookmarks"]["reembedded"] += len(batch)
                except Exception as e:
                    result["bookmarks"]["failed"] += len(batch)
            bm_offset += len(bm_rows)

    # ----- Skills -----
    # Skills table is the source of truth (no archived column — FTS5 delete
    # markers). Re-embed all rows so old-model rows are refreshed.
    if "skills" in systems:
        # Audit M3: same pagination pattern as memories/bookmarks.
        sk_offset = 0
        while True:
            sk_rows = (
                conn()
                .execute(
                    "SELECT name, content, description, triggers FROM skills "
                    "ORDER BY name LIMIT ? OFFSET ?",
                    (batch_size * 4, sk_offset),
                )
                .fetchall()
            )
            if not sk_rows:
                break
            sk_targets: list[tuple[str, str]] = []
            for r in sk_rows:
                triggers = _json.loads(r["triggers"]) if r["triggers"] else []
                parts = [r["content"] or "", r["description"] or "", " ".join(triggers)]
                text = " ".join(p.strip() for p in parts if p and p.strip())
                if not text:
                    continue
                uri = f"mem://skill/{r['name']}"
                sk_targets.append((uri, text))
            for i in range(0, len(sk_targets), batch_size):
                batch = sk_targets[i : i + batch_size]
                try:
                    texts = [t[:EMBED_CONTENT_CAP] for _, t in batch]
                    vectors = embed(texts)
                    with write_conn() as wc:
                        for (uri, _), vec in zip(batch, vectors):
                            wc.execute(
                                "INSERT OR REPLACE INTO embeddings "
                                "(uri, vector, dim, model, created_at) "
                                "VALUES (?, ?, ?, ?, strftime('%s','now'))",
                                (uri, pack_vector(vec), len(vec), EMBED_MODEL),
                            )
                        wc.commit()
                    result["skills"]["reembedded"] += len(batch)
                except Exception as e:
                    result["skills"]["failed"] += len(batch)
            sk_offset += len(sk_rows)

    result["took_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result
