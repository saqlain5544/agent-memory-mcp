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
from collections import OrderedDict
from typing import Optional

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

EMBED_MODEL = os.environ.get(
    "MEMORY_EMBED_MODEL", "mlx-community/bge-small-en-v1.5-4bit"
)
EMBED_DIM = 384

# Embedding-side content length cap. bge-small-en-v1.5 max_length=512 tokens;
# ~3.5 chars/token for English text → ~1800 chars. Round down to 1500.
EMBED_CONTENT_CAP = 1500

# ----------------------------------------------------------------------------
# Worker state (thread-affine)
# ----------------------------------------------------------------------------

_embed_model = None
_embed_tokenizer = None
_embed_ready = threading.Event()
_embed_queue: "queue.Queue[tuple[list[str], queue.Queue]]" = queue.Queue()

# LRU cache: maps sha256(text) → embedding vector. 256 entries.
_EMBED_CACHE_MAX = 256
_embed_cache: "OrderedDict[str, list[float]]" = OrderedDict()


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
    r = result_q.get(timeout=30)
    if not r["ok"]:
        raise RuntimeError(f"embed error: {r['error']}")
    return r["vectors"]


def embed_cached(text: str) -> list[float]:
    """Embed with LRU cache. Identical content within this process reuses
    the cached vector (saves ~2ms per call on cache hit)."""
    h = content_hash(text)
    if h in _embed_cache:
        _embed_cache.move_to_end(h)
        return _embed_cache[h]
    vec = embed([text])[0]
    _embed_cache[h] = vec
    if len(_embed_cache) > _EMBED_CACHE_MAX:
        _embed_cache.popitem(last=False)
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
    """Cosine similarity between two unit-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
