"""LLM cache (v4.0) — content-hash memoization of LLM outputs.

Why this matters:
  The local LFM2.5 model takes ~600ms per call. Many calls are deterministic
  — entity extraction on the same content always produces the same output.
  Caching by content_hash eliminates repeat calls.

When to use:
  - Entity extraction (function='extract_entities')
  - Auto-classification (function='classify_category')
  - Excerpt generation (function='generate_excerpt')
  - Any deterministic prompt → response mapping

Cache key format:
  sha256(content || function || prompt_version || model_id)[:32]
  - Includes content so different inputs get different cache entries
  - Includes function so extract_entities and classify_category don't collide
  - Includes prompt_version so prompt updates invalidate stale entries
  - Includes model_id so model swaps don't return wrong outputs

Storage:
  - SQLite table llm_cache (see migration v25)
  - Indexed by content_hash for fast lookup
  - last_hit_at tracks usage (could be used for LRU eviction later)
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Optional

from ov_mcp.core.db import conn, write_conn


# Bump this whenever the prompt changes for a function. This invalidates
# stale cache entries automatically.
PROMPT_VERSION = "v1"


def make_cache_key(
    *,
    content: str,
    function: str,
    prompt_version: str = PROMPT_VERSION,
    model_id: str = "default",
) -> str:
    """Compute the cache key for a given content + function + model.

    The key is a sha256 hash of the concatenated inputs. Including model_id
    ensures we don't return outputs from one model when asked by another.
    """
    payload = f"{function}|{prompt_version}|{model_id}|{content}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def compute_content_hash(content: str) -> str:
    """Compute just the content hash (separate from cache_key).

    Useful for stats — "how many unique content hashes have I cached?"
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


def get(
    *,
    content: str,
    function: str,
    prompt_version: str = PROMPT_VERSION,
    model_id: str = "default",
) -> Optional[str]:
    """Look up cached output for content + function.

    Returns the cached output string if present, else None.
    Updates last_hit_at as a side effect (best-effort).
    """
    key = make_cache_key(
        content=content,
        function=function,
        prompt_version=prompt_version,
        model_id=model_id,
    )
    c = conn()
    row = c.execute(
        "SELECT output FROM llm_cache WHERE cache_key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return None

    # Update last_hit_at (best-effort; don't fail the read path)
    try:
        with write_conn() as wc:
            wc.execute(
                "UPDATE llm_cache SET last_hit_at = ? WHERE cache_key = ?",
                (time.time(), key),
            )
            wc.commit()
    except Exception:
        pass

    return row["output"]


def put(
    output: str,
    *,
    content: str,
    function: str,
    prompt_version: str = PROMPT_VERSION,
    model_id: str = "default",
) -> str:
    """Store output in cache. Returns the cache key used."""
    key = make_cache_key(
        content=content,
        function=function,
        prompt_version=prompt_version,
        model_id=model_id,
    )
    content_hash = compute_content_hash(content)
    with write_conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO llm_cache "
            "(cache_key, model_id, function, content_hash, prompt_version, output) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (key, model_id, function, content_hash, prompt_version, output),
        )
        c.commit()
    return key


def stats() -> dict:
    """Return cache statistics."""
    c = conn()
    rows = c.execute(
        "SELECT function, COUNT(*) as n, MAX(last_hit_at) as latest_hit "
        "FROM llm_cache GROUP BY function"
    ).fetchall()
    total = c.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
    return {
        "total_entries": total,
        "by_function": [
            {
                "function": r["function"],
                "entries": r["n"],
                "latest_hit_at": r["latest_hit"],
            }
            for r in rows
        ],
    }


def clear(function: Optional[str] = None) -> dict:
    """Clear cache entries. Pass function= to clear one function only."""
    with write_conn() as c:
        if function:
            c.execute("DELETE FROM llm_cache WHERE function = ?", (function,))
        else:
            c.execute("DELETE FROM llm_cache")
        c.commit()
    return {"cleared": True, "function": function}


def cached_or_call(
    content: str,
    function: str,
    call_fn,
    *,
    prompt_version: str = PROMPT_VERSION,
    model_id: str = "default",
) -> tuple[str, bool]:
    """Cache-aside wrapper. Returns (output, was_cache_hit).

    Usage:
        output, hit = cached_or_call(
            content=memory_content,
            function='extract_entities',
            call_fn=lambda: slow_llm_call(memory_content),
        )
        if hit:
            print("saved 600ms via cache!")
    """
    cached = get(
        content=content,
        function=function,
        prompt_version=prompt_version,
        model_id=model_id,
    )
    if cached is not None:
        return cached, True

    output = call_fn()
    try:
        put(
            output,
            content=content,
            function=function,
            prompt_version=prompt_version,
            model_id=model_id,
        )
    except Exception:
        pass  # cache write failure shouldn't break the LLM call path
    return output, False
