"""Tests for the v4.0 LLM cache (content-hash memoization)."""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ov_mcp.core import llm_cache


def setup_function(_):
    """Clear cache before each test."""
    llm_cache.clear()


def teardown_function(_):
    """Clear cache after each test."""
    llm_cache.clear()


# ============================================================================
# make_cache_key / compute_content_hash
# ============================================================================


def test_cache_key_deterministic():
    """Same inputs → same cache key."""
    k1 = llm_cache.make_cache_key(content="hello", function="test")
    k2 = llm_cache.make_cache_key(content="hello", function="test")
    assert k1 == k2


def test_cache_key_different_content():
    """Different content → different keys."""
    k1 = llm_cache.make_cache_key(content="hello", function="test")
    k2 = llm_cache.make_cache_key(content="world", function="test")
    assert k1 != k2


def test_cache_key_different_function():
    """Different function → different keys (extract_entities and classify_category don't collide)."""
    k1 = llm_cache.make_cache_key(content="hello", function="extract_entities")
    k2 = llm_cache.make_cache_key(content="hello", function="classify_category")
    assert k1 != k2


def test_cache_key_different_model():
    """Different model_id → different keys."""
    k1 = llm_cache.make_cache_key(content="hello", function="test", model_id="model-a")
    k2 = llm_cache.make_cache_key(content="hello", function="test", model_id="model-b")
    assert k1 != k2


def test_cache_key_different_prompt_version():
    """Different prompt_version → different keys (stale cache invalidation)."""
    k1 = llm_cache.make_cache_key(content="hello", function="test", prompt_version="v1")
    k2 = llm_cache.make_cache_key(content="hello", function="test", prompt_version="v2")
    assert k1 != k2


def test_cache_key_length():
    """Cache key is 32 hex chars (16 bytes truncated sha256)."""
    k = llm_cache.make_cache_key(content="x", function="y")
    assert len(k) == 32
    assert all(c in "0123456789abcdef" for c in k)


def test_content_hash_separate_from_cache_key():
    """Content hash is deterministic regardless of function/model."""
    h1 = llm_cache.compute_content_hash("hello")
    h2 = llm_cache.compute_content_hash("hello")
    assert h1 == h2


# ============================================================================
# get / put
# ============================================================================


def test_get_returns_none_on_cache_miss():
    """get() returns None when key not in cache."""
    result = llm_cache.get(content="not-yet-cached", function="test")
    assert result is None


def test_put_then_get_returns_cached_value():
    """put() then get() returns the stored output."""
    content = "MLX thread affinity"
    llm_cache.put(
        "extracted: MLX (concept, 0.9)", content=content, function="extract_entities"
    )
    result = llm_cache.get(content=content, function="extract_entities")
    assert result == "extracted: MLX (concept, 0.9)"


def test_put_overwrites_existing():
    """put() with same key replaces previous value."""
    content = "x"
    llm_cache.put("v1", content=content, function="test")
    llm_cache.put("v2", content=content, function="test")
    assert llm_cache.get(content=content, function="test") == "v2"


def test_get_with_wrong_function_returns_none():
    """Cache key is scoped to function — wrong function = miss."""
    content = "x"
    llm_cache.put("y", content=content, function="fn-a")
    result = llm_cache.get(content=content, function="fn-b")
    assert result is None


def test_get_with_wrong_model_returns_none():
    """Cache key is scoped to model — wrong model = miss."""
    content = "x"
    llm_cache.put("y", content=content, function="test", model_id="model-a")
    result = llm_cache.get(content=content, function="test", model_id="model-b")
    assert result is None


# ============================================================================
# cached_or_call
# ============================================================================


def test_cached_or_call_first_invokes_call_fn():
    """First call → calls call_fn, stores result, returns (output, hit=False)."""
    call_count = [0]

    def my_call():
        call_count[0] += 1
        return "LLM output"

    out, hit = llm_cache.cached_or_call(
        content="test", function="test", call_fn=my_call
    )
    assert out == "LLM output"
    assert hit is False
    assert call_count[0] == 1


def test_cached_or_call_second_uses_cache():
    """Second call with same key → skips call_fn, returns cached, hit=True."""
    call_count = [0]

    def my_call():
        call_count[0] += 1
        return "LLM output"

    llm_cache.cached_or_call(content="test", function="test", call_fn=my_call)
    out, hit = llm_cache.cached_or_call(
        content="test", function="test", call_fn=my_call
    )
    assert out == "LLM output"
    assert hit is True
    assert call_count[0] == 1  # NOT called again


def test_cached_or_call_speedup():
    """Cache hit is much faster than cache miss + slow call."""

    def slow_call():
        time.sleep(0.05)
        return "result"

    # First call: cache miss (slow)
    t0 = time.perf_counter()
    llm_cache.cached_or_call(content="speed", function="test", call_fn=slow_call)
    miss_ms = (time.perf_counter() - t0) * 1000

    # Second call: cache hit (fast)
    t0 = time.perf_counter()
    out, hit = llm_cache.cached_or_call(
        content="speed", function="test", call_fn=slow_call
    )
    hit_ms = (time.perf_counter() - t0) * 1000

    assert hit is True
    # Cache hit should be at least 10x faster
    assert hit_ms < miss_ms / 10, f"miss={miss_ms:.1f}ms, hit={hit_ms:.1f}ms"


def test_cached_or_call_doesnt_break_on_cache_write_failure():
    """If put() fails (e.g., DB locked), the call still returns the output."""
    from unittest.mock import patch

    content = "unique-12345"
    call_count = [0]

    def my_call():
        call_count[0] += 1
        return "output"

    with patch.object(llm_cache, "put", side_effect=RuntimeError("DB locked")):
        out, hit = llm_cache.cached_or_call(
            content=content, function="test", call_fn=my_call
        )
    # First call should still work despite put() failure
    assert out == "output"
    assert hit is False


# ============================================================================
# stats
# ============================================================================


def test_stats_empty_cache():
    """Empty cache → total_entries=0, by_function=[]."""
    s = llm_cache.stats()
    assert s["total_entries"] == 0
    assert s["by_function"] == []


def test_stats_counts_entries_by_function():
    """Multiple entries per function are counted."""
    for i in range(3):
        llm_cache.put(f"out-{i}", content=f"c{i}", function="extract_entities")
    for i in range(2):
        llm_cache.put(f"out-{i}", content=f"d{i}", function="classify_category")

    s = llm_cache.stats()
    assert s["total_entries"] == 5
    by_fn = {row["function"]: row["entries"] for row in s["by_function"]}
    assert by_fn["extract_entities"] == 3
    assert by_fn["classify_category"] == 2


# ============================================================================
# clear
# ============================================================================


def test_clear_all():
    """clear() with no args removes all entries."""
    llm_cache.put("x", content="a", function="test1")
    llm_cache.put("y", content="b", function="test2")
    result = llm_cache.clear()
    assert result == {"cleared": True, "function": None}
    assert llm_cache.stats()["total_entries"] == 0


def test_clear_by_function():
    """clear(function=...) only removes matching entries."""
    llm_cache.put("x", content="a", function="keep")
    llm_cache.put("y", content="b", function="drop")
    result = llm_cache.clear(function="drop")
    assert result == {"cleared": True, "function": "drop"}
    s = llm_cache.stats()
    by_fn = {row["function"]: row["entries"] for row in s["by_function"]}
    assert by_fn == {"keep": 1}


# ============================================================================
# Test runner
# ============================================================================


def _run_all() -> bool:
    """Run all test_* functions and report."""
    import inspect

    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    passed = failed = 0
    failed_names = []
    for name, fn in tests:
        # Run setup
        setup_fn = globals().get("setup_function")
        if setup_fn:
            setup_fn(None)
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed += 1
            failed_names.append((name, str(e)[:120]))
            print(f"  FAIL {name}: {e}")
        except Exception as e:
            failed += 1
            failed_names.append((name, f"{type(e).__name__}: {str(e)[:80]}"))
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
        finally:
            teardown_fn = globals().get("teardown_function")
            if teardown_fn:
                teardown_fn(None)
    print(f"\n{passed}/{passed + failed} tests passed")
    if failed_names:
        print(f"\nFailed tests:")
        for name, err in failed_names:
            print(f"  {name}: {err}")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
