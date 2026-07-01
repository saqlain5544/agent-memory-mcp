"""Tests for the v4.0 retrieval core (RRF, MMR, hybrid scoring).

Mathematical correctness + behavior verification.
"""

from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ov_mcp.core.retrieval import (
    _cosine,
    bm25_score,
    bm25_score_query,
    entity_overlap,
    estimate_tokens,
    hybrid_score,
    jaccard,
    mmr_rerank,
    normalize_scores,
    recency_boost,
    rrf_fuse,
    term_idf,
    truncate_to_tokens,
)


# ============================================================================
# normalize_scores
# ============================================================================


def test_normalize_scores_basic():
    """Min-max to [0, 1] preserves relative ordering."""
    out = normalize_scores([10.0, 20.0, 30.0])
    assert out == [0.0, 0.5, 1.0]
    assert all(0.0 <= v <= 1.0 for v in out)


def test_normalize_scores_empty():
    assert normalize_scores([]) == []


def test_normalize_scores_single():
    """Single score → 0.0 (no information)."""
    assert normalize_scores([42.0]) == [0.0]


def test_normalize_scores_all_equal():
    """All equal scores → all 0.0 (no variance to scale)."""
    out = normalize_scores([5.0, 5.0, 5.0])
    assert out == [0.0, 0.0, 0.0]


def test_normalize_scores_negative_values():
    """Min-max works with negative values too."""
    out = normalize_scores([-10.0, 0.0, 10.0])
    assert out == [0.0, 0.5, 1.0]


# ============================================================================
# term_idf / BM25
# ============================================================================


def test_term_idf_frequent_term_low_idf():
    """A term in every doc has very low IDF."""
    N = 100
    # df = N (term appears in all docs)
    idf = term_idf(df=N, N=N)
    assert idf < 0.5  # should be small (close to log(0.5/100.5+1) ≈ log(1.005) ≈ 0.005)

    # df = 1 (rare term)
    idf_rare = term_idf(df=1, N=N)
    assert idf_rare > 3.0  # should be high

    # IDF decreases as df increases (monotonic)
    idf_50 = term_idf(df=50, N=N)
    assert idf_50 < idf_rare


def test_term_idf_division_by_zero_protection():
    """term_idf handles edge cases."""
    # df = 0 (term not in corpus) shouldn't happen but shouldn't crash
    idf = term_idf(df=0, N=100)
    assert math.isfinite(idf)
    # Very small N
    idf_small = term_idf(df=1, N=1)
    assert math.isfinite(idf_small)


def test_bm25_score_higher_tf_higher_score():
    """More term occurrences → higher BM25 score."""
    score1 = bm25_score(tf=1, df=5, N=100, doc_len=100, avg_doc_len=100.0)
    score5 = bm25_score(tf=5, df=5, N=100, doc_len=100, avg_doc_len=100.0)
    assert score5 > score1
    assert score1 > 0


def test_bm25_score_shorter_doc_higher_score():
    """At same tf and df, shorter doc gets higher score (length normalization)."""
    # Doc with 10 tokens vs 1000 tokens, same tf=5
    score_short = bm25_score(tf=5, df=10, N=1000, doc_len=10, avg_doc_len=100.0)
    score_long = bm25_score(tf=5, df=10, N=1000, doc_len=1000, avg_doc_len=100.0)
    assert score_short > score_long


def test_bm25_score_query_empty():
    """Empty query or empty doc → 0."""
    assert bm25_score_query("", ["some", "doc"], {}, N=10, avg_doc_len=2.0) == 0.0
    assert bm25_score_query("query", [], {}, N=10, avg_doc_len=2.0) == 0.0


def test_bm25_score_query_matches():
    """Query terms that appear in doc get positive score."""
    score = bm25_score_query(
        "mlx embeddings",
        ["mlx", "is", "fast", "embeddings", "matter"],
        {"mlx": 5, "embeddings": 10},
        N=100,
        avg_doc_len=50.0,
    )
    assert score > 0


def test_bm25_score_query_no_match():
    """Query terms not in doc → 0."""
    score = bm25_score_query(
        "completely",
        ["unrelated", "words", "here"],
        {"completely": 1},
        N=10,
        avg_doc_len=3.0,
    )
    assert score == 0.0


# ============================================================================
# jaccard / entity_overlap
# ============================================================================


def test_jaccard_identical_sets():
    assert jaccard({"a", "b", "c"}, {"a", "b", "c"}) == 1.0


def test_jaccard_disjoint_sets():
    assert jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_partial_overlap():
    # |A∩B| = 1 (mlx), |A∪B| = 3 → 1/3
    assert abs(jaccard({"mlx", "embeddings"}, {"mlx", "vectors"}) - 1.0 / 3.0) < 1e-9


def test_jaccard_empty():
    assert jaccard(set(), set()) == 0.0
    assert jaccard({"a"}, set()) == 0.0


def test_entity_overlap_case_insensitive():
    """Entity overlap should normalize case."""
    sim = entity_overlap(["MLX", "Embeddings"], ["mlx", "embeddings"])
    assert sim == 1.0


def test_entity_overlap_realistic():
    """Realistic entity overlap scenario."""
    # Query mentions MLX, embeddings; memory mentions MLX, embeddings, vectors
    sim = entity_overlap(["MLX", "embeddings"], ["MLX", "embeddings", "vectors"])
    # 2/3
    assert abs(sim - 2.0 / 3.0) < 1e-9


# ============================================================================
# recency_boost
# ============================================================================


def test_recency_boost_fresh_is_one():
    """Just-created memory has boost=1.0."""
    now = time.time()
    assert recency_boost(created_at=now, now=now) == 1.0


def test_recency_boost_at_half_life_is_half():
    """Memory exactly at half_life_days old has boost=0.5."""
    now = time.time()
    half_life = 180
    old_ts = now - half_life * 86400
    boost = recency_boost(created_at=old_ts, now=now, half_life_days=half_life)
    # Allow tiny floating point drift
    assert abs(boost - 0.5) < 0.01


def test_recency_boost_at_two_half_lives_is_quarter():
    """2× half_life → 0.25 (exponential)."""
    now = time.time()
    half_life = 180
    old_ts = now - 2 * half_life * 86400
    boost = recency_boost(created_at=old_ts, now=now, half_life_days=half_life)
    assert abs(boost - 0.25) < 0.01


def test_recency_boost_future_clamps_to_one():
    """created_at in the future (clock skew) → 1.0 (don't penalize)."""
    now = time.time()
    future = now + 3600
    assert recency_boost(created_at=future, now=now) == 1.0


def test_recency_boost_zero_or_negative_created_at():
    """Unknown age → 0.5 (neutral score)."""
    assert recency_boost(created_at=0, now=time.time()) == 0.5
    assert recency_boost(created_at=-1, now=time.time()) == 0.5


# ============================================================================
# RRF
# ============================================================================


def test_rrf_fuse_single_list():
    """Single list returns its ranking."""
    out = rrf_fuse([("a", 0.9), ("b", 0.7), ("c", 0.5)])
    assert out[0][0] == "a"
    assert out[1][0] == "b"
    assert out[2][0] == "c"


def test_rrf_fuse_two_lists():
    """Two lists, doc ranked high in BOTH lists gets highest RRF score."""
    # list1 ranks b first, a second; list2 ranks b first, c second.
    # b is rank 1 in both → highest RRF score (1/61 + 1/61).
    # a is rank 2 in list1, missing from list2 → middle RRF.
    # c is rank 2 in list2, missing from list1 → middle RRF.
    out = rrf_fuse(
        [("b", 1.0), ("a", 0.9)],  # b > a
        [("b", 1.0), ("c", 0.9)],  # b > c
    )
    ids = [x[0] for x in out]
    # b should be first (rank 1 in both → 2/(k+1) score)
    assert ids[0] == "b"
    # a and c are tied (rank 2 in one list only → 1/(k+2))
    assert sorted(ids[1:]) == ["a", "c"]


def test_rrf_fuse_weights_change_ranking():
    """Higher weight for list1 makes list1's top result more likely to win."""
    out1 = rrf_fuse(
        [("a", 1.0), ("b", 0.5)],
        [("b", 1.0), ("a", 0.5)],
        weights=[1.0, 0.1],
    )
    out2 = rrf_fuse(
        [("a", 1.0), ("b", 0.5)],
        [("b", 1.0), ("a", 0.5)],
        weights=[0.1, 1.0],
    )
    # Weights [1, 0.1]: list1 dominates → a wins
    assert out1[0][0] == "a"
    # Weights [0.1, 1.0]: list2 dominates → b wins
    assert out2[0][0] == "b"


def test_rrf_fuse_empty_input():
    assert rrf_fuse() == []
    assert rrf_fuse([]) == []


def test_rrf_fuse_doc_only_in_one_list():
    """Doc only in one list still gets a score (lower than dual-list docs)."""
    out = rrf_fuse(
        [("a", 1.0), ("b", 0.5), ("c", 0.1)],  # c is in list 1
        [("a", 1.0), ("b", 0.5)],  # c is not in list 2
    )
    ids = [x[0] for x in out]
    # a and b should be at top (both lists)
    assert ids[0] in ("a", "b")
    assert ids[1] in ("a", "b")
    assert "c" in ids  # c is still in the output


def test_rrf_fuse_k_constant():
    """Different k values shift scores but preserve relative ranking."""
    out1 = rrf_fuse([("a", 1.0), ("b", 0.5)], k=60)
    out2 = rrf_fuse([("a", 1.0), ("b", 0.5)], k=10)
    # Same ordering
    assert [x[0] for x in out1] == [x[0] for x in out2]


# ============================================================================
# MMR
# ============================================================================


def test_mmr_rerank_empty():
    assert mmr_rerank([]) == []


def test_mmr_rerank_single():
    cands = [{"score": 0.9, "embedding": [1, 0, 0]}]
    out = mmr_rerank(cands)
    assert out == cands


def test_mmr_rerank_pure_relevance_lambda_one():
    """lambda=1.0 → pure relevance ranking (no diversity penalty)."""
    cands = [
        {"id": "a", "score": 0.9, "embedding": [1, 0, 0]},
        {"id": "b", "score": 0.7, "embedding": [0, 1, 0]},
    ]
    out = mmr_rerank(cands, lambda_=1.0, top_k=2)
    assert [c["id"] for c in out] == ["a", "b"]


def test_mmr_rerank_promotes_diversity():
    """High-relevance but near-duplicate docs get de-prioritized."""
    # Two near-duplicates (similar embeddings), one unique
    cands = [
        {"id": "a", "score": 0.9, "embedding": [1, 0, 0]},
        {"id": "b", "score": 0.85, "embedding": [0.99, 0.1, 0]},  # near-dup of a
        {"id": "c", "score": 0.6, "embedding": [0, 0, 1]},  # unique
    ]
    out = mmr_rerank(cands, lambda_=0.5, top_k=3)
    ids = [c["id"] for c in out]
    # First pick: a (highest relevance)
    # Second pick: c (more diverse than b which is near-dup of a)
    # Third pick: b (the leftover)
    assert ids[0] == "a"
    assert ids[1] == "c", f"expected diversity to pick c second, got {ids}"
    assert ids[2] == "b"


def test_mmr_rerank_respects_top_k():
    """Returns at most top_k results."""
    cands = [{"id": f"c{i}", "score": 0.5, "embedding": [1, 0, 0]} for i in range(10)]
    out = mmr_rerank(cands, top_k=3)
    assert len(out) == 3


def test_mmr_rerank_missing_embedding_falls_back():
    """Candidate without embedding doesn't break MMR — uses relevance only."""
    cands = [
        {"id": "a", "score": 0.9, "embedding": [1, 0, 0]},
        {"id": "b", "score": 0.8},  # no embedding
        {"id": "c", "score": 0.7, "embedding": [0, 1, 0]},
    ]
    out = mmr_rerank(cands, lambda_=0.5, top_k=3)
    assert len(out) == 3
    # b should still be selected (relevance alone)
    assert any(c["id"] == "b" for c in out)


# ============================================================================
# hybrid_score
# ============================================================================


def test_hybrid_score_default_weights_sum_to_one():
    """Default weights sum to 1.0 (no renormalization needed)."""
    score = hybrid_score(
        bm25_norm=1.0,
        cosine_norm=1.0,
        entity_overlap_norm=1.0,
        recency_norm=1.0,
    )
    # All signals at max → score = sum of weights = 1.0
    assert abs(score - 1.0) < 1e-9


def test_hybrid_score_zero_signals_zero_score():
    score = hybrid_score(
        bm25_norm=0.0,
        cosine_norm=0.0,
        entity_overlap_norm=0.0,
        recency_norm=0.0,
    )
    assert score == 0.0


def test_hybrid_score_bm25_dominant():
    """With default weights, BM25 + cosine dominate (0.8 total weight)."""
    # Both BM25 and cosine at 0.5; entity at 0; recency at default 0.5
    score = hybrid_score(bm25_norm=0.5, cosine_norm=0.5)
    # 0.4*0.5 + 0.4*0.5 + 0.15*0.0 + 0.05*0.5 = 0.425
    assert abs(score - 0.425) < 1e-9


def test_hybrid_score_custom_weights():
    """Custom weights work and sum check is user's responsibility."""
    score = hybrid_score(
        bm25_norm=1.0,
        cosine_norm=0.0,
        entity_overlap_norm=0.0,
        recency_norm=0.0,
        weights={"bm25": 1.0, "cosine": 0.0, "entity": 0.0, "recency": 0.0},
    )
    assert score == 1.0


# ============================================================================
# Token truncation
# ============================================================================


def test_truncate_to_tokens_short_text():
    """Text shorter than max_tokens returned as-is."""
    text = "hello world"
    assert truncate_to_tokens(text, max_tokens=100) == text


def test_truncate_to_tokens_long_text():
    """Long text gets truncated with ellipsis."""
    text = "x " * 1000  # ~1000 chars = ~250 tokens
    out = truncate_to_tokens(text, max_tokens=50)  # max 200 chars
    assert len(out) <= 210  # 200 + ellipsis + word-boundary slack
    assert out.endswith("...")


def test_truncate_to_tokens_word_boundary():
    """Truncation prefers word boundaries (doesn't cut mid-word)."""
    text = "alpha beta gamma " * 100  # 1700 chars
    out = truncate_to_tokens(text, max_tokens=10)  # max 40 chars
    # Should end with ellipsis and not cut mid-word
    assert out.endswith("...")
    # The cut should be at a space — strip the ellipsis and check
    body = out[:-3] if out.endswith("...") else out
    assert not body.endswith(" "), f"trailing space: {body!r}"
    # Should not be in the middle of "alpha", "beta", or "gamma"
    last_word = body.split()[-1]
    assert last_word in ("alpha", "beta", "gamma"), f"cut mid-word: {last_word}"


def test_truncate_to_tokens_empty():
    assert truncate_to_tokens("", 10) == ""


def test_estimate_tokens_basic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("hello world") == 3  # 11 chars / 4 = 2.75 → 3
    assert estimate_tokens("a" * 100) == 25


# ============================================================================
# _cosine (internal helper)
# ============================================================================


def test_cosine_identical():
    assert _cosine([1, 0, 0], [1, 0, 0]) == 1.0


def test_cosine_orthogonal():
    assert _cosine([1, 0, 0], [0, 1, 0]) == 0.0


def test_cosine_opposite():
    assert _cosine([1, 0, 0], [-1, 0, 0]) == -1.0


def test_cosine_zero_vector():
    """Zero vector has no direction → returns 0 (avoid div by zero)."""
    assert _cosine([0, 0, 0], [1, 2, 3]) == 0.0
    assert _cosine([1, 2, 3], [0, 0, 0]) == 0.0


def test_cosine_mismatched_lengths():
    assert _cosine([1, 2], [1, 2, 3]) == 0.0
    assert _cosine([], []) == 0.0


def test_cosine_known_value():
    """Verify with a known cosine value."""
    # a = (1, 1), b = (1, 0): cos = (1·1 + 1·0) / (sqrt(2) · 1) = 1/sqrt(2) ≈ 0.7071
    val = _cosine([1, 1], [1, 0])
    assert abs(val - 1.0 / math.sqrt(2)) < 1e-9


# ============================================================================
# Test runner
# ============================================================================


def _run_all() -> bool:
    """Run all test_* functions and report."""
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    passed = failed = 0
    failed_names = []
    for name, fn in tests:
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
    print(f"\n{passed}/{passed + failed} tests passed")
    if failed_names:
        print(f"\nFailed tests:")
        for name, err in failed_names:
            print(f"  {name}: {err}")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
