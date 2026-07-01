"""Hybrid retrieval engine — v4.0.

Combines four signals to rank memories:
  1. BM25 score (sparse lexical from FTS5)
  2. Dense cosine (bge-m3 embedding similarity via sqlite-vec)
  3. Entity overlap (Jaccard similarity between query/memory entities)
  4. Recency boost (exponential decay)

Then applies:
  - Reciprocal Rank Fusion (RRF) — Cormack et al. 2009
  - Maximal Marginal Relevance (MMR) — Carbonell & Goldstein 1998

Why this matters:
  Naive cosine treats every query as a point in embedding space and finds
  the nearest neighbors. But the embedding model has no idea about:
    - Term frequency / rare-term importance (BM25 handles this)
    - "How new is this?" (recency boost)
    - Entity overlap (semantic match beyond surface words)

  Hybrid retrieval is the universal winning pattern in production search
  (Elasticsearch, Vespa, Pinecone, Cohere all use it).

Sound math:
  - BM25: Robertson et al. 1994, with k1=1.2, b=0.75 (industry default)
  - Cosine similarity: dot(a,b) / (||a|| * ||b||)
  - RRF: 1/(k + rank), k=60 (Cormack et al. 2009)
  - MMR: λ·sim(d,q) - (1-λ)·max_sim(d,selected) (Carbonell & Goldstein 1998)
  - Jaccard: |A∩B| / |A∪B|
  - Recency: e^(-age_days / half_life)
"""

from __future__ import annotations

import math
import re
import time
from typing import Optional


# ============================================================================
# Score normalization
# ============================================================================


def normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize a list of scores to [0, 1].

    If all scores are equal (or there's only 1), returns 0.0 for each
    (no information). If empty list, returns empty list.

    Min-max normalization is standard for combining different scoring
    functions — each signal contributes proportionally.
    """
    if not scores:
        return []
    if len(scores) == 1:
        return [0.0]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


# ============================================================================
# BM25 — single-document relevance
# ============================================================================
# Note: FTS5 returns the BM25 score natively when the rank function is set
# to 'bm25()'. We get it from the query plan. For per-term BM25 we use the
# idf-based formula: log((N - df + 0.5) / (df + 0.5))


def term_idf(df: int, N: int) -> float:
    """BM25 inverse-document-frequency for a term.

    Robertson-Walker IDF formula:
      idf(t) = log((N - df + 0.5) / (df + 0.5) + 1)
    """
    return math.log((N - df + 0.5) / (df + 0.5) + 1.0)


def bm25_score(
    tf: int,  # term frequency in document
    df: int,  # document frequency (docs containing term)
    N: int,  # total docs
    doc_len: int,  # length of this doc in tokens
    avg_doc_len: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """Robertson BM25 score for a single term in a single document.

    Standard formula:
      BM25(t,d) = IDF(t) · (tf · (k1 + 1)) / (tf + k1 · (1 - b + b · |d|/avgdl))
    """
    idf = term_idf(df, N)
    tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / max(avg_doc_len, 1)))
    return idf * tf_norm


def bm25_score_query(
    query: str,
    doc_tokens: list[str],
    doc_freqs: dict[str, int],  # term → doc frequency
    N: int,
    avg_doc_len: float,
) -> float:
    """Score a document against a query using BM25.

    Args:
      query: the search query (will be tokenized)
      doc_tokens: list of tokens in the document
      doc_freqs: mapping term → number of docs containing it (corpus-wide)
      N: total docs in corpus
      avg_doc_len: average doc length in tokens
    """
    q_tokens = _tokenize(query)
    if not q_tokens or not doc_tokens:
        return 0.0

    # TF map for this doc
    tf_map: dict[str, int] = {}
    for tok in doc_tokens:
        tf_map[tok] = tf_map.get(tok, 0) + 1

    doc_len = len(doc_tokens)
    score = 0.0
    for qt in q_tokens:
        tf = tf_map.get(qt, 0)
        if tf == 0:
            continue
        df = doc_freqs.get(qt, 0)
        if df == 0:
            continue
        score += bm25_score(tf, df, N, doc_len, avg_doc_len)
    return score


# ============================================================================
# Tokenization (lightweight)
# ============================================================================

# Simple word boundary + lowercase. SQLite FTS5 with the unicode61 tokenizer
# is the authoritative tokenizer for our storage; this is for in-memory BM25.
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text or "")]


# ============================================================================
# Entity overlap — Jaccard similarity
# ============================================================================


def jaccard(set_a: set, set_b: set) -> float:
    """Jaccard similarity: |A∩B| / |A∪B|.

    Returns 0.0 if both sets are empty. Symmetric.
    """
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def entity_overlap(
    query_entities: list[str],
    memory_entities: list[str],
) -> float:
    """Jaccard similarity between two entity lists (case-insensitive)."""
    qa = {e.strip().lower() for e in query_entities if e}
    ma = {e.strip().lower() for e in memory_entities if e}
    return jaccard(qa, ma)


# ============================================================================
# Recency boost — exponential decay
# ============================================================================


def recency_boost(
    created_at: float,
    now: Optional[float] = None,
    half_life_days: float = 180.0,
) -> float:
    """Exponential decay: e^(-age_days · ln2 / half_life).

    At age=0, returns 1.0. At age=half_life, returns 0.5. At age=2*half_life, returns 0.25.
    """
    if created_at <= 0:
        return 0.5  # unknown age — give a neutral score
    if now is None:
        now = time.time()
    age_seconds = max(0.0, now - created_at)
    age_days = age_seconds / 86400.0
    # e^(-age · ln2 / half_life) = (0.5)^(age/half_life)
    return math.pow(0.5, age_days / max(half_life_days, 1.0))


# ============================================================================
# Reciprocal Rank Fusion (RRF)
# ============================================================================


def rrf_fuse(
    *ranked_lists: list[tuple],
    weights: Optional[list[float]] = None,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion — combine multiple ranked lists.

    Standard formula (Cormack et al. 2009):
      RRF(d) = Σ_i  w_i / (k + rank_i(d))

    Args:
      *ranked_lists: variable number of ranked lists. Each is a list of
        (doc_id, score) tuples already sorted by score desc.
      weights: optional per-list weights. Defaults to 1.0 each.
      k: damping constant (paper uses 60).

    Returns:
      List of (doc_id, rrf_score) sorted by rrf_score desc.
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    rrf_scores: dict[str, float] = {}
    for weight, lst in zip(weights, ranked_lists):
        for rank, item in enumerate(lst, start=1):
            doc_id = item[0]  # first element is the id
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + weight / (k + rank)

    # Sort by RRF score desc
    return sorted(rrf_scores.items(), key=lambda x: -x[1])


# ============================================================================
# Maximal Marginal Relevance (MMR)
# ============================================================================


def mmr_rerank(
    candidates: list[dict],
    lambda_: float = 0.7,
    top_k: int = 10,
    score_key: str = "score",
    embedding_key: str = "embedding",
) -> list[dict]:
    """MMR reranking — pick top_k with diversity.

    Carbonell & Goldstein 1998:
      MMR(d) = λ · relevance(d) - (1-λ) · max_{d' ∈ selected} sim(d, d')

    Args:
      candidates: list of dicts, each with `score_key` and `embedding_key`
      lambda_: relevance vs diversity tradeoff (1.0 = pure relevance, 0.0 = pure diversity)
      top_k: number of results to return
      score_key: key for relevance score in candidate dicts
      embedding_key: key for embedding vector in candidate dicts
    """
    if not candidates:
        return []
    if lambda_ >= 1.0:
        return sorted(candidates, key=lambda c: -c[score_key])[:top_k]

    # Work on a copy
    remaining = list(candidates)
    selected = []

    while remaining and len(selected) < top_k:
        if not selected:
            # First pick: highest relevance
            best = max(remaining, key=lambda c: c[score_key])
            selected.append(best)
            remaining.remove(best)
        else:
            # Subsequent picks: balance relevance vs max similarity to selected
            def mmr_score(c: dict) -> float:
                relevance = c[score_key]
                # Compute max similarity to already-selected candidates
                max_sim = 0.0
                c_emb = c.get(embedding_key)
                if c_emb:
                    for s in selected:
                        s_emb = s.get(embedding_key)
                        if s_emb:
                            sim = _cosine(c_emb, s_emb)
                            if sim > max_sim:
                                max_sim = sim
                return lambda_ * relevance - (1.0 - lambda_) * max_sim

            best = max(remaining, key=mmr_score)
            selected.append(best)
            remaining.remove(best)

    return selected


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity. Returns 0.0 if either is empty or zero."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ============================================================================
# Hybrid score fusion
# ============================================================================


def hybrid_score(
    *,
    bm25_norm: float,
    cosine_norm: float,
    entity_overlap_norm: float = 0.0,
    recency_norm: float = 0.5,
    weights: Optional[dict] = None,
) -> float:
    """Combine four normalized signals into a single score.

    Default weights: bm25=0.4, cosine=0.4, entity=0.15, recency=0.05.
    Sum must be ≤ 1.0 (we don't renormalize — small scores leave headroom).

    Why these weights:
      - BM25 + cosine dominant: most evidence is in lexical + dense match
      - Entity overlap is bonus signal — only helps when both sides have entities
      - Recency is tiny: time shouldn't override relevance, just break ties
    """
    w = weights or {
        "bm25": 0.4,
        "cosine": 0.4,
        "entity": 0.15,
        "recency": 0.05,
    }
    return (
        w["bm25"] * bm25_norm
        + w["cosine"] * cosine_norm
        + w.get("entity", 0.0) * entity_overlap_norm
        + w["recency"] * recency_norm
    )


# ============================================================================
# Text truncation (token-aware)
# ============================================================================


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximately `max_tokens` tokens.

    Heuristic: 1 token ≈ 4 chars (English) or 1.5 chars (code).
    Uses 4 chars/token as a conservative upper bound.

    For precise token counts we'd use tiktoken, but that's a 50MB
    dependency for ~10% accuracy gain. Heuristic is fine for budgeting.
    """
    if not text:
        return ""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    # Truncate at word boundary if possible
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    if last_space > max_chars * 0.8:  # only if we don't lose too much
        truncated = truncated[:last_space]
    return truncated + "..."


def estimate_tokens(text: str) -> int:
    """Rough token count estimate. Returns ceil(len/4)."""
    if not text:
        return 0
    return (len(text) + 3) // 4
