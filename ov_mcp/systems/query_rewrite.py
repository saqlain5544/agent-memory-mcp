"""Query rewriting (Phase 2.2).

Addresses accuracy failure A6: query term mismatch.
"verse" vs "ayah", "memory" vs "memor" — typos and synonyms return 0 hits.

Strategy: generate 2-3 query variants, search each, fuse via RRF.

Variants generated:
1. Original query (always included)
2. Synonym substitutions (handcrafted table for known domains)
3. Stem/suffix variations (simple: strip trailing 's', 'ing', 'tion')
4. Embedding-based expansion: find nearest-neighbor entities via cooccurrence
   (future work — not in this version)

Conservative: don't over-rewrite. Up to 4 variants total. If original
query already returns good results, additional variants add noise.
"""

from __future__ import annotations

from typing import Optional

# Handcrafted synonym table for known domains.
# Loaded from environment variable AGENT_MEMORY_SYNONYMS if set
# (JSON object), else defaults below.
import json
import os

_DEFAULT_SYNONYMS: dict[str, list[str]] = {
    # Quranic analysis domain
    "verse": ["ayah"],
    "ayah": ["verse"],
    "sura": ["surah"],
    "surah": ["sura", "chapter"],
    "chapter": ["surah"],
    "root": ["جذر"],
    "concept": ["theme", "idea"],
    "theme": ["concept"],
    "verb": ["fi'l", " فعل"],
    "noun": ["ism", " اسم"],
    # Code domain
    "config": ["configuration", "settings"],
    "settings": ["config", "configuration"],
    "migration": ["schema update", "alter table"],
    "schema": ["structure", "model"],
    "function": ["func", "method"],
    "method": ["function"],
    "param": ["parameter", "argument"],
    "arg": ["argument", "parameter"],
    # General
    "doc": ["documentation", "docs"],
    "info": ["information"],
    "intro": ["introduction", "overview"],
    "ref": ["reference"],
    "util": ["utility", "helper"],
    "lib": ["library"],
}

# Load custom synonyms from env
_env_synonyms = os.environ.get("AGENT_MEMORY_SYNONYMS")
if _env_synonyms:
    try:
        _custom = json.loads(_env_synonyms)
        if isinstance(_custom, dict):
            _DEFAULT_SYNONYMS.update(_custom)
    except Exception:
        pass


# Common suffixes to strip for stemming. Cheap Porter-style approximation.
# Order matters: longer suffixes first so "ation" wins over "tion" etc.
_SUFFIXES = ("ation", "tion", "ing", "ies", "ed", "er", "es", "s")


def _strip_suffix(word: str) -> str:
    """Light stemmer — strips common suffixes if word is >=5 chars.

    Not linguistically correct; just enough to catch common variants
    like "memories" → "memory", "running" → "runn".
    """
    if len(word) < 5:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            # -ies → -y (e.g. "queries" → "query", "cities" → "city")
            if suf == "ies" and len(word) > 4:
                return word[:-3] + "y"
            return word[: -len(suf)]
    return word


def _tokenize(query: str) -> list[str]:
    """Split query into lowercase tokens, stripping punctuation.

    Splits on whitespace AND common punctuation so tokens like "verse,"
    or "ayah." match "verse"/"ayah" in synonym tables.
    """
    import re

    # Replace any non-alphanumeric run (whitespace + punctuation) with a space,
    # then split. Keeps the ASCII letters + Unicode letter categories.
    cleaned = re.sub(r"[^\w]+", " ", query.lower().strip(), flags=re.UNICODE)
    return [t for t in cleaned.split() if t]


def _synonym_substitutions(query: str) -> list[str]:
    """Replace synonym terms; return list of variants (deduped).

    Single-replacement: substitutes one term at a time. Multi-replacement
    is rare and would create 2^N variants which is too noisy.
    """
    tokens = _tokenize(query)
    variants: set[str] = set()

    for i, tok in enumerate(tokens):
        if tok in _DEFAULT_SYNONYMS:
            for syn in _DEFAULT_SYNONYMS[tok]:
                new_tokens = list(tokens)
                new_tokens[i] = syn
                variants.add(" ".join(new_tokens))
        # Also try with the term itself replaced by all known synonym
        # counterparts (bidirectional).
        for orig, syns in _DEFAULT_SYNONYMS.items():
            if tok == orig:
                for syn in syns:
                    new_tokens = list(tokens)
                    new_tokens[i] = syn
                    variants.add(" ".join(new_tokens))
            elif tok in syns:
                new_tokens = list(tokens)
                new_tokens[i] = orig
                variants.add(" ".join(new_tokens))

    return list(variants)


def _stem_variants(query: str) -> list[str]:
    """Generate variants with stripped suffixes.

    Example: "memories schema" → ["memor schema", "memory schema",
    "memor schemata"] (only if terms >= 5 chars).
    """
    tokens = _tokenize(query)
    variants: set[str] = set()

    # Strip one suffix from each long-enough token
    new_tokens = [_strip_suffix(t) for t in tokens]
    if new_tokens != tokens:
        variants.add(" ".join(new_tokens))

    # Strip every combination (cap at 3 variants)
    for i, t in enumerate(tokens):
        if len(t) >= 5:
            stripped = _strip_suffix(t)
            if stripped != t:
                nt = list(tokens)
                nt[i] = stripped
                variants.add(" ".join(nt))
                if len(variants) >= 3:
                    break
    return list(variants)


def rewrite_query(
    query: str,
    *,
    max_variants: int = 4,
    include_stemming: bool = True,
) -> list[str]:
    """Generate query variants for cross-variant RRF fusion.

    Returns a list starting with the original query, followed by up to
    max_variants - 1 variants (synonyms first, then stems).

    The original is always first so single-variant callers get the
    verbatim query. Cross-variant RRF handles the rest.

    Phase 2.2 — addresses accuracy failure A6.
    """
    if not query or not query.strip():
        return [query]

    variants: list[str] = [query]
    seen = {query}

    def _add(v: str) -> None:
        v_norm = v.strip()
        if v_norm and v_norm != query and v_norm not in seen:
            variants.append(v_norm)
            seen.add(v_norm)

    # Synonym substitutions first (more likely to be correct than stems)
    for v in _synonym_substitutions(query):
        _add(v)
        if len(variants) >= max_variants:
            return variants

    # Stem variants
    if include_stemming:
        for v in _stem_variants(query):
            _add(v)
            if len(variants) >= max_variants:
                return variants

    return variants


__all__ = ["rewrite_query"]
