"""Tag schema + validators — domain-aware tag taxonomy.

Defines a prefix-based taxonomy for the user's two main workflows:
  - Quranic analysis: `quran:root:*`, `quran:surah:*`, `quran:ayah:*`,
                       `quran:concept:*`, `quran:school:*`
  - Code work:        `code:module:*`, `code:function:*`, `code:file:*`
  - Cross-cutting:    `user:*`, `project:*` (reserved; the actual
                       container tags are added by compute_container_tag)

Why: tags are how the agent navigates a corpus. With a schema, you can
ask "everything tagged `quran:root:b-k-r`" reliably; without one, a
typo (`quran:roots:bkr`) silently excludes results. The co-occurrence
index (see ov_mcp.systems.cooccurrence) treats tags with known prefixes
as entities — schema-validated tags = automatic graph nodes.

Behavior
--------
- Tags with KNOWN prefixes are validated at save time. Invalid tags
  raise ValueError so callers fix typos before persistence.
- Tags with UNKNOWN prefixes pass through unchanged (freeform).
- `normalize_tag(tag)` is idempotent and lowercased for known prefixes.
- Helpers like `make_root_tag("b-k-r")` build correctly-cased tags.

Cost
----
- Validation is regex + lowercasing — sub-microsecond per tag.
- `coerce_tags()` in ov_mcp/core/normalize.py calls these validators
  on every memory_save and file_add. Cost is negligible.
"""

from __future__ import annotations

import re
from typing import Optional


# ============================================================================
# Prefix taxonomy
# ============================================================================
# Tuples of (prefix, kind, regex_after_colon). The regex is applied to the
# portion after the prefix; full match = valid. Groups capture canonical
# fields when relevant (e.g. surah number, ayah number).
# ============================================================================

_PREFIXES: list[tuple[str, str, re.Pattern]] = [
    # Quran: consonantal roots are 1-4 letters (e.g. k-f-r, r-ḥ-m, $yA).
    # We accept ASCII transliteration OR the 28-letter Arabic alphabet
    # (excluding vowels alif/ya/waw as long vowels — but they appear as
    # consonants in roots, so we allow them). Case-insensitive.
    (
        "quran:root:",
        "root",
        re.compile(r"^([A-Za-z$Ḍḥṣḍṭẓʿʾāʕʔ\-]{1,5})$"),
    ),
    (
        "quran:surah:",
        "surah",
        re.compile(r"^(\d{1,3})$"),  # 1-114; we'll range-check below
    ),
    (
        "quran:ayah:",
        "ayah",
        re.compile(r"^(\d{1,3}):(\d{1,3})$"),  # surah:ayah
    ),
    (
        "quran:concept:",
        "concept",
        re.compile(r"^([a-z0-9][a-z0-9\-]{0,40})$"),  # slug
    ),
    (
        "quran:school:",
        "school",
        re.compile(r"^([a-z0-9][a-z0-9\-]{0,40})$"),  # slug
    ),
    (
        "code:module:",
        "module",
        re.compile(r"^([a-z0-9][a-z0-9\-_\.\/]{0,80})$"),  # module path (raw or slug)
    ),
    (
        "code:function:",
        "function",
        re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]{0,60})$"),
    ),
    (
        "code:file:",
        "file",
        re.compile(r"^([a-zA-Z0-9_\-\.\/]{1,200})$"),
    ),
    # Project / user cross-cutting tags. Generic slug-shaped values.
    # The kind is the parent word (e.g. "project") which triggers
    # multi-prefix extraction: "project X" tries every `project:*`
    # prefix as a candidate. The boost then matches the actual stored
    # tag. See extract_query_entities for the multi-prefix logic.
    (
        "project:file:",
        "project",
        re.compile(r"^([a-zA-Z0-9_\-\.]{1,200})$"),
    ),
    (
        "project:tool:",
        "project",
        re.compile(r"^([a-zA-Z0-9_\-]{1,100})$"),
    ),
    (
        "project:path:",
        "project",
        re.compile(r"^([a-zA-Z0-9_\-\.\/]{1,300})$"),
    ),
    (
        "user:",
        "user",
        re.compile(r"^([a-zA-Z0-9_\-]{1,80})$"),
    ),
]


# Range constraints (some prefixes accept a numeric range, not just format).
_RANGE_CHECKS: dict[str, callable] = {
    "quran:surah:": lambda m: 1 <= int(m.group(1)) <= 114,
    "quran:ayah:": lambda m: (
        1 <= int(m.group(1)) <= 114 and 1 <= int(m.group(2)) <= 300
    ),
}


# Map kind → prefix (for get_kind lookup).
_KIND_TO_PREFIX = {kind: prefix for prefix, kind, _ in _PREFIXES}


# ============================================================================
# Helpers — build a tag from raw input
# ============================================================================


def _slugify_concept(s: str) -> str:
    """Lowercase + replace non-alphanumeric with hyphens. Strip leading/trailing hyphens.

    Preserves Unicode letters so diacritics like ḥ, ī, ʿ survive as their
    closest ASCII transliteration (or, when transliteration fails, they're
    dropped). For full Arabic-script preservation, use Unicode-aware
    slugifiers — but those can break FTS5 tokenization, so we stick to
    ASCII slugs for now.
    """
    s = s.strip().lower()
    # Transliterate common Arabic diacritics before stripping the rest.
    s = s.replace("ḥ", "h").replace("ḍ", "d").replace("ṣ", "s")
    s = s.replace("ṭ", "t").replace("ẓ", "z").replace("ʿ", "").replace("ʾ", "")
    s = s.replace("ā", "a").replace("ī", "i").replace("ū", "u")
    s = re.sub(r"[^a-z0-9]+", "-", s)
    return s.strip("-")


def make_root_tag(root: str) -> str:
    """`quran:root:b-k-r` from `b-k-r` (or `BKR`, `bkr`, etc)."""
    root = root.strip().lower()
    return f"quran:root:{root}"


def make_surah_tag(num: int) -> str:
    """`quran:surah:2` from int 2. Range-checks."""
    if not (1 <= num <= 114):
        raise ValueError(f"surah number must be 1-114, got {num}")
    return f"quran:surah:{num}"


def make_ayah_tag(surah: int, ayah: int) -> str:
    """`quran:ayah:2:183` from (2, 183)."""
    if not (1 <= surah <= 114):
        raise ValueError(f"surah must be 1-114, got {surah}")
    if not (1 <= ayah <= 300):
        raise ValueError(f"ayah must be 1-300, got {ayah}")
    return f"quran:ayah:{surah}:{ayah}"


def make_concept_tag(concept: str) -> str:
    """`quran:concept:tawhid` from `tawhid` (or `Tawḥīd` etc)."""
    slug = _slugify_concept(concept)
    if not slug:
        raise ValueError(f"concept {concept!r} slugifies to empty string")
    return f"quran:concept:{slug}"


def make_school_tag(school: str) -> str:
    slug = _slugify_concept(school)
    if not slug:
        raise ValueError(f"school {school!r} slugifies to empty string")
    return f"quran:school:{slug}"


def make_module_tag(path: str) -> str:
    """`code:module:ov-mcp-memories` from `ov_mcp/memories.py` etc.

    Strips extension, replaces `/` and `.` with `-`, lowercases.
    """
    p = path.strip().lower()
    p = re.sub(r"\.[a-z0-9]+$", "", p)  # strip extension
    p = re.sub(r"[^a-z0-9]+", "-", p)
    p = p.strip("-")
    if not p:
        raise ValueError(f"module path {path!r} slugifies to empty string")
    return f"code:module:{p}"


def make_function_tag(name: str) -> str:
    return f"code:function:{name.strip()}"


def make_file_tag(path: str) -> str:
    return f"code:file:{path.strip()}"


# ============================================================================
# Validation + normalization
# ============================================================================


def get_kind(tag: str) -> Optional[str]:
    """Return the tag's kind ('root', 'surah', 'concept', ...) or None.

    Kind is the second tuple element in _PREFIXES. None means freeform.
    """
    for prefix, kind, _ in _PREFIXES:
        if tag.startswith(prefix):
            return kind
    return None


def validate_tag(tag: str) -> tuple[bool, str]:
    """Validate a single tag. Returns (ok, normalized_or_reason).

    - Tag with KNOWN prefix: validated against regex + range. Returns
      (True, normalized) on success, (False, reason) on failure.
    - Tag with UNKNOWN prefix: pass-through, (True, tag) always.
    - Empty / non-string: (False, 'empty_tag').
    """
    if not isinstance(tag, str) or not tag.strip():
        return False, "empty_tag"
    tag = tag.strip()
    for prefix, kind, regex in _PREFIXES:
        if not tag.startswith(prefix):
            continue
        body = tag[len(prefix) :]
        m = regex.match(body)
        if not m:
            return False, f"{kind}_format_invalid:{body!r}"
        range_check = _RANGE_CHECKS.get(prefix)
        if range_check and not range_check(m):
            return False, f"{kind}_out_of_range:{body!r}"
        # Normalize: lowercase the body for consistency.
        normalized = prefix + body.lower()
        return True, normalized
    # Unknown prefix — pass through
    return True, tag


def validate_tags(tags: list[str]) -> tuple[list[str], list[str]]:
    """Validate a list of tags. Returns (kept, rejected_with_reason).

    Rejects (drops from output) tags that fail validation. The caller
    decides what to do with rejections (log, raise, return as warnings).
    """
    kept: list[str] = []
    rejected: list[str] = []
    for t in tags:
        ok, result = validate_tag(t)
        if ok:
            kept.append(result)
        else:
            rejected.append(result)
    return kept, rejected


def normalize_tag(tag: str) -> str:
    """Normalize a single tag. Raises ValueError on invalid KNOWN-prefix tag.

    Use validate_tag() if you want graceful handling.
    """
    ok, result = validate_tag(tag)
    if not ok:
        raise ValueError(f"invalid tag {tag!r}: {result}")
    return result


def extract_entities(tags: list[str]) -> list[str]:
    """Return the subset of tags that have known entity prefixes.

    These are the tags the co-occurrence index will treat as entities
    (graph nodes). Freeform tags are ignored.
    """
    return [t for t in tags if get_kind(t) is not None]


# ============================================================================
# Query-side entity extraction (for boost)
# ============================================================================
#
# `extract_query_entities(query)` reads the query text and produces a set
# of canonical entity tags like {'quran:root:nhr', 'code:module:foo'} that
# downstream ranking can match against result tags. This is schema-driven:
# it iterates PREFIXES and looks for "<kind> <value>" patterns in the
# query where <value> matches the prefix's value regex.
#
# Per-prefix normalizers (slugifiers) produce alternate forms so that
# e.g. a query "root b-sh-r" matches a stored tag "quran:root:b$k" — both
# slugify to "bshr". Slugifiers are registered in _SLUGIFIERS; adding a
# new prefix needs no extraction-side changes, just (optionally) a
# slugifier if the prefix has a transliteration scheme.
# ============================================================================


# Per-prefix slugifier registry. Key is the prefix (with trailing colon).
# Value is a callable that takes a raw value and returns the canonical
# ASCII slug, or empty string if unslugifiable. The result is appended
# to the entity set as a SECOND form so both raw and slugified tags
# match at boost time.
_SLUGIFIERS: dict[str, callable] = {}


def register_slugifier(prefix: str):
    """Decorator: register a slugifier for a tag prefix.

    Example:
        @register_slugifier("quran:root:")
        def _slugify_root(value):
            # transliterate Buckwalter + strip hyphens
            ...
    """

    def deco(fn):
        _SLUGIFIERS[prefix] = fn
        return fn

    return deco


@register_slugifier("quran:root:")
def _slugify_quran_root(value: str) -> str:
    """Buckwalter → ASCII for Quranic root transliterations.

    Examples:
      'b-k-r'  → 'bkr'
      'r-h-m'  → 'rhm'
      'b$k'    → 'bshk'  (Buckwalter $ = sh)
      'b-sh-r' → 'bshr'
      '$yA'    → 'shya'
      'nhr'    → 'nhr'
    """
    if not value:
        return ""
    import re as _re

    s = value.lower()
    # Buckwalter consonants (subset relevant to root tags)
    buckwalter = {
        "$": "sh",
        "ḍ": "d",
        "ḥ": "h",
        "ṣ": "s",
        "ṭ": "t",
        "ẓ": "z",
        "ʿ": "",
        "ʾ": "",
        "ā": "a",
        "ī": "i",
        "ū": "u",
    }
    for bw, ascii_eq in buckwalter.items():
        s = s.replace(bw, ascii_eq)
    s = _re.sub(r"[^a-z0-9]+", "", s)
    return s


@register_slugifier("code:module:")
def _slugify_code_module(value: str) -> str:
    """Module path → tag slug (matches make_module_tag's slugification).

    Strips the file extension first, then converts EVERY non-alphanumeric
    run to a single dash. This is identical to make_module_tag's logic,
    which uses `re.sub(r"[^a-z0-9]+", "-", p)` (handles underscores,
    slashes, dots, hyphens all the same way). Without this, query
    extraction of `ov_mcp/memories.py` would slugify to `ov_mcp-memories`
    (underscore preserved) but the stored tag is `ov-mcp-memories`
    (underscore → dash), so the boost wouldn't fire.

    Examples:
      'ov_mcp/memories.py'  → 'ov-mcp-memories'
      'ov_mcp.core'         → 'ov-mcp-core'
      'ov-mcp-format'       → 'ov-mcp-format'
    """
    if not value:
        return ""
    import re as _re

    s = value.lower()
    # Strip trailing file extension (e.g. '.py', '.js', '.ts')
    s = _re.sub(r"\.[a-z0-9]+$", "", s)
    # Convert every non-alphanumeric run to a single dash (matches
    # make_module_tag's `re.sub(r"[^a-z0-9]+", "-", p)` exactly).
    s = _re.sub(r"[^a-z0-9]+", "-", s)
    s = s.strip("-")
    return s


@register_slugifier("code:file:")
def _slugify_code_file(value: str) -> str:
    """File path → tag slug. Keeps the extension; same rules as module.

    Examples:
      'ov_mcp/systems/cross_search.py' → 'ov-mcp-systems-cross-search-py'
      'README.md'                       → 'readme-md'
    """
    if not value:
        return ""
    import re as _re

    s = value.lower()
    s = _re.sub(r"[^a-z0-9]+", "-", s)
    s = s.strip("-")
    return s


# Per-domain boost defaults. Each tag prefix can have a default
# boost factor that overrides the global _ENTITY_BOOST_FACTOR. This
# lets domains that benefit MORE from the boost (e.g. code, where
# function/module names are exact-match discriminators) get a higher
# factor than domains where it's marginal (e.g. user, where tags are
# loose and over-boosting would hurt).
#
# Magnitudes are tuned via the boost sweep benchmark. The default of
# 1.0 means "use the global _ENTITY_BOOST_FACTOR". To tune, run the
# boost sweep per domain and update the values here.
_PER_DOMAIN_BOOST: dict[str, float] = {
    # Quranic: matches are exact and discriminative → keep default
    "quran:root:": 1.0,
    "quran:surah:": 1.0,
    "quran:ayah:": 1.0,
    "quran:concept:": 1.0,
    "quran:school:": 1.0,
    # Code: function/module names are exact, very high signal
    "code:module:": 1.0,
    "code:function:": 1.0,
    "code:file:": 1.0,
}


def get_boost_for_prefix(prefix: str) -> float:
    """Return the per-prefix boost factor, falling back to 1.0.

    A return value of 1.0 means "use the global _ENTITY_BOOST_FACTOR";
    a value > 1.0 means "multiply by this much in addition to the
    global factor"; a value < 1.0 means "use this instead of the
    global factor" (interpreted at the call site).
    """
    return _PER_DOMAIN_BOOST.get(prefix, 1.0)


# Multi-group value patterns. The default extraction derives a pattern
# from the value regex (single-group), but multi-group values like
# `quran:ayah:N:M` need a custom context pattern. Keys are prefixes;
# values are the contextual regex (capturing the full value as
# group 1, lowercase, ready to append after the prefix).
_MULTI_VALUE_CONTEXT: dict[str, "re.Pattern"] = {}


def register_multi_value_pattern(prefix: str, pattern: "re.Pattern") -> None:
    """Register a multi-group value extraction pattern for a prefix.

    Use this when the value regex has multiple groups (e.g. ayah N:M).
    The pattern's group 1 should capture the full canonical value
    (e.g. '2:183') that becomes the tag suffix.
    """
    _MULTI_VALUE_CONTEXT[prefix] = pattern


# Default multi-value patterns. Quranic ayahs surface as either
# "ayah N:M" / "verse N:M" / "a.N:M" / "v.N:M" or as bare "N:M".
register_multi_value_pattern(
    "quran:ayah:",
    __import__("re").compile(
        r"\b(?:ayah|verse|ayat|v\.?|a\.?)\s+(\d{1,3})\s*[:.]\s*(\d{1,3})\b",
        __import__("re").IGNORECASE,
    ),
)


# Per-prefix stopwords. Captures (raw value) that LOOK like a value
# but are common English nouns. When the value matches, the candidate
# is dropped to avoid false positives like "root analysis" → quran:root:analysis.
_DEFAULT_STOPWORDS: dict[str, set[str]] = {
    "quran:root:": {
        "analysis",
        "meaning",
        "study",
        "research",
        "structure",
        "occurrence",
        "occurrences",
        "frequency",
        "form",
        "forms",
        "the",
        "a",
        "an",
        "of",
        "in",
        "for",
        "and",
        "or",
        "tutorial",
        "guide",
        "introduction",
        "overview",
        "summary",
        "definition",
        "usage",
        "context",
        "data",
        "file",
        "files",
    },
    "code:module:": set(),
    "code:function:": {
        "the",
        "a",
        "an",
        "of",
        "in",
        "for",
        "and",
        "or",
        "is",
        "are",
    },
    "code:file:": {
        "the",
        "a",
        "an",
        "of",
        "in",
        "for",
        "and",
        "or",
    },
}


def extract_query_entities(
    query: str,
    *,
    extra_prefixes: list | None = None,
) -> set[str]:
    """Schema-driven entity extraction from a free-text query.

    Reads the tag schema (PREFIXES by default, plus any extras) and
    produces a set of canonical entity tags. For each prefix, looks
    for "<kind> <value>" in the query where <value> matches the
    prefix's value regex. Each match produces one or two tags:
    the raw form (e.g. "quran:root:b-k-r") and, if a slugifier is
    registered for the prefix, the slugified form (e.g. "quran:root:bkr").

    Examples (with the default schema):
      "root nhr"             → {'quran:root:nhr'}
      "root r-h-m"           → {'quran:root:r-h-m', 'quran:root:rhm'}
      "surah 2 verse 183"    → {'quran:surah:2', 'quran:ayah:2:183'}
      "ayah 2:183"           → {'quran:ayah:2:183', 'quran:surah:2'}
      "module ov_mcp/memories.py" → {'code:module:ov-mcp-memories-py'}
      "function search_memories"   → {'code:function:search_memories'}
      "5:3"                  → set()   (bare N:M not auto-extracted;
                                          see _BARE_NS_RE path in caller)

    Out-of-range values are silently dropped via the schema's range
    checks (e.g. surah > 114).
    """
    import re as _re

    entities: set[str] = set()
    if not query:
        return entities
    q = query.strip()
    q_lower = q.lower()

    prefixes = list(_PREFIXES)
    if extra_prefixes:
        prefixes = list(extra_prefixes) + prefixes

    # Multi-prefix contextual words. When the user says "project X",
    # try every `project:*` prefix with X as the value. Same for
    # "user X" → try every `user:*` prefix. The actual stored tag
    # narrows the boost to the right one.
    multi_prefix_words: dict[str, list[tuple[str, str, "re.Pattern"]]] = {}
    for prefix, kind, value_re in prefixes:
        # The "parent" of a prefix like "project:file:" is "project".
        # When the user says "project X", try this prefix.
        if ":" in prefix[:-1]:  # has at least one parent colon
            parent = prefix.rsplit(":", 2)[0] + ":"  # e.g. "project:"
            multi_prefix_words.setdefault(parent, []).append((prefix, kind, value_re))

    for prefix, kind, value_re in prefixes:
        stopwords = _DEFAULT_STOPWORDS.get(prefix, set())

        # 1. Multi-group value handling (e.g. ayah N:M)
        if prefix in _MULTI_VALUE_CONTEXT:
            ctx_re = _MULTI_VALUE_CONTEXT[prefix]
            for m in ctx_re.finditer(q_lower):
                # Reconstruct the canonical value: "2:183"
                value = m.group(0).lower()
                # Extract just the N:M part (skip the contextual word)
                ns_match = _re.search(r"(\d{1,3})\s*[:.]\s*(\d{1,3})", m.group(0))
                if not ns_match:
                    continue
                value = f"{int(ns_match.group(1))}:{int(ns_match.group(2))}"
                # Validate via schema
                try:
                    if _validate_value_shape(prefix, value):
                        entities.add(f"{prefix}{value}")
                        # Also add the surah alone
                        if prefix == "quran:ayah:":
                            entities.add(f"quran:surah:{int(ns_match.group(1))}")
                except Exception:
                    pass
            continue  # don't fall through to single-group logic

        # 2. Single-group value: derive extraction pattern from value regex
        # The value regex looks like `^(...)$`; we want the inner pattern
        # (without anchors) and capture group 1.
        inner = value_re.pattern
        if inner.startswith("^"):
            inner = inner[1:]
        if inner.endswith("$"):
            inner = inner[:-1]
        # Skip if the inner pattern has more than one capture group —
        # those are handled by _MULTI_VALUE_CONTEXT above.
        if inner.count("(") > 1:
            continue

        # The contextual word is the kind (e.g. "root", "module").
        # Allow optional "s" plural ("roots", "modules") — but the
        # capture group still gets the singular form.
        kind_pat = _re.escape(kind)
        # Also allow common synonyms per kind.
        synonyms = _KIND_SYNONYMS.get(kind, ())
        if synonyms:
            alt = "|".join(_re.escape(s) for s in synonyms)
            kind_pat = f"(?:{kind_pat}|{alt})"

        # Look for "<kind> <value>" in the query. The value uses
        # the regex's character class (so 'root' captures 1-5 root
        # chars, 'surah' captures 1-3 digits, 'module' captures the
        # module path slug).
        pattern = _re.compile(
            rf"\b{kind_pat}s?\s+({inner})",
            _re.IGNORECASE,
        )
        # Collect candidate matches for this prefix AND for sibling
        # prefixes (multi-prefix contextual words like "project").
        sibling_prefixes = []  # other prefixes sharing the parent's contextual word
        for p, k, _ in prefixes:
            if p == prefix:
                continue
            if ":" in p[:-1]:
                parent = p.rsplit(":", 2)[0] + ":"
                if parent == prefix.rsplit(":", 2)[0] + ":":
                    sibling_prefixes.append(p)

        for m in pattern.finditer(q):
            value = m.group(1).strip().lower()
            if not value:
                continue
            # Stopword check: drop if value matches a stopword, OR if
            # value is a prefix of a stopword (catches "analy" from
            # "analysis", "st" from "study", etc., since the value
            # regex caps at N chars and the full word may not fit).
            if value in stopwords:
                continue
            if any(sw.startswith(value) and len(sw) > len(value) for sw in stopwords):
                continue
            # Also check: if the next character in the query (after
            # the value's match) continues an English word, the value
            # is part of a longer word and should be dropped.
            match_end = m.end(1)  # position right after the value match
            if match_end < len(q_lower) and q_lower[match_end].isalpha():
                # The next char is a letter (or hyphen+letter), so the
                # value is a fragment of a longer word.
                # Get the full word the value is part of.
                start = m.start(1)
                while start > 0 and (
                    q_lower[start - 1].isalpha() or q_lower[start - 1] in "-_"
                ):
                    start -= 1
                end = match_end
                while end < len(q_lower) and (
                    q_lower[end].isalpha() or q_lower[end] in "-_"
                ):
                    end += 1
                full_word = q_lower[start:end]
                if full_word != value and len(full_word) > len(value):
                    # The value is a fragment; check if full_word is
                    # a stopword OR a recognizable English word.
                    if full_word in stopwords:
                        continue
                    if len(full_word) > 5:  # likely a noun, not a root
                        continue
            # Validate via schema (range checks, etc.)
            try:
                if not _validate_value_shape(prefix, value):
                    continue
            except Exception:
                continue
            entities.add(f"{prefix}{value}")
            # Apply slugifier if registered
            if prefix in _SLUGIFIERS:
                slug = _SLUGIFIERS[prefix](value)
                if slug and slug != value:
                    entities.add(f"{prefix}{slug}")
            # Also try sibling prefixes sharing the parent's contextual
            # word. E.g. "project AGENTS.md" should also produce
            # project:tool:AGENTS-md, project:path:AGENTS-md candidates.
            for sibling in sibling_prefixes:
                try:
                    if _validate_value_shape(sibling, value):
                        entities.add(f"{sibling}{value}")
                        if sibling in _SLUGIFIERS:
                            sslug = _SLUGIFIERS[sibling](value)
                            if sslug and sslug != value:
                                entities.add(f"{sibling}{sslug}")
                except Exception:
                    pass

    return entities


# Synonyms for the contextual kind word. "root" can be "letter" (rare),
# "module" can be "library" or "package", etc. Keep conservative —
# adding synonyms increases false positives.
_KIND_SYNONYMS: dict[str, tuple[str, ...]] = {
    "surah": ("chapter",),
    "ayah": ("verse", "ayat"),
    "function": ("method", "func"),
    "module": ("package", "library"),
}


def _validate_value_shape(prefix: str, value: str) -> bool:
    """Check value against the schema's value regex (and range checks).

    Returns True if value is valid for prefix, False otherwise. Used by
    extract_query_entities to filter out candidates that look shape-right
    but are semantically invalid (e.g. surah 200, ayah 99:999).
    """
    for p, kind, value_re in _PREFIXES:
        if p != prefix:
            continue
        m = value_re.match(value)
        if not m:
            return False
        # Range checks
        range_check = _RANGE_CHECKS.get(p)
        if range_check and not range_check(m):
            return False
        return True
    return False


# Backwards-compat alias for the canonical schema prefix list.
PREFIXES_LIST = list(_PREFIXES)


__all__ = [
    # Builders
    "make_root_tag",
    "make_surah_tag",
    "make_ayah_tag",
    "make_concept_tag",
    "make_school_tag",
    "make_module_tag",
    "make_function_tag",
    "make_file_tag",
    # Validation
    "validate_tag",
    "validate_tags",
    "normalize_tag",
    "get_kind",
    "extract_entities",
    # Query-side extraction (for boost)
    "extract_query_entities",
    "register_slugifier",
    "register_multi_value_pattern",
    "get_boost_for_prefix",
    "PREFIXES_LIST",
]
