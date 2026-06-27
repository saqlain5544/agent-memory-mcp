"""Normalizers, validators, and URI helpers — pure functions.

These are stateless helpers used across the system modules. They handle:
  - Category normalization (canonical names + aliases)
  - Priority normalization (urgent/P1/P2/etc.)
  - due_at ms-vs-seconds auto-detection
  - URI generation
  - Capture-pattern validation (linear-time regex engine)
  - Slug generation for names

No state, no I/O — pure functions, easy to test.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

# Use the `regex` module (Thompson NFA, linear-time guaranteed) instead of
# stdlib `re` (backtracking, ReDoS-prone). Same drop-in API.
import regex as _re_pattern


# ============================================================================
# Core-memory (Hermes-style bounded snapshot) limits
# ============================================================================

MEMORY_CHAR_LIMIT = 2200  # agent-memory snapshot char cap
USER_CHAR_LIMIT = 1375  # user-profile snapshot char cap


# ============================================================================
# Category taxonomy
# ============================================================================
# Self-explanatory names — a single word should tell you what kind of memory
# it is. "What would future-me google for?" is the design test.
#
# Aliases preserved for backward compatibility:
#   solution → insight, stunner → gotcha

CATEGORIES: tuple[str, ...] = (
    # Semantic / conceptual
    "insight",  # learned something true about how X works
    "gotcha",  # looks like Y but is actually Z (trap)
    "fact",  # concrete fact about the system/world
    "reference",  # pointer to external resource (URL, doc, file)
    # Decision / change
    "decision",  # chose A over B because C
    "correction",  # earlier belief was wrong; right answer is X
    # Pattern / convention
    "pattern",  # recurring behavior worth remembering
    "convention",  # this project/team does X this way
    # User / workflow
    "preference",  # user likes X (style, workflow)
    # Operational
    "procedure",  # multi-step recipe (or use skill_create for rich ones)
    "error",  # recurring failure mode (auto-captured by hook)
    "blocker",  # hard limit; cannot be worked around
    # Catch-all
    "custom",  # anything that doesn't fit the above
)

_CATEGORY_ALIASES: dict[str, str] = {
    "solution": "insight",  # legacy
    "stunner": "gotcha",  # legacy
}


def normalize_category(category: str) -> str:
    """Normalize: alias old names → canonical; reject unknown.

    Returns the canonical name. Raises ValueError for unknown categories
    so we don't silently accept typos (which would later fail search).
    """
    cat = category.strip().lower()
    cat = _CATEGORY_ALIASES.get(cat, cat)
    if cat not in CATEGORIES:
        raise ValueError(
            f"unknown category {category!r}. "
            f"Canonical: {', '.join(CATEGORIES)}. "
            f"Aliases: {', '.join(_CATEGORY_ALIASES.keys())}."
        )
    return cat


# ============================================================================
# Priority / status enums (canonical)
# ============================================================================

TASK_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "critical")
TASK_STATUSES: tuple[str, ...] = ("pending", "in_progress", "done", "cancelled")
DECISION_STATUSES: tuple[str, ...] = (
    "proposed",
    "accepted",
    "deprecated",
    "superseded",
)

# Priority aliases — accept common synonyms / Jira-style P-numbers.
PRIORITY_ALIASES: dict[str, str] = {
    "urgent": "critical",
    "p0": "critical",
    "blocker": "critical",
    "asap": "critical",
    "p1": "high",
    "important": "high",
    "p2": "medium",
    "normal": "medium",
    "default": "medium",
    "p3": "low",
    "minor": "low",
}


def normalize_priority(p) -> str:
    """Normalize priority: lowercase, strip, alias-resolve.

    Returns "medium" if p is empty/None.
    """
    if not p:
        return "medium"
    p = str(p).strip().lower()
    return PRIORITY_ALIASES.get(p, p)


def normalize_due_at(d) -> "float | None":
    """Auto-detect ms vs seconds for due_at.

    Heuristic: values > 1e12 are milliseconds (well past current epoch ~1.7e9).
    Values ≤ 1e12 are seconds. Returns epoch seconds (canonical storage form).
    """
    if d is None:
        return None
    if d > 1e12:
        return float(d) / 1000.0
    return float(d)


# ============================================================================
# URI helpers
# ============================================================================


def make_uri(kind: str, name: str) -> str:
    """Generate a URI of the form `mem://<kind>/<name>`."""
    safe = name.replace("/", "_").replace("..", "_").replace(" ", "_")
    return f"mem://{kind}/{safe}"


def slug(s: str) -> str:
    """Generate a filename-safe slug from arbitrary text."""
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")[:60] or "x"


def name_from_url(url: str) -> str:
    """Generate a stable bookmark name from URL (slug-ish)."""
    p = urlparse(url)
    slug_str = (p.netloc + p.path).replace("/", "_").replace(".", "_").strip("_")
    return slug_str[:80] or "bookmark"


# ============================================================================
# Capture-pattern validation
# ============================================================================
# When a model saves a memory with category="pattern", it's declaring a regex
# the auto-capture plugin should treat as a capture phrase. Validation at
# write time keeps the plugin's event loop safe.
#
# Pattern content format (multi-line key:value):
#     regex: ^\s*(?:let's|let\s+us)\s+(?:do|add|create)\s+(.{3,120})
#     captures: task
#     flags: im
#     min_match_count: 1
#     window_seconds: 0
#     severity: medium
#     notes: commitment language
#
# Uses `regex` module (Thompson NFA, linear-time) so even `(a+)+` is safe.

_PATTERN_MAX_LEN = 500


def validate_capture_pattern(content: str) -> None:
    """Validate a pattern-category memory. Raises ValueError on bad input.

    The `regex` module guarantees linear-time matching, so we don't need
    custom heuristics to detect catastrophic-backtracking shapes — those
    would simply match slowly (linear) instead of hanging the process.
    """
    if not content or len(content) > 4000:
        raise ValueError(
            f"pattern content length must be 1-4000 chars, got {len(content or '')}"
        )

    # Parse key:value lines
    fields: dict[str, str] = {}
    for line in content.splitlines():
        m = _re_pattern.match(r"^([a-z_]+)\s*:\s*(.*)$", line)
        if m:
            fields[m.group(1)] = m.group(2)

    if "regex" not in fields or not fields["regex"].strip():
        raise ValueError("pattern must have non-empty 'regex:' line")
    pattern = fields["regex"]
    if len(pattern) > _PATTERN_MAX_LEN:
        raise ValueError(
            f"regex too long: {len(pattern)} chars (max {_PATTERN_MAX_LEN})"
        )

    flags_str = fields.get("flags", "")
    flags = 0
    for ch in flags_str:
        if ch == "i":
            flags |= _re_pattern.IGNORECASE
        elif ch == "m":
            flags |= _re_pattern.MULTILINE
        elif ch == "s":
            flags |= _re_pattern.DOTALL
        elif ch == "x":
            flags |= _re_pattern.VERBOSE
        else:
            raise ValueError(f"unsupported flag char: {ch!r} (allowed: i, m, s, x)")
    try:
        _re_pattern.compile(pattern, flags)
    except _re_pattern.error as e:
        raise ValueError(f"regex does not compile in linear-time engine: {e}")

    allowed_captures = {"error", "correction", "task"}
    captures = fields.get("captures", "").strip()
    if captures and captures not in allowed_captures:
        raise ValueError(
            f"captures={captures!r} not in allowed set {sorted(allowed_captures)}"
        )


# ============================================================================
# Tag coercion
# ============================================================================


def coerce_tags(tags) -> list[str]:
    """Coerce tags to list[str].

    Accepts:
      - None → []
      - list → deduped + empties filtered
      - str → split on comma
      - other → TypeError
    """
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    elif not isinstance(tags, list):
        raise TypeError(f"tags must be list or CSV string, got {type(tags).__name__}")
    return list(dict.fromkeys(t for t in tags if t))


def require_nonempty_string(value, *, field: str) -> str:
    """Validate that a value is a non-empty string after stripping.

    Used as the canonical guard for title/content/description/etc. fields.
    """
    if value is None or not isinstance(value, str):
        raise ValueError(f"{field} is required and must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field} cannot be empty or whitespace-only")
    return stripped
