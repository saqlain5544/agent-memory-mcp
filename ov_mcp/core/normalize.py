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
TASK_CHAR_LIMIT = 800  # active-task snapshot char cap (always-in-context)
"""Task snapshot holds the *currently in-flight* task: what the model is
working on right now, the immediate next step, blockers. Distinct from
the `task` system (persistent todos) — this is the active focus."""

CORE_MEMORY_TARGETS = ("memory", "user", "task")
CORE_MEMORY_CHAR_LIMITS = {
    "memory": MEMORY_CHAR_LIMIT,
    "user": USER_CHAR_LIMIT,
    "task": TASK_CHAR_LIMIT,
}


# ============================================================================
# Privacy scrubber (mirrors supermemory's <private>...</private> privacy tag)
# ============================================================================
# Used by every write path (capture daemon, memory_save, core_memory_set,
# skill_create, snippet_save) so secrets tagged as private never reach SQLite.
# Inspired by supermemory's privacy model. Linear-time via `regex` module.
# Recursive regex for balanced `<private>...</private>` tags.
# Uses the `regex` module's `(?R)` recursion (Thompson NFA, linear time
# guaranteed — safe from ReDoS at any nesting depth). The pattern:
#   <private>                         opening
#     (?: [^<]                         plain text (no tag chars)
#       | <(?!/?private>)              a tag that's NOT <private>/</private>
#       | (?R)                         recurse into nested <private>...
#     )*?
#   </private>                        closing
#
# Combined with a post-pass that strips orphan `</private>` tags (unbalanced
# closing tags left by malformed input — defense in depth).
_PRIVATE_RE = _re_pattern.compile(
    r"<private>(?:[^<]|<(?!/?private>)|(?R))*?</private>",
    flags=_re_pattern.DOTALL | _re_pattern.IGNORECASE,
)
# Orphan closing tag pattern (post-pass cleanup)
_ORPHAN_CLOSE_RE = _re_pattern.compile(
    r"</private\s*>",
    flags=_re_pattern.IGNORECASE,
)


def scrub_private(text: str) -> str:
    """Remove `<private>...</private>` blocks from `text`.

    Uses a recursive regex (Thompson NFA, linear time) for balanced
    nesting. Also strips orphan `</private>` tags that are left over
    from unbalanced input as a defense-in-depth post-pass. Whitespace
    runs that result from the removal are collapsed; newlines are
    preserved.

    >>> scrub_private("API key is <private>sk-abc</private>")
    'API key is'
    >>> scrub_private("a <private>b</private> c <private>d</private> e")
    'a c e'
    >>> scrub_private("<private>only-secret</private>")
    ''
    >>> scrub_private("a <private>outer <private>inner</private> still_private</private> z")
    'a z'  # audit H4 (sweep 4): nested + orphan tags fully scrubbed
    >>> scrub_private("orphan </private> tag")
    'orphan tag'  # audit H4 (sweep 4): orphan closing tags stripped
    """
    if not text:
        return text
    # Audit H4 (sweep 4): recursive regex handles balanced nesting.
    out = _PRIVATE_RE.sub("", text)
    # Post-pass: strip orphan `</private>` tags (defense in depth).
    out = _ORPHAN_CLOSE_RE.sub("", out)
    # Collapse runs of horizontal whitespace left by removals.
    out = _re_pattern.sub(r"[ \t]{2,}", " ", out)
    # Collapse 3+ consecutive newlines (left by multi-line block removal)
    # down to 2 (= one blank line). This keeps readability without
    # erasing paragraph breaks.
    out = _re_pattern.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ============================================================================
# Container-tag scoping (supermemory-style user vs project isolation)
# ============================================================================
# Every memory can carry one container tag derived from the current git
# identity ("user") and/or working directory ("project"). Filtering by scope
# on recall lets you ask "what does THIS project know?" without bleeding
# memories from other repos. Mirrors supermemory's
# `opencode_user_{sha256(git_email)}` / `opencode_project_{sha256(cwd)}`
# scheme but stays local-only (no network, no API).
#
# Env overrides:
#   AGENT_MEMORY_TAG_PREFIX     — tag prefix (default "agent_memory")
#   AGENT_MEMORY_USER_IDENTITY  — override git lookup (CI, headless)
#   AGENT_MEMORY_PROJECT_PATH   — override cwd (CI, headless)
# ============================================================================

import hashlib
import os
import subprocess

_TAG_PREFIX = os.environ.get("AGENT_MEMORY_TAG_PREFIX", "agent_memory")


def _git_email() -> str:
    """Best-effort git user.email lookup. Cached per process via env."""
    cached = os.environ.get("_AGENT_MEMORY_GIT_EMAIL")
    if cached is not None:
        return cached
    override = os.environ.get("AGENT_MEMORY_USER_IDENTITY")
    if override:
        os.environ["_AGENT_MEMORY_GIT_EMAIL"] = override
        return override
    email = ""
    try:
        # `git config --global user.email` is the closest to "the user's
        # identity across machines" — matches supermemory's choice. 200ms
        # timeout keeps the hot path safe.
        out = subprocess.run(
            ["git", "config", "--global", "user.email"],
            capture_output=True,
            text=True,
            timeout=0.2,
        )
        if out.returncode == 0 and out.stdout.strip():
            email = out.stdout.strip()
    except Exception:
        pass
    if not email:
        # Fall back to git env vars (set during commits).
        email = (
            os.environ.get("GIT_AUTHOR_EMAIL")
            or os.environ.get("GIT_COMMITTER_EMAIL")
            or ""
        )
    if not email:
        email = "anonymous"
    os.environ["_AGENT_MEMORY_GIT_EMAIL"] = email
    return email


def _project_path() -> str:
    """Best-effort project identifier. Cached per process via env.

    Resolves symlinks via os.path.realpath so the project tag is stable
    across `/tmp` vs `/private/tmp` (macOS symlink), or any other
    symlinked working directory. Without this, a script run from /tmp
    would hash to a different project tag than a script run from the
    same location through a symlink, silently breaking the scope filter.
    """
    cached = os.environ.get("_AGENT_MEMORY_PROJECT_PATH")
    if cached is not None:
        return cached
    override = os.environ.get("AGENT_MEMORY_PROJECT_PATH")
    if override:
        os.environ["_AGENT_MEMORY_PROJECT_PATH"] = override
        return override
    try:
        path = os.path.realpath(os.getcwd())
    except Exception:
        path = ""
    os.environ["_AGENT_MEMORY_PROJECT_PATH"] = path or "default"
    return path or "default"


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]


def compute_container_tag(scope: str) -> str:
    """Compute the canonical container tag for a scope.

    Mirrors supermemory: `{prefix}_user_{sha256(identity)}` or
    `{prefix}_project_{sha256(path)}`. The prefix is taken from
    `AGENT_MEMORY_TAG_PREFIX` (default "agent_memory"). Identity is the
    git user.email; project is the current working directory.

    >>> compute_container_tag("user").startswith("agent_memory_user_")
    True
    >>> compute_container_tag("project").startswith("agent_memory_project_")
    True
    """
    if scope == "user":
        return f"{_TAG_PREFIX}_user_{_h(_git_email())}"
    if scope == "project":
        return f"{_TAG_PREFIX}_project_{_h(_project_path())}"
    raise ValueError(f"scope must be 'user' or 'project', got {scope!r}")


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
