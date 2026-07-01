"""Frontmatter parsing for skill files.

Parses YAML-ish frontmatter from markdown files using a minimal regex-based
parser (no PyYAML dependency — keeps the memory footprint minimal). This
matches the format used by both opencode (~/.config/opencode/skill/*)
and agentic-engineering (~/.agentic-engineering/skills/*).

Frontmatter format:
    ---
    name: <id>            # required
    description: <text>    # required (1-line)
    when_to_use: <text>    # optional
    triggers: [a, b, c]    # optional, list of keywords
    requires: [x, y]       # optional, list of skill names
    version: <semver>      # optional
    deprecated: <bool>     # optional
    superseded_by: <name>  # optional
    user_invocable: <bool> # optional, default true
    ---

    <markdown body>

Limitations: this is a minimal parser. It handles the common cases used
by skill files (string, list, boolean) but NOT nested objects, multi-line
strings with special characters, or YAML tags. If a frontmatter field
can't be parsed, the function returns the raw string and warns.
"""

from __future__ import annotations

import re
from typing import Any


_FRONTMATTER_RE = re.compile(
    r"\A\s*---\s*\n(?P<fm>.*?)\n\s*---\s*\n?(?P<body>.*)",
    re.DOTALL,
)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML-ish frontmatter from a skill markdown file.

    Returns:
        (frontmatter_dict, body_markdown). If no frontmatter, returns
        ({}, original_text). Body excludes the frontmatter block.

    Supported value types:
      - string (bare value, or quoted)
      - boolean (true/false/yes/no, case-insensitive)
      - integer
      - list (square-bracket form: [a, b, c], OR multi-line `- item`)

    Block scalars (`|`, `>`) are detected but produce an empty string.
    Multi-line string continuations (indented lines after `key:` with
    no list marker) ARE collected.

    Anything else returns the raw stripped string.
    """
    if not text:
        return {}, ""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text

    raw_fm = m.group("fm")
    body = m.group("body")
    lines = raw_fm.split("\n")

    fields: dict[str, Any] = {}
    # State for the current multi-line value being collected (string
    # or list). Exactly one of (multiline_str, multiline_list) is active.
    cur_key: str | None = None
    cur_list: list[str] | None = None
    cur_str_parts: list[str] | None = None

    def flush() -> None:
        """Flush any in-progress multi-line collection into fields."""
        nonlocal cur_key, cur_list, cur_str_parts
        if cur_key is None:
            return
        if cur_list is not None:
            fields[cur_key] = cur_list
        elif cur_str_parts is not None:
            fields[cur_key] = " ".join(cur_str_parts).strip()
        cur_key = None
        cur_list = None
        cur_str_parts = None

    def reset() -> None:
        nonlocal cur_key, cur_list, cur_str_parts
        cur_key = None
        cur_list = None
        cur_str_parts = None

    # Convert a pending empty-value str collection to a list collection
    # if the next non-empty line starts with `- `.
    def _maybe_promote_to_list() -> None:
        nonlocal cur_str_parts, cur_list
        if cur_str_parts is not None and cur_key is not None:
            cur_list = []
            cur_str_parts = None

    for line_idx, line in enumerate(lines):
        stripped = line.rstrip()
        if not stripped:
            continue

        # When cur_str_parts is freshly empty (just initialized for an
        # empty-value key), decide if the upcoming value is a list or a
        # string by looking at the first indented continuation line.
        if (
            cur_str_parts is not None
            and cur_key is not None
            and not cur_list
            and cur_str_parts == []
            and (
                stripped.startswith("  ")
                or stripped.startswith("\t")
                or stripped.startswith("- ")
            )
        ):
            # If the current line is itself a `- item`, it's a list —
            # no lookahead needed. Promote now and let the list-item
            # branch below handle it on this same iteration.
            if stripped.lstrip().startswith("- "):
                _maybe_promote_to_list()
            else:
                # Otherwise look ahead: if the next non-empty line is
                # `- item`, the value is a list; if not, it's a
                # multi-line string.
                for la in lines[line_idx + 1 :]:
                    la_s = la.rstrip()
                    if not la_s:
                        continue
                    # Indented `- item` lines are valid YAML list items,
                    # so check the lstripped form, not just
                    # `startswith("- ")`.
                    if la_s.lstrip().startswith("- "):
                        _maybe_promote_to_list()
                    break

        # Continuation of an in-progress list
        if cur_list is not None:
            if stripped.lstrip().startswith("- "):
                # Use the substring after the dash; preserve any internal
                # indentation by stripping the list marker + leading ws.
                item = stripped.lstrip()[2:].strip().strip('"').strip("'")
                cur_list.append(item)
                continue
            if stripped.rstrip() == "]":
                # Multi-line `[...]` form ends here
                flush()
                continue
            if stripped.startswith("  ") or stripped.startswith("\t"):
                # Continuation of last list item
                if cur_list:
                    cur_list[-1] = (cur_list[-1] + " " + stripped.strip()).strip()
                continue
            # Anything else: end the list (let it be re-parsed as a new key)
            flush()

        # Continuation of an in-progress multi-line string
        if cur_str_parts is not None and cur_key is not None:
            if stripped.startswith("  ") or stripped.startswith("\t"):
                cur_str_parts.append(stripped.strip())
                continue
            # Non-indented line ends the string; fall through
            flush()

        # Detect: is this a key:value line?
        # Skip if line starts with `[` or `-` (could be malformed list item)
        if ":" not in stripped or stripped.startswith(("-", "[", "{")):
            continue

        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()

        # Block scalar marker — value becomes "" and we look for
        # indented continuation lines (handled by the str_parts branch).
        if value in ("|", ">"):
            reset()
            cur_key = key
            cur_str_parts = []
            continue

        # Inline single-line list
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            fields[key] = [_coerce_value(s.strip()) for s in _split_list_items(inner)]
            continue
        # Inline multi-line list start
        if value.startswith("[") and not value.endswith("]"):
            reset()
            cur_key = key
            cur_list = [_coerce_value(value[1:].strip())] if value[1:].strip() else []
            continue

        # Empty value — could be multi-line list or string
        if value == "":
            reset()
            cur_key = key
            # Heuristic: list if next non-empty line starts with `- `.
            # We'll resolve this on the NEXT iteration (see lookahead
            # block at the top of the loop). For now, default to str mode.
            cur_str_parts = []
            cur_list = None
            continue

        # Simple scalar value
        reset()
        fields[key] = _coerce_value(value)

    # End: flush any remaining
    flush()

    return fields, body


def _split_list_items(s: str) -> list[str]:
    """Split a list-body string on top-level commas, respecting quotes."""
    items: list[str] = []
    depth = 0
    current = ""
    in_quote: str | None = None
    for ch in s:
        if in_quote:
            current += ch
            if ch == in_quote:
                in_quote = None
        elif ch in ('"', "'"):
            in_quote = ch
            current += ch
        elif ch in "([{":
            depth += 1
            current += ch
        elif ch in ")]}":
            depth -= 1
            current += ch
        elif ch == "," and depth == 0:
            if current.strip():
                items.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        items.append(current.strip())
    return items


def _coerce_value(raw: str) -> Any:
    """Coerce a raw frontmatter value to its native Python type.

    Order of checks: bool → int → quoted string → bare string.
    """
    s = raw.strip()
    if not s:
        return ""

    # Strip surrounding quotes
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        return s[1:-1]

    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False

    # Integer?
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass

    return s


def validate_skill_fields(
    fields: dict[str, Any], body: str
) -> tuple[list[str], list[str]]:
    """Validate frontmatter fields for a skill.

    Returns:
        (errors, warnings). Empty errors list means valid.

    Required: name, description. Body must be non-empty.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if "name" not in fields or not fields["name"]:
        errors.append("missing required field: name")
    else:
        name = str(fields["name"]).strip()
        # Names should be lowercase, alphanumeric + dash
        if not re.fullmatch(r"[a-z0-9][a-z0-9\-_/]{0,80}", name):
            warnings.append(
                f"name {name!r} should be lowercase alphanumeric (dashes/underscores ok)"
            )

    if "description" not in fields or not fields["description"]:
        errors.append("missing required field: description")

    if not body or not body.strip():
        errors.append("skill body is empty")

    if "triggers" in fields:
        triggers = fields["triggers"]
        if not isinstance(triggers, list):
            errors.append("triggers must be a list")
        else:
            for t in triggers:
                if not isinstance(t, str) or not t.strip():
                    errors.append(f"trigger {t!r} is not a non-empty string")

    if "requires" in fields:
        reqs = fields["requires"]
        if not isinstance(reqs, list):
            errors.append("requires must be a list")

    return errors, warnings


__all__ = ["parse_frontmatter", "validate_skill_fields"]
