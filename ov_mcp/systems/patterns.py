"""Capture patterns: live model-written regex phrases.

Models can save memories with category='pattern' that the auto-capture
plugin treats as capture phrases. This module reads those patterns
(validated at write time) and returns them in a shape the plugin can
consume via the Unix-socket daemon.
"""

from __future__ import annotations

import json
from typing import Optional

# Use the `regex` module (Thompson NFA, linear-time) for safety.
import regex as _re

from ov_mcp.core.db import conn


def list_patterns(
    captures: Optional[str] = None,
    limit: int = 200,
) -> list[dict]:
    """Return active capture patterns, optionally filtered by `captures` type.

    Each returned dict:
        {uri, captures, regex, flags, min_match_count, window_seconds,
         severity, notes, tags, created_at}
    """
    c = conn()
    if captures:
        # Escape LIKE wildcards in the filter value (safe for internal API)
        safe_captures = captures.replace("%", "\\%").replace("_", "\\_")
        rows = c.execute(
            """
            SELECT m.uri, m.content, m.tags, m.created_at
            FROM memories m
            LEFT JOIN memory_confidence c ON c.uri = m.uri
            WHERE m.category='pattern'
              AND COALESCE(c.archived, 0) = 0
              AND m.tags LIKE ? ESCAPE '\\'
            ORDER BY m.created_at DESC LIMIT ?
            """,
            (f"%{safe_captures}%", limit),
        ).fetchall()
    else:
        rows = c.execute(
            """
            SELECT m.uri, m.content, m.tags, m.created_at
            FROM memories m
            LEFT JOIN memory_confidence c ON c.uri = m.uri
            WHERE m.category='pattern'
              AND COALESCE(c.archived, 0) = 0
            ORDER BY m.created_at DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()

    out: list[dict] = []
    for r in rows:
        try:
            fields: dict[str, str] = {}
            for line in r["content"].splitlines():
                m = _re.match(r"^([a-z_]+)\s*:\s*(.*)$", line)
                if m:
                    fields[m.group(1)] = m.group(2)
            if "regex" not in fields:
                continue
            # Sanity-compile (should always pass write-time validation)
            flags = 0
            for ch in fields.get("flags", ""):
                if ch == "i":
                    flags |= _re.IGNORECASE
                elif ch == "m":
                    flags |= _re.MULTILINE
                elif ch == "s":
                    flags |= _re.DOTALL
                elif ch == "x":
                    flags |= _re.VERBOSE
            _re.compile(fields["regex"], flags)
            out.append(
                {
                    "uri": r["uri"],
                    "captures": fields.get("captures", ""),
                    "regex": fields["regex"],
                    "flags": fields.get("flags", ""),
                    "min_match_count": int(fields.get("min_match_count", "1")),
                    "window_seconds": int(fields.get("window_seconds", "0")),
                    "severity": fields.get("severity", "medium"),
                    "notes": fields.get("notes", ""),
                    "tags": json.loads(r["tags"]) if r["tags"] else [],
                    "created_at": r["created_at"],
                }
            )
        except Exception:
            # Skip malformed rows silently
            continue
    return out


__all__ = ["list_patterns"]
