"""Import historical opencode sessions into agent-memory.

Reads from /Users/saqlain/.local/share/opencode/opencode.db and ingests
substantive assistant text as memories. Tagged appropriately based on
session metadata.

Usage:
    python -m ov_mcp.import_opencode_history [--limit N] [--dry-run]

Imports:
- Final assistant text per session (the substantive content)
- Tags: parsed from session title (e.g., "Root XYZ" → quran:root:xyz)
- Category: 'fact' (analysis content)
- Scope: 'project'
- Source: 'opencode-import:<date>'

Idempotent: skips sessions where a memory with the same source already exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")

# Force reimport
for k in list(sys.modules):
    if "ov_mcp" in k or "memory_backend" in k:
        del sys.modules[k]

import memory_backend as mb
from ov_mcp.core.tag_schema import (
    make_root_tag,
    make_surah_tag,
    make_ayah_tag,
    make_concept_tag,
    make_module_tag,
    make_function_tag,
)
from ov_mcp.core.normalize import compute_container_tag
from ov_mcp.core.db import conn, write_conn


OPENCODE_DB = "/Users/saqlain/.local/share/opencode/opencode.db"
SOURCE_TAG = "opencode-import:2026-06-29"


def already_imported(opencode_session_id: str) -> bool:
    """Check if a session has already been imported (idempotency)."""
    row = (
        conn()
        .execute(
            "SELECT 1 FROM memories WHERE source = ? LIMIT 1",
            (f"{SOURCE_TAG}:{opencode_session_id}",),
        )
        .fetchone()
    )
    return row is not None


def extract_tags_from_title(title: str) -> list[str]:
    """Parse session title → entity tags.

    Examples:
      "Root nhr (river/forbid)" → ['quran:root:nhr']
      "Surah 2 verse 183 analysis" → ['quran:surah:2']
      "Quran Ayah 2:183" → ['quran:ayah:2:183']
      "Code: MCP tool format" → []
    """
    if not title:
        return []
    tags = []
    # Root XYZ or Analyze root XYZ or Analyze Quranic root XYZ or Re-dispatch XYZ
    for pattern in [
        r"^Root\s+(\S+)",
        r"Analyze\s+(?:Quranic\s+)?root\s+(\S+)",
        r"Re-dispatch\s+(\S+)",
    ]:
        m = re.search(pattern, title)
        if m:
            try:
                tags.append(make_root_tag(m.group(1)))
            except Exception:
                pass
            break  # one root tag per session
    # Surah N
    m = re.search(r"Surah\s+(\d+)", title)
    if m:
        try:
            tags.append(make_surah_tag(int(m.group(1))))
        except Exception:
            pass
    # Ayah N:M
    m = re.search(r"Ayah?\s+(\d+):(\d+)", title)
    if m:
        try:
            tags.append(make_ayah_tag(int(m.group(1)), int(m.group(2))))
        except Exception:
            pass
    return tags


def extract_all_assistant_text(
    session_id: str, opencode_conn: sqlite3.Connection
) -> str | None:
    """Concatenate ALL substantive text from a session (assistant + user messages).

    For sub-agent dispatches, the user message contains the full analysis
    brief (root, format, expected output) — much richer than the sub-agent's
    short acknowledgment. Include both for full context.

    Returns joined text of all non-synthetic text parts > 50 chars,
    deduped against consecutive duplicates, separated by `---`.
    """
    msgs = opencode_conn.execute(
        "SELECT id, data FROM message WHERE session_id = ? ORDER BY time_created ASC",
        (session_id,),
    ).fetchall()
    if not msgs:
        return None

    all_parts: list[str] = []
    for m in msgs:
        try:
            d = json.loads(m["data"])
            role = d.get("role")
            if role not in ("assistant", "user"):
                continue
            parts = opencode_conn.execute(
                "SELECT data FROM part WHERE message_id = ? ORDER BY time_created ASC",
                (m["id"],),
            ).fetchall()
            for p in parts:
                try:
                    pd = json.loads(p["data"])
                    # For assistant: text parts. For user: text parts.
                    if pd.get("type") == "text":
                        # Skip synthetic tool-result parts for assistant
                        if role == "assistant" and pd.get("synthetic") == 1:
                            continue
                        text = pd.get("text", "").strip()
                        if text and len(text) > 50:
                            all_parts.append(f"[{role}] {text}")
                except (json.JSONDecodeError, KeyError):
                    continue
            # For user messages with string content (not parts), grab it
            if role == "user" and not parts:
                content = d.get("content")
                if isinstance(content, str) and len(content) > 50:
                    all_parts.append(f"[user] {content}")
        except (json.JSONDecodeError, KeyError):
            continue

    if not all_parts:
        return None

    # Dedupe consecutive duplicates (from message.updated events)
    deduped: list[str] = []
    for p in all_parts:
        if not deduped or deduped[-1] != p:
            deduped.append(p)
    return "\n\n---\n\n".join(deduped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=0, help="Max sessions to import (0 = all)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Don't actually save")
    parser.add_argument(
        "--directory",
        default="ALL",
        help="Only import sessions from this directory (or 'ALL' for everything)",
    )
    parser.add_argument(
        "--title-filter",
        default=None,
        help="Only import sessions whose title matches this regex (e.g. 'Root|Analyze root')",
    )
    args = parser.parse_args()

    if not Path(OPENCODE_DB).exists():
        print(f"ERROR: opencode.db not found at {OPENCODE_DB}")
        sys.exit(1)

    oc = sqlite3.connect(OPENCODE_DB)
    oc.row_factory = sqlite3.Row

    # Find candidate sessions
    if args.directory == "ALL":
        where = ""
        params = []
    else:
        where = "WHERE directory LIKE ?"
        params = [f"{args.directory}%"]

    if args.limit:
        if where:
            sessions = oc.execute(
                f"SELECT id, title, directory, time_created FROM session {where} "
                f"ORDER BY time_created DESC LIMIT ?",
                (*params, args.limit),
            ).fetchall()
        else:
            sessions = oc.execute(
                "SELECT id, title, directory, time_created FROM session "
                "ORDER BY time_created DESC LIMIT ?",
                (args.limit,),
            ).fetchall()
    else:
        if where:
            sessions = oc.execute(
                f"SELECT id, title, directory, time_created FROM session {where} ORDER BY time_created DESC",
                params,
            ).fetchall()
        else:
            sessions = oc.execute(
                "SELECT id, title, directory, time_created FROM session ORDER BY time_created DESC"
            ).fetchall()

    # Apply Python-level title filter (SQLite lacks REGEXP)
    if args.title_filter:
        import re as _re

        title_re = _re.compile(args.title_filter)
        sessions = [s for s in sessions if title_re.search(s["title"] or "")]

    print(f"Found {len(sessions)} candidate sessions in {args.directory}")

    imported = 0
    skipped_existing = 0
    skipped_empty = 0
    errors = 0

    for s in sessions:
        sid = s["id"]
        title = s["title"] or ""

        # Idempotency check
        if already_imported(sid):
            skipped_existing += 1
            continue

        # Extract text — full session content (not just last text)
        text = extract_all_assistant_text(sid, oc)
        if not text or len(text) < 100:
            skipped_empty += 1
            continue

        # Parse tags from title
        tags = extract_tags_from_title(title)
        tags.append("auto-imported")
        tags.append(SOURCE_TAG.split(":")[0])  # 'opencode-import'

        # Determine category — most analysis content is "fact" (objective info)
        category = "fact"

        # Use session title as memory title (truncated)
        mem_title = title[:80] if title else f"Session {sid[:16]}"

        source_str = f"{SOURCE_TAG}:{sid}"

        if args.dry_run:
            print(
                f"  DRY: would import {sid[:16]} '{mem_title}' ({len(text)} chars, tags={tags[:3]})"
            )
            imported += 1
            continue

        # Save memory
        try:
            mb.save_memory(
                category=category,
                content=text,
                tags=tags,
                source=source_str,
                scope="project",
                allow_duplicate=False,
            )
            imported += 1
            if imported % 10 == 0:
                print(f"  imported {imported}...")
        except Exception as e:
            errors += 1
            print(f"  ERROR importing {sid[:16]}: {e}")

    print(f"\n=== Import summary ===")
    print(f"  imported: {imported}")
    print(f"  skipped (existing): {skipped_existing}")
    print(f"  skipped (empty): {skipped_empty}")
    print(f"  errors: {errors}")


if __name__ == "__main__":
    main()
