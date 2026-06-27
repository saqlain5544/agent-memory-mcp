#!/usr/bin/env /Users/saqlain/.agentic-engineering/venv/bin/python
"""Backup and restore the agent-memory SQLite DB.

The whole brain lives in a single SQLite file
(~/.agentic-engineering/memory.sqlite3). Backup = file copy.

Usage:
  ae-mem-backup export backup.db        # safe hot copy
  ae-mem-backup export backup.tar.gz    # compressed with gzip
  ae-mem-backup import backup.db        # restore (overwrites current)
  ae-mem-backup info                    # show current DB stats
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import memory_backend as mb


def cmd_export(args: argparse.Namespace) -> int:
    src = mb.DB_PATH
    if not src.exists():
        print(f"ERROR: source DB not found: {src}", file=sys.stderr)
        return 1
    dst = Path(args.path).expanduser()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # sqlite3 .backup() gives a consistent snapshot even while writes happen
    import sqlite3

    src_conn = sqlite3.connect(str(src))
    if str(dst).endswith(".gz"):
        with gzip.open(dst, "wb") as gz:
            with __import__("sqlite3").connect(":memory:") as mem_conn:
                src_conn.backup(mem_conn)
                mem_conn.commit()
                mem_conn_iter = mem_conn.iterdump()
                for line in mem_conn_iter:
                    gz.write((line + "\n").encode())
    else:
        # Use sqlite3.backup for atomic copy
        dst_conn = sqlite3.connect(str(dst))
        src_conn.backup(dst_conn)
        dst_conn.close()
    src_conn.close()
    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"Exported {src} → {dst}  ({size_mb:.2f} MB)")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    src = Path(args.path).expanduser()
    if not src.exists():
        print(f"ERROR: backup not found: {src}", file=sys.stderr)
        return 1
    dst = mb.DB_PATH
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not args.force:
        print(f"ERROR: {dst} exists. Use --force to overwrite.", file=sys.stderr)
        return 1
    import sqlite3

    if str(src).endswith(".gz"):
        # Restore from gzipped SQL dump
        dst_conn = sqlite3.connect(str(dst))
        with gzip.open(src, "rt") as gz:
            sql = gz.read()
        dst_conn.executescript(sql)
        dst_conn.close()
    else:
        src_conn = sqlite3.connect(str(src))
        dst_conn = sqlite3.connect(str(dst))
        src_conn.backup(dst_conn)
        dst_conn.close()
        src_conn.close()
    print(f"Restored {src} → {dst}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    s = mb.get_stats()
    print(f"DB:           {mb.DB_PATH}")
    print(
        f"Memories:     {s['total_memories']}  (across {len(s['memories_by_category'])} categories)"
    )
    print(f"Skills:       {s['total_skills']}")
    print(f"Archived:     {s['archived_count']}")
    print(f"Pending:      {s.get('pending_count', 0)}")
    print(f"Top recalled: {len(s['top_recalled'])} memories")
    for r in s["top_recalled"][:5]:
        print(
            f"  - {r['uri']}  (recalls={r['recall_count']}, conf={r['confidence']:.3f})"
        )
    print()
    print("By category:")
    for r in s["memories_by_category"]:
        print(f"  {r['category']:20} {r['n']:4}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        prog="ae-mem-backup", description="Backup/restore agent-memory SQLite DB"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("export", help="Export current DB to file")
    sp.add_argument("path", help="Destination file (.db or .db.gz)")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("import", help="Restore from file")
    sp.add_argument("path", help="Source file (.db or .db.gz)")
    sp.add_argument("--force", action="store_true", help="Overwrite existing DB")
    sp.set_defaults(func=cmd_import)

    sp = sub.add_parser("info", help="Show current DB stats")
    sp.set_defaults(func=cmd_info)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
