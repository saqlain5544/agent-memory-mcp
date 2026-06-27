#!/Users/saqlain/.agentic-engineering/venv/bin/python
"""ae-mem — standalone CLI for the agent-memory stack.

Backed by the in-process SQLite + FTS5 + MLX backend (memory_backend.py).
No HTTP, no OpenViking. All operations are local SQLite reads/writes.

Examples:
  ae-mem recall "Apple Silicon MLX embeddings"
  ae-mem list --category solution
  ae-mem skills
  ae-mem view add-local-embedding
  ae-mem core-memory get
  ae-mem save solution "Use FastAPI + mlx-embeddings for local embeddings"
  ae-mem stats
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Direct import of memory_backend (no HTTP, no OpenViking)
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import memory_backend as mb


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
def cmd_recall(args: argparse.Namespace) -> int:
    """Broad cross-scope recall."""
    r = mb.search_recall(args.query, limit=args.limit)
    print(f"Query: {args.query!r}")
    print(f"Total: {r.get('total', 0)}")
    if r.get("memories"):
        print(f"\n## MEMORIES ({len(r['memories'])})")
        for entry in r["memories"][:8]:
            score = entry.get("score", 0)
            uri = entry.get("uri", "?")
            excerpt = (entry.get("content") or "")[:120]
            print(f"  [{score:.3f}] {uri}")
            if excerpt.strip():
                print(f"           {excerpt}")
    if r.get("skills"):
        print(f"\n## SKILLS ({len(r['skills'])})")
        for entry in r["skills"][:8]:
            score = entry.get("score", 0)
            uri = entry.get("uri", "?")
            name = entry.get("name", "?")
            print(f"  [{score:.3f}] {uri}  ({name})")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Category-scoped semantic search."""
    r = mb.search_memories(
        args.query,
        category=args.category,
        limit=args.limit,
    )
    print(f"Query: {args.query!r}")
    print(f"Category: {args.category or '(all)'}")
    print(f"Total: {r.get('total', 0)}")
    for entry in r.get("memories", []):
        score = entry.get("score", 0)
        uri = entry.get("uri", "?")
        excerpt = (entry.get("content") or "")[:120]
        print(f"  [{score:.3f}] {uri}")
        if excerpt.strip():
            print(f"           {excerpt}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List saved memories from SQLite."""
    entries = mb.list_memories(
        category=args.category,
        limit=args.limit,
    )
    if not entries:
        print("(no memories)")
        return 0
    print(f"{'CATEGORY':12} {'TAGS':30} {'URI':<60}")
    print("-" * 110)
    for e in entries:
        tags_str = ", ".join(e.get("tags") or [])
        excerpt = (e.get("excerpt") or "")[:60].replace("\n", " ")
        print(f"{e['category']:12} {tags_str[:30]:30} {e['uri']}")
        if excerpt:
            print(f"  {excerpt}")
    return 0


def cmd_skills(args: argparse.Namespace) -> int:
    """List saved skills."""
    skills = mb.list_skills()
    if not skills:
        print("(no skills)")
        return 0
    for s in skills:
        triggers = ", ".join(s.get("triggers") or [])
        print(f"- {s['name']}")
        print(f"    Triggers: {triggers}")
        print(f"    Source:   {s.get('source') or ''}")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    """Load full skill content."""
    v = mb.view_skill(args.name)
    if v.get("content") is None:
        print(f"Not found: {args.name}", file=sys.stderr)
        return 1
    print(v["content"])
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    """Save a memory directly."""
    r = mb.save_memory(
        category=args.category,
        content=args.content,
        tags=args.tags or [],
        source=args.source,
    )
    print(f"Saved {args.category}: {r['uri']}")
    return 0


def cmd_core_memory(args: argparse.Namespace) -> int:
    """Get or set core memory."""
    if args.core_action == "get":
        full = mb.get_core_memory_full()
        if not full["memory"] and not full["user"]:
            print("(core memory empty)")
            return 0
        if full["memory"]:
            print(f"--- memory ({len(full['memory'])}/2200 chars) ---")
            print(full["memory"])
        if full["user"]:
            print(f"\n--- user ({len(full['user'])}/1375 chars) ---")
            print(full["user"])
        return 0
    if args.core_action == "set":
        try:
            r = mb.set_core_memory(
                target=args.target,
                text=args.text,
                memory_limit=2200,
                user_limit=1375,
            )
            print(f"Set {args.target}: {r['len']}/{r['char_limit']} chars")
            return 0
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
    return 1


def cmd_stats(args: argparse.Namespace) -> int:
    """Summary statistics."""
    db_path = str(mb.DB_PATH)
    print(f"DB: {db_path}\n")
    s = mb.get_stats()
    print("MEMORIES:")
    for r in s["memories_by_category"]:
        print(f"  {r['category']:20} {r['n']:4}")
    print(f"  {'TOTAL':20} {s['total_memories']:4}")
    print(f"\nSKILLS: {s['total_skills']}")
    for sk in mb.list_skills():
        print(f"  - {sk['name']}  triggers={sk['triggers']}")
    if s.get("top_recalled"):
        print(f"\nTOP RECALLED MEMORIES:")
        for r in s["top_recalled"]:
            print(
                f"  - {r['uri']}  (recalls={r['recall_count']}, conf={r['confidence']:.3f})"
            )
    print(f"\nARCHIVED: {s['archived_count']}")
    print(f"PENDING:  {s.get('pending_count', 0)}")
    return 0


def cmd_decay(args: argparse.Namespace) -> int:
    """Run Hermes-style decay."""
    r = mb.decay_memories()
    print(f"decayed:  {r['decayed']}")
    print(f"archived: {r['archived']}")
    return 0


def cmd_dedupe(args: argparse.Namespace) -> int:
    """Find + show duplicate pairs."""
    r = mb.find_duplicates(threshold=args.threshold)
    print(f"Threshold: {args.threshold}")
    print(f"Pairs:     {r['count']}")
    for p in r["pairs"][:20]:
        print(f"  {p['score']:.3f}  canonical={p['canonical']}")
        print(f"          duplicate={p['duplicate']}  [{p['category']}]")
    return 0


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(
        prog="ae-mem",
        description="Direct CLI for ~/.agentic-engineering/ memory stack.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # recall
    sp = sub.add_parser("recall", help="Broad cross-scope recall")
    sp.add_argument("query")
    sp.add_argument("--limit", type=int, default=8)
    sp.set_defaults(func=cmd_recall)

    # search
    sp = sub.add_parser("search", help="Category-scoped semantic search")
    sp.add_argument("query")
    sp.add_argument("--category")
    sp.add_argument("--limit", type=int, default=5)
    sp.set_defaults(func=cmd_search)

    # list
    sp = sub.add_parser("list", help="List saved memories")
    sp.add_argument("--category")
    sp.add_argument("--limit", type=int, default=20)
    sp.set_defaults(func=cmd_list)

    # skills
    sp = sub.add_parser("skills", help="List saved skills")
    sp.set_defaults(func=cmd_skills)

    # view
    sp = sub.add_parser("view", help="Load full SKILL.md")
    sp.add_argument("name")
    sp.set_defaults(func=cmd_view)

    # save
    sp = sub.add_parser("save", help="Save a memory")
    sp.add_argument("category")
    sp.add_argument("content")
    sp.add_argument("--tags", nargs="*")
    sp.add_argument("--source")
    sp.set_defaults(func=cmd_save)

    # core-memory
    sp = sub.add_parser("core-memory", help="Read/write bounded core memory")
    sp.add_argument("core_action", choices=["get", "set"])
    sp.add_argument("--target", choices=["memory", "user"])
    sp.add_argument("--text")
    sp.set_defaults(func=cmd_core_memory)

    # stats
    sp = sub.add_parser("stats", help="Summary statistics")
    sp.set_defaults(func=cmd_stats)

    # decay
    sp = sub.add_parser("decay", help="Hermes-style decay + archive")
    sp.set_defaults(func=cmd_decay)

    # dedupe
    sp = sub.add_parser("dedupe", help="Find near-duplicate memories")
    sp.add_argument("--threshold", type=float, default=0.85)
    sp.set_defaults(func=cmd_dedupe)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
