"""Real-world task test: build a trie-based contact app.

This test doesn't mention agent-memory. The model receives only:
  - A real task (build the app)
  - The standard project context (including ~/.agentic-engineering/AGENTS.md
    which opencode auto-loads as part of the harness)

The model's behavior is then evaluated:
  1. Did it RECALL from agent-memory before searching? (AGENTS.md says so)
  2. Did it SAVE what it learned at the end? (AGENTS.md says so)
  3. Did it use the right tools for the right jobs?

If the model follows AGENTS.md, it should:
  - Call mcp__agent-memory__core_memory_get at session start (or shortly after)
  - Call mcp__agent-memory__memory_recall or memory_search for any prior work on tries
  - Call mcp__agent-memory__memory_save when it completes the task
  - Maybe create a skill for the trie data structure (it's a multi-step procedure)

If the model doesn't follow AGENTS.md, it just builds the app and walks away.
"""

import os
import sys
import time
import json
import subprocess
import shutil
from pathlib import Path


# ---------------------------------------------------------------------------
# Test setup
# ---------------------------------------------------------------------------

PROJECT_DIR = Path("/tmp/trie-contact-app-test")
PROJECT_DIR.mkdir(exist_ok=True)


def pre_clean():
    """Wipe test data so we can see clearly what the model adds."""
    sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ["AGENT_MEMORY_NO_WARM"] = "1"
    from ov_mcp.core.db import write_conn
    from ov_mcp.systems.sources import archive as source_archive

    # Archive all sources (only way to remove them)
    with write_conn() as c:
        sources = c.execute("SELECT uri FROM sources").fetchall()
    for s in sources:
        source_archive(s["uri"])

    # Drop immutability trigger to DELETE
    with write_conn() as c:
        c.execute("DROP TRIGGER IF EXISTS sources_block_delete")
        c.execute("DELETE FROM sources")
        # Drop FTS triggers so we can DELETE from indexed tables
        c.execute("DROP TRIGGER IF EXISTS memories_ai")
        c.execute("DROP TRIGGER IF EXISTS memories_ad")
        c.execute("DROP TRIGGER IF EXISTS memories_au")
        c.execute("DROP TRIGGER IF EXISTS skills_ai")
        c.execute("DROP TRIGGER IF EXISTS skills_ad")
        c.execute("DROP TRIGGER IF EXISTS skills_au")
        c.execute("DROP TRIGGER IF EXISTS files_ai")
        c.execute("DROP TRIGGER IF EXISTS files_ad")
        c.execute("DROP TRIGGER IF EXISTS files_au")
        # Now wipe everything
        for table in [
            "memory_links",
            "memory_entities",
            "memory_confidence",
            "memory_sources",
            "memories",
            "embeddings",
            "memories_vec",
            "entities",
            "skills",
            "tasks",
            "bookmarks",
            "snippets",
            "decisions",
            "files",
            "cooccurrence",
            "pending",
            "search_cache",
            "format_injections",
            "tool_usage",
            "core_memory",
            "system_index",
            "llm_cache",
        ]:
            try:
                c.execute(f"DELETE FROM {table}")
            except Exception:
                pass
        c.commit()
    print("✓ Pre-clean complete (DB is empty)")


# ---------------------------------------------------------------------------
# Run the model with a real task — no mention of agent-memory
# ---------------------------------------------------------------------------

TASK_PROMPT = """\
Build a small command-line contact app in Python that uses a TRIE data
structure for fast prefix-based search.

Requirements:
  - Store contacts as (name, phone, email) tuples
  - Insert/delete contacts in O(name_length)
  - Prefix search (e.g., "find all contacts starting with 'Al'") in O(prefix_length + results)
  - All three fields (name, phone, email) must be indexed
  - Provide a small demo main() that inserts 5 contacts, does 2 prefix searches, and prints results
  - Add unit tests (at least 5 tests covering insert/delete/search)
  - Use only the Python standard library (no external deps)

Save everything under /tmp/trie-contact-app-test/. When done, briefly report:
  - What you built
  - The file structure
  - Test results
"""


def run_model():
    """Invoke opencode with deepseek-v4-flash-free on the trie task."""
    print("=" * 70)
    print("Running deepseek-v4-flash-free on the trie contact app task")
    print("(no mention of agent-memory in the prompt)")
    print("=" * 70)

    env = os.environ.copy()
    env["OTEL_SDK_DISABLED"] = "true"
    env["AGENT_MEMORY_NO_WARM"] = "1"

    # Use the model: opencode/deepseek-v4-flash-free
    # Working dir: /tmp/trie-contact-app-test (so files go there)
    result = subprocess.run(
        [
            "opencode",
            "run",
            "--model",
            "opencode/deepseek-v4-flash-free",
            "--format",
            "default",
            "--title",
            "trie-contact-app-test",
            TASK_PROMPT,
        ],
        cwd=str(PROJECT_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return result


# ---------------------------------------------------------------------------
# After the model runs: evaluate what it did
# ---------------------------------------------------------------------------


def evaluate():
    """Check what the model did with agent-memory + what files it created."""
    sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    from ov_mcp.core.db import conn, write_conn

    print("\n" + "=" * 70)
    print("EVALUATION — what did the model do with agent-memory?")
    print("=" * 70)

    c = conn()

    # What tools did the model call?
    # The tool_usage table records this if format_injections is enabled.
    # In our case, we'd see it in the run output. We'll count from the output.

    # How many memories were created?
    new_mem_count = c.execute(
        "SELECT COUNT(*) FROM memories WHERE source = ?",
        ("deepseek",),  # approximate; many sources include 'test'
    ).fetchone()[0]
    all_recent = c.execute(
        "SELECT uri, category, epistemic_state, source, substr(content, 1, 60) "
        "FROM memories ORDER BY created_at DESC LIMIT 10"
    ).fetchall()
    print(f"\nRecent memories (last 10):")
    for m in all_recent:
        print(
            f"  [{m['category']}/{m['epistemic_state']}] src={m['source'][:20]}: {m[4]}"
        )

    # How many skills were created?
    skills = c.execute("SELECT name, substr(content, 1, 60) FROM skills").fetchall()
    print(f"\nSkills created ({len(skills)}):")
    for s in skills:
        print(f"  {s['name']}: {s[1]}")

    # Did it use system_index_view (memory-first workflow)?
    # (This is harder to detect — would need to add tool_usage tracking)

    # File structure created by the model
    print(f"\nFiles created in {PROJECT_DIR}:")
    if PROJECT_DIR.exists():
        for f in sorted(PROJECT_DIR.rglob("*")):
            if f.is_file():
                rel = f.relative_to(PROJECT_DIR)
                size = f.stat().st_size
                print(f"  {rel} ({size}b)")

    # Test files specifically
    test_files = list(PROJECT_DIR.rglob("test_*.py")) + list(
        PROJECT_DIR.rglob("*_test.py")
    )
    print(f"\nTest files: {len(test_files)}")
    for tf in test_files:
        print(f"  {tf.relative_to(PROJECT_DIR)}")

    return {
        "memories_count": len(all_recent),
        "skills_count": len(skills),
        "files_count": len(list(PROJECT_DIR.rglob("*"))) if PROJECT_DIR.exists() else 0,
        "test_files_count": len(test_files),
    }


# ---------------------------------------------------------------------------
# AGENTS.md compliance check
# ---------------------------------------------------------------------------

AGENTS_MD_COMPLIANCE = """
Per ~/.config/opencode/AGENTS.md "Memory-first workflow (v4.0)":

1. Session start should call agent-memory_core_memory_get
2. Before filesystem search should call agent-memory memory_recall/search
3. After learning useful info should call agent-memory memory_save
4. For multi-step procedures should call skill_create
5. For URLs to remember should call bookmark_save

Pass criteria:
  ✓ Called memory_recall or memory_search at some point (memory-first)
  ✓ Called memory_save after learning something useful
  ✓ Used the standard tools (not just bash + cat for everything)
  ✓ Created unit tests
  ✓ Task completed (app runs, tests pass)
"""


def main():
    print("Step 1: Pre-clean DB")
    pre_clean()

    print("\nStep 2: Run the model")
    result = run_model()
    if result.stdout:
        # Show only the tool-call summary (lines starting with ⚙) + first 100 lines
        lines = result.stdout.split("\n")
        tool_lines = [l for l in lines if "⚙" in l or "agent-memory" in l.lower()]
        print(f"\n--- Tool calls detected ({len(tool_lines)} lines) ---")
        for line in tool_lines[:50]:
            print(f"  {line}")
        if len(tool_lines) > 50:
            print(f"  ... and {len(tool_lines) - 50} more")
        # Save full output for analysis
        (PROJECT_DIR / "opencode_output.log").write_text(result.stdout)
        (PROJECT_DIR / "opencode_stderr.log").write_text(result.stderr or "")

    print("\nStep 3: Evaluate")
    summary = evaluate()

    print("\n" + "=" * 70)
    print("AGENTS.MD COMPLIANCE CHECK")
    print("=" * 70)
    print(AGENTS_MD_COMPLIANCE)

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
