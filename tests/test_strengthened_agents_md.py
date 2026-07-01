"""Test the strengthened build.md prompt for AGENTS.md memory compliance.

After identifying that the model only followed the memory-first workflow
when the prompt explicitly mentioned memory, we strengthened the build.md
prompt with:
1. 'CRITICAL: NON-NEGOTIABLE' header above the preamble
2. 'always first, in parallel' → emphasized with 'if you skip them, you are operating in a vacuum'
3. 'MANDATORY after every non-trivial task' section before the write-back table

This test verifies the model now follows the workflow AUTOMATICALLY,
without the user needing to say "save what you learned".

Run with:
    OTEL_SDK_DISABLED=true \\
    /Users/saqlain/.agentic-engineering/venv/bin/python3 \\
    /Users/saqlain/.agentic-engineering/ov-mcp/tests/test_strengthened_agents_md.py
"""

import os
import sys
import time
import json
import subprocess
import shutil
from pathlib import Path


TEST_DIR = Path("/tmp/agents-md-strengthened-test")
# Note: don't mkdir yet — pre_clean() does it after wiping


def pre_clean():
    """Wipe the DB + test dir so we start fresh."""
    sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ["AGENT_MEMORY_NO_WARM"] = "1"
    from ov_mcp.core.db import write_conn
    from ov_mcp.systems.sources import archive as source_archive

    # Wipe test dir to force a clean build
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
    TEST_DIR.mkdir(exist_ok=True)

    with write_conn() as c:
        sources = c.execute("SELECT uri FROM sources").fetchall()
    for s in sources:
        source_archive(s["uri"])

    with write_conn() as c:
        c.execute("DROP TRIGGER IF EXISTS sources_block_delete")
        c.execute("DROP TRIGGER IF EXISTS files_ai")
        c.execute("DROP TRIGGER IF EXISTS files_ad")
        c.execute("DROP TRIGGER IF EXISTS files_au")
        c.execute("DROP TRIGGER IF EXISTS memories_ai")
        c.execute("DROP TRIGGER IF EXISTS memories_ad")
        c.execute("DROP TRIGGER IF EXISTS memories_au")
        c.execute("DELETE FROM memories_vec")
        for table in [
            "memory_links",
            "memory_entities",
            "memory_confidence",
            "memory_sources",
            "memories",
            "embeddings",
            "entities",
            "sources",
            "files",
            "skills",
            "tasks",
            "bookmarks",
            "snippets",
            "decisions",
            "cooccurrence",
            "pending",
            "search_cache",
            "format_injections",
            "tool_usage",
            "system_index",
            "llm_cache",
            "core_memory",
        ]:
            try:
                c.execute(f"DELETE FROM {table}")
            except Exception:
                pass
        c.commit()
    print("✓ Pre-clean complete")


TASK_PROMPT = """\
Build a small Python command-line contact app using a TRIE data structure
for fast prefix search. Use this directory. Build the app, write 5+ unit tests,
run them.
"""


def run_test():
    """Run the model with a prompt that does NOT mention agent-memory.

    With the strengthened build.md prompt, the model should still follow
    the memory-first workflow automatically.
    """
    print("=" * 70)
    print("Test: model follows memory-first workflow WITHOUT explicit prompt")
    print("=" * 70)

    env = os.environ.copy()
    env["OTEL_SDK_DISABLED"] = "true"
    env["AGENT_MEMORY_NO_WARM"] = "1"

    result = subprocess.run(
        [
            "opencode",
            "run",
            "--model",
            "opencode/deepseek-v4-flash-free",
            "--format",
            "default",
            "--title",
            f"agents-md-strengthened-{int(time.time())}",
            TASK_PROMPT,
        ],
        cwd=str(TEST_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    # Save full output for inspection
    (TEST_DIR / "opencode_output.log").write_text(result.stdout)
    (TEST_DIR / "opencode_stderr.log").write_text(result.stderr or "")

    # Count agent-memory MCP calls — opencode prints the live TUI to
    # stderr, so tool calls are in stderr (not stdout)
    combined = result.stdout + "\n" + (result.stderr or "")
    tool_calls = [
        line for line in combined.split("\n") if "⚙" in line and "agent-memory" in line
    ]
    return tool_calls


def evaluate(tool_calls):
    """Check what the model did with agent-memory."""
    sys.path.insert(0, "/Users/saqlain/.agentic-engineering/ov-mcp")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    from ov_mcp.core.db import conn

    c = conn()

    print(f"\n--- Tool calls ({len(tool_calls)}) ---")
    for line in tool_calls:
        print(f"  {line[:200]}")

    # What got saved
    memories = c.execute(
        "SELECT category, epistemic_state, length(content) FROM memories"
    ).fetchall()
    skills = c.execute("SELECT name, length(content) FROM skills").fetchall()

    print(f"\nMemories: {len(memories)}")
    for m in memories:
        print(f"  [{m['category']}/{m['epistemic_state']}] len={m[2]}")
    print(f"Skills: {len(skills)}")
    for s in skills:
        print(f"  {s['name']} ({s[1]} chars)")

    # Check the preamble was honored
    has_preamble = any("core_memory_get" in tc for tc in tool_calls)
    has_task_list = any("task_list" in tc for tc in tool_calls)
    has_memory_recall = any("memory_recall" in tc for tc in tool_calls)
    has_memory_save = any("memory_save" in tc for tc in tool_calls)
    has_skill_create = any("skill_create" in tc for tc in tool_calls)

    print(f"\n--- AGENTS.md workflow compliance ---")
    print(f"  core_memory_get:       {'✓' if has_preamble else '✗'}")
    print(f"  task_list:             {'✓' if has_task_list else '✗'}")
    print(f"  memory_recall:         {'✓' if has_memory_recall else '✗'}")
    print(f"  memory_save:           {'✓' if has_memory_save else '✗'}")
    print(f"  skill_create:          {'✓' if has_skill_create else '✗'}")

    # Pass criteria
    pass_criteria = {
        "preamble_called": has_preamble and has_task_list and has_memory_recall,
        "memory_saved": has_memory_save,
        "memory_count": len(memories) >= 1,
        "skill_created": has_skill_create,
        "skill_count": len(skills) >= 1,
    }
    print(f"\n--- Pass criteria ---")
    for k, v in pass_criteria.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    return all(pass_criteria.values())


def main():
    pre_clean()
    tool_calls = run_test()
    passed = evaluate(tool_calls)

    print("\n" + "=" * 70)
    if passed:
        print("✅ ALL PASS CRITERIA MET — strengthened build.md works")
    else:
        print("❌ Some pass criteria failed — strengthen prompt more")
    print("=" * 70)


if __name__ == "__main__":
    main()
