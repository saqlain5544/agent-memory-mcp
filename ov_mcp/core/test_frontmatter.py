"""Tests for frontmatter parser."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ov_mcp.core.frontmatter import parse_frontmatter, validate_skill_fields


def test_simple_frontmatter():
    text = """---
name: agent-memory-recall
description: When to call memory_recall
---

# Body content here
"""
    fm, body = parse_frontmatter(text)
    assert fm["name"] == "agent-memory-recall"
    assert fm["description"] == "When to call memory_recall"
    assert body.strip() == "# Body content here"


def test_full_frontmatter():
    text = """---
name: ctx-doctor
description: |
  Run context-mode diagnostics.
  Checks runtimes, hooks, FTS5.
user_invocable: true
triggers:
  - /context-mode:ctx-doctor
  - run diagnostics
requires:
  - agent-memory-core
version: 1.2.0
deprecated: false
---

# Body
"""
    fm, body = parse_frontmatter(text)
    assert fm["name"] == "ctx-doctor"
    assert "Run context-mode diagnostics" in fm["description"]
    assert fm["user_invocable"] is True
    assert fm["triggers"] == ["/context-mode:ctx-doctor", "run diagnostics"]
    assert fm["requires"] == ["agent-memory-core"]
    assert fm["version"] == "1.2.0"
    assert fm["deprecated"] is False


def test_no_frontmatter():
    text = "# Just markdown\n\nNo frontmatter here."
    fm, body = parse_frontmatter(text)
    assert fm == {}
    assert body == text


def test_inline_list():
    text = """---
name: test
description: x
triggers: [a, b, c]
---

body
"""
    fm, body = parse_frontmatter(text)
    assert fm["triggers"] == ["a", "b", "c"]


def test_boolean_coercion():
    text = """---
name: test
description: x
deprecated: true
user_invocable: false
---

body
"""
    fm, body = parse_frontmatter(text)
    assert fm["deprecated"] is True
    assert fm["user_invocable"] is False


def test_quoted_string():
    text = """---
name: "quoted name with spaces"
description: 'single quoted'
---

body
"""
    fm, body = parse_frontmatter(text)
    assert fm["name"] == "quoted name with spaces"
    assert fm["description"] == "single quoted"


def test_validate_required_fields():
    fm, body = {"name": "x", "description": "y"}, "body content"
    errors, warnings = validate_skill_fields(fm, body)
    assert errors == []


def test_validate_missing_name():
    fm, body = {"description": "y"}, "body"
    errors, warnings = validate_skill_fields(fm, body)
    assert "name" in str(errors)


def test_validate_empty_body():
    fm, body = {"name": "x", "description": "y"}, ""
    errors, warnings = validate_skill_fields(fm, body)
    assert any("empty" in e.lower() for e in errors)


def test_validate_triggers_type():
    fm, body = {"name": "x", "description": "y", "triggers": "not a list"}, "body"
    errors, warnings = validate_skill_fields(fm, body)
    assert any("triggers" in e for e in errors)


def test_validate_requires_type():
    fm, body = {"name": "x", "description": "y", "requires": "single string"}, "body"
    errors, warnings = validate_skill_fields(fm, body)
    assert any("requires" in e for e in errors)


def _run_all():
    import inspect

    tests = [
        (n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)
    ]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{passed + failed} tests passed")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
