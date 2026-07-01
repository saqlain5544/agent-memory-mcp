"""Tests for tag_schema.py query-side extraction.

Covers the new schema-driven entity extraction, slugifier registry, and
multi-value pattern registry. Run with `python -m pytest` from the
ov_mcp directory, or directly: `python ov_mcp/core/test_tag_schema.py`.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ov_mcp.core.tag_schema import (
    _PREFIXES,
    _SLUGIFIERS,
    _MULTI_VALUE_CONTEXT,
    _DEFAULT_STOPWORDS,
    _slugify_quran_root,
    _slugify_code_module,
    _slugify_code_file,
    extract_query_entities,
    register_slugifier,
    register_multi_value_pattern,
    get_boost_for_prefix,
    validate_tag,
    make_module_tag,
    make_file_tag,
    make_function_tag,
)


# ======================================================================
# extract_query_entities — Quranic domain
# ======================================================================


def test_quranic_root_basic():
    """'root nhr' extracts the single canonical form."""
    assert "quran:root:nhr" in extract_query_entities("root nhr")


def test_quranic_root_hyphenated_produces_slug_and_raw():
    """'root r-h-m' produces both raw and slugified forms."""
    ents = extract_query_entities("root r-h-m")
    assert "quran:root:r-h-m" in ents
    assert "quran:root:rhm" in ents


def test_quranic_root_buckwalter_produces_sh_slug():
    """'root $yA' (Buckwalter for شي) produces the sh-suffixed slug."""
    ents = extract_query_entities("root $yA")
    assert "quran:root:$ya" in ents  # raw lowercased
    assert "quran:root:shya" in ents  # $ → sh


def test_quranic_surah_extracts_surah_tag():
    """'surah 2 verse 183' produces the surah tag (and the ayah, if matched)."""
    assert "quran:surah:2" in extract_query_entities("surah 2 verse 183")


def test_quranic_ayah_extracts_ayah_and_surah():
    """'ayah 2:183' produces both quran:ayah:2:183 and quran:surah:2."""
    ents = extract_query_entities("ayah 2:183")
    assert "quran:ayah:2:183" in ents
    assert "quran:surah:2" in ents


def test_quranic_ayah_synonyms():
    """'verse 5:3' and 'Ayah 1:1' all extract ayah tags.

    Note: 'v.2:5' is not currently in the synonym list — 'v.' is
    a research-paper convention but the synonym list has v. with
    optional period. Adding it would also be reasonable.
    """
    assert "quran:ayah:5:3" in extract_query_entities("verse 5:3")
    assert "quran:ayah:1:1" in extract_query_entities("Ayah 1:1")


def test_quranic_out_of_range_silent_drop():
    """Surah > 114 or ayah > 300 is silently dropped."""
    assert "quran:surah:200" not in extract_query_entities("surah 200")
    assert "quran:ayah:99:999" not in extract_query_entities("ayah 99:999")


def test_quranic_stopword_filter_root():
    """'root analysis' does NOT produce quran:root:analysis or quran:root:analy."""
    ents = extract_query_entities("root analysis")
    assert not any("quran:root:" in t for t in ents)


def test_quranic_stopword_filter_partial_word():
    """'quran root analysis' is a partial-word match — should not produce analy."""
    ents = extract_query_entities("quran root analysis")
    assert "quran:root:analy" not in ents
    assert "quran:root:analysis" not in ents


def test_quranic_root_plural():
    """'roots' (plural) is accepted via the regex."""
    assert "quran:root:nhr" in extract_query_entities("roots nhr")


# ======================================================================
# extract_query_entities — Code domain
# ======================================================================


def test_code_module_basic():
    """'module ov_mcp/memories.py' extracts both raw and slugified forms."""
    ents = extract_query_entities("module ov_mcp/memories.py")
    assert "code:module:ov_mcp/memories.py" in ents
    assert "code:module:ov-mcp-memories" in ents  # .py stripped, _ → -


def test_code_module_dotted():
    """'module ov_mcp.format' (dotted import) produces both forms."""
    ents = extract_query_entities("module ov_mcp.format")
    assert "code:module:ov_mcp.format" in ents
    assert "code:module:ov-mcp" in ents


def test_code_function():
    """'function search_memories' produces code:function:search_memories."""
    assert "code:function:search_memories" in extract_query_entities(
        "function search_memories"
    )


def test_code_function_synonyms():
    """'method save_memory' and 'library agent_memory' work via synonyms."""
    assert "code:function:save_memory" in extract_query_entities("method save_memory")
    assert "code:module:agent_memory" in extract_query_entities("library agent_memory")


def test_code_file():
    """'file ov_mcp/systems/cross_search.py' produces raw and slugified forms."""
    ents = extract_query_entities("file ov_mcp/systems/cross_search.py")
    assert "code:file:ov_mcp/systems/cross_search.py" in ents
    assert "code:file:ov-mcp-systems-cross-search-py" in ents


def test_code_file_readme():
    """'file README.md' works."""
    ents = extract_query_entities("file README.md")
    assert "code:file:readme.md" in ents or "code:file:readme" in ents


def test_code_function_stops_at_article():
    """'function the' should NOT produce code:function:the (stopword)."""
    assert "code:function:the" not in extract_query_entities("function the")


# ======================================================================
# Edge cases
# ======================================================================


def test_empty_query():
    """Empty query produces empty set."""
    assert extract_query_entities("") == set()


def test_no_entities_in_query():
    """'this is just text' produces empty set."""
    ents = extract_query_entities("this is just a sentence with nothing special")
    assert ents == set() or all("quran:" not in t and "code:" not in t for t in ents)


def test_5g_not_surah():
    """'5G' is NOT a surah (regex requires 1-3 digits, not digit+letter)."""
    ents = extract_query_entities("5G")
    assert "quran:surah:5" not in ents


def test_2025_01_not_ayah():
    """'2025:01' is NOT an ayah (4-digit surah out of range)."""
    ents = extract_query_entities("2025:01")
    assert "quran:ayah:2025:1" not in ents
    assert "quran:ayah:25:1" not in ents


def test_punctuation_only():
    """Pure punctuation returns empty set."""
    assert extract_query_entities(".") == set()
    assert extract_query_entities("---") == set()


# ======================================================================
# Slugifier registry
# ======================================================================


def test_quran_root_slugifier_registered():
    """_slugify_quran_root is registered for quran:root:."""
    assert "quran:root:" in _SLUGIFIERS
    assert _SLUGIFIERS["quran:root:"] is _slugify_quran_root


def test_code_module_slugifier_registered():
    """_slugify_code_module is registered for code:module:."""
    assert "code:module:" in _SLUGIFIERS
    assert _SLUGIFIERS["code:module:"] is _slugify_code_module


def test_code_file_slugifier_registered():
    """_slugify_code_file is registered for code:file:."""
    assert "code:file:" in _SLUGIFIERS
    assert _SLUGIFIERS["code:file:"] is _slugify_code_file


def test_register_slugifier_decorator():
    """register_slugifier can add new slugifiers at runtime."""

    @register_slugifier("test:domain:")
    def _slugify_test(v):
        return v.upper()

    assert "test:domain:" in _SLUGIFIERS
    assert _SLUGIFIERS["test:domain:"]("hello") == "HELLO"
    del _SLUGIFIERS["test:domain:"]  # cleanup


def test_quran_slugifier_buckwalter():
    """Buckwalter $ transliterates to sh."""
    assert _slugify_quran_root("b$k") == "bshk"
    assert _slugify_quran_root("$ya") == "shya"


def test_quran_slugifier_strips_hyphens():
    """Hyphens are removed in the slug."""
    assert _slugify_quran_root("b-k-r") == "bkr"
    assert _slugify_quran_root("r-h-m") == "rhm"


def test_code_module_slugifier_strips_extension():
    """File extensions are stripped from module slugs."""
    assert _slugify_code_module("ov_mcp/memories.py") == "ov-mcp-memories"
    assert _slugify_code_module("ov_mcp.format") == "ov-mcp"


def test_code_module_slugifier_underscore_to_dash():
    """Underscores become dashes (matches make_module_tag)."""
    assert _slugify_code_module("ov_mcp/memories") == "ov-mcp-memories"
    assert _slugify_code_module("agent_memory") == "agent-memory"


def test_code_file_slugifier_keeps_extension():
    """File slugs keep the extension."""
    assert _slugify_code_file("README.md") == "readme-md"
    assert _slugify_code_file("ov_mcp/systems/x.py") == "ov-mcp-systems-x-py"


# ======================================================================
# Multi-value pattern registry
# ======================================================================


def test_ayah_multi_value_registered():
    """quran:ayah: has a multi-value pattern registered."""
    assert "quran:ayah:" in _MULTI_VALUE_CONTEXT


# ======================================================================
# Per-domain boost defaults
# ======================================================================


def test_get_boost_for_prefix_known():
    """get_boost_for_prefix returns 1.0 for registered prefixes by default."""
    assert get_boost_for_prefix("quran:root:") == 1.0
    assert get_boost_for_prefix("code:module:") == 1.0
    assert get_boost_for_prefix("code:function:") == 1.0
    assert get_boost_for_prefix("code:file:") == 1.0


def test_get_boost_for_prefix_unknown():
    """get_boost_for_prefix returns 1.0 for unknown prefixes (default)."""
    assert get_boost_for_prefix("user:something:") == 1.0
    assert get_boost_for_prefix("random:tag:") == 1.0


# ======================================================================
# Schema consistency
# ======================================================================


def test_prefixes_have_slugifier_for_quranic_code():
    """Every prefix that needs slugification has one registered."""
    for prefix, kind, _ in _PREFIXES:
        if prefix in ("quran:root:", "code:module:", "code:file:"):
            assert prefix in _SLUGIFIERS, f"missing slugifier for {prefix}"


def test_make_module_and_slug_round_trip():
    """Query extract → slug should match what make_module_tag stores."""
    test_paths = [
        "ov_mcp/memories.py",
        "ov_mcp.format",
        "ov_mcp/format/__init__.py",
        "agent_memory.py",
    ]
    for path in test_paths:
        stored = make_module_tag(path)
        q = f"module {path}"
        qe = extract_query_entities(q)
        # Either raw form or slug form should be in qe
        assert stored in qe, f"  {path}: stored={stored} qe={qe}"


def test_make_file_and_slug_round_trip():
    """File query extract → slug should match make_file_tag."""
    test_paths = [
        "ov_mcp/systems/cross_search.py",
        "ov_mcp/core/tag_schema.py",
    ]
    for path in test_paths:
        stored = make_file_tag(path)
        q = f"file {path}"
        qe = extract_query_entities(q)
        assert stored in qe, f"  {path}: stored={stored} qe={qe}"


# ======================================================================
# Stopwords
# ======================================================================


def test_quran_stopwords_present():
    """quran:root: has stopwords registered."""
    sw = _DEFAULT_STOPWORDS.get("quran:root:", set())
    assert "analysis" in sw
    assert "study" in sw
    assert "the" in sw


def test_code_function_stopwords_present():
    """code:function: has stopwords registered."""
    sw = _DEFAULT_STOPWORDS.get("code:function:", set())
    assert "the" in sw


# ======================================================================
# Test runner
# ======================================================================


def _run_all():
    """Run all test_* functions and report."""
    import inspect

    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    passed = 0
    failed = 0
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
    ok = _run_all()
    sys.exit(0 if ok else 1)
