"""Shared database helpers for dashboard routes."""

import sqlite3
import os
import json

DB_PATH = os.path.expanduser("~/.agentic-engineering/memory.sqlite3")


def conn():
    """Get a read-only connection to the memory DB."""
    c = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def safe_json(val):
    """Parse JSON or return empty list."""
    if not val:
        return []
    try:
        return json.loads(val) if isinstance(val, str) else val
    except (json.JSONDecodeError, TypeError):
        return []
