"""Settings system: per-container tuning overrides.

Mirrors supermemory's /v3/settings API but local-only. Each setting is a
(key, scope, value) row — `scope` is either 'global' (applies everywhere)
or a container_tag (overrides global for that container only).

Defaults — used when no row exists for a given (key, scope) — live in
`SETTINGS_DEFAULTS` below. Settings.get returns the merged view:
container-scoped overrides shadow global, which shadows defaults.

Initial tunables wired to this system:
  - dedupe_threshold       : cosine threshold for save_memory dedupe (default 0.92)
  - decay_half_life_days   : decay_memories half-life (default 30)
  - keyword_patterns_enabled : enable keyword auto-capture (default true)
  - scope_filter_strict    : if true, scope=unknown drops items without any
                             container tag (default false)
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from ov_mcp.core.db import conn, write_conn
from ov_mcp.core.schema import settings as _settings_table
from ov_mcp.shapes import shape_item


# Schema-validated defaults. Callers should read these when no row exists
# so behavior stays consistent across versions.
SETTINGS_DEFAULTS: dict[str, Any] = {
    "dedupe_threshold": 0.92,
    "decay_half_life_days": 30,
    "keyword_patterns_enabled": True,
    "scope_filter_strict": False,
}

# Whitelist of allowed setting keys. Anything else is rejected with
# ValueError to prevent typos from silently persisting.
_ALLOWED_KEYS = frozenset(SETTINGS_DEFAULTS.keys())


def _validate_key(key: str) -> str:
    if key not in _ALLOWED_KEYS:
        raise ValueError(
            f"unknown setting key {key!r}. Allowed: {sorted(_ALLOWED_KEYS)}."
        )
    return key


def _validate_value(key: str, value: Any) -> Any:
    """Type-check against the default for the given key."""
    default = SETTINGS_DEFAULTS[key]
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be bool, got {type(value).__name__}")
    elif isinstance(default, (int, float)):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{key} must be number, got {type(value).__name__}")
        # Range checks for known thresholds
        if key == "dedupe_threshold" and not (0.0 <= value <= 1.0):
            raise ValueError(f"dedupe_threshold must be in [0.0, 1.0], got {value}")
        if key == "decay_half_life_days" and value <= 0:
            raise ValueError(f"decay_half_life_days must be > 0, got {value}")
    return value


def get(scope: str = "global") -> dict[str, Any]:
    """Get effective settings for a scope.

    Returns the merged view: defaults <- global overrides <- scope overrides.
    """
    out: dict[str, Any] = dict(SETTINGS_DEFAULTS)
    c = conn()

    # Apply global overrides first.
    for row in c.execute(
        f"SELECT {_settings_table.c.key}, {_settings_table.c.value} "
        f"FROM {_settings_table.name} "
        f"WHERE {_settings_table.c.scope} = 'global'"
    ).fetchall():
        try:
            out[row["key"]] = json.loads(row["value"])
        except json.JSONDecodeError:
            pass  # skip malformed (corrupt) row

    # Then container-specific overrides.
    if scope != "global":
        for row in c.execute(
            f"SELECT {_settings_table.c.key}, {_settings_table.c.value} "
            f"FROM {_settings_table.name} "
            f"WHERE {_settings_table.c.scope} = ?",
            (scope,),
        ).fetchall():
            try:
                out[row["key"]] = json.loads(row["value"])
            except json.JSONDecodeError:
                pass

    return out


def update(scope: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Upsert settings for a scope. Returns the new effective view.

    Pass scope='global' for universal overrides, or a container_tag for
    per-container overrides. Pass an empty dict to no-op (returns current
    effective settings).
    """
    if not isinstance(settings, dict):
        raise ValueError(f"settings must be dict, got {type(settings).__name__}")

    validated: dict[str, Any] = {}
    for k, v in settings.items():
        _validate_key(k)
        validated[k] = _validate_value(k, v)

    if validated:
        now = time.time()
        with write_conn() as c:
            for k, v in validated.items():
                c.execute(
                    f"""
                    INSERT INTO {_settings_table.name}
                        ({_settings_table.c.key}, {_settings_table.c.scope},
                         {_settings_table.c.value}, {_settings_table.c.updated_at})
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT({_settings_table.c.key}, {_settings_table.c.scope}) DO UPDATE SET
                        {_settings_table.c.value} = excluded.{_settings_table.c.value},
                        {_settings_table.c.updated_at} = excluded.{_settings_table.c.updated_at}
                    """,
                    (k, scope, json.dumps(v), now),
                )
            c.commit()

    return get(scope)


def list_scopes() -> list[dict]:
    """List all scopes that have at least one setting, with key count.

    Useful for /memory-settings UI to show which containers have overrides.
    """
    c = conn()
    rows = c.execute(
        f"""
        SELECT {_settings_table.c.scope}, COUNT(*) AS n, MAX({_settings_table.c.updated_at}) AS last_updated
        FROM {_settings_table.name}
        GROUP BY {_settings_table.c.scope}
        ORDER BY {_settings_table.c.scope}
        """
    ).fetchall()
    return [dict(r) for r in rows]


def reset(scope: str, keys: Optional[list[str]] = None) -> int:
    """Delete settings rows. Returns number deleted.

    If `keys` is None, deletes all rows for the scope. Otherwise deletes
    only the specified keys (silently ignores keys that don't exist).
    """
    with write_conn() as c:
        if keys is None:
            cur = c.execute(
                f"DELETE FROM {_settings_table.name} WHERE {_settings_table.c.scope} = ?",
                (scope,),
            )
        elif not keys:
            # Empty list = no-op (avoid invalid `IN ()` SQL).
            return 0
        else:
            placeholders = ",".join("?" * len(keys))
            cur = c.execute(
                f"DELETE FROM {_settings_table.name} "
                f"WHERE {_settings_table.c.scope} = ? AND {_settings_table.c.key} IN ({placeholders})",
                (scope, *keys),
            )
        c.commit()
        return cur.rowcount


__all__ = [
    "SETTINGS_DEFAULTS",
    "get",
    "update",
    "list_scopes",
    "reset",
]
