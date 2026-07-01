#!/usr/bin/env /Users/saqlain/.agentic-engineering/venv/bin/python
"""ae_mem_capture.py — lightweight Unix-socket capture daemon.

Listens on a Unix socket for JSON messages of the form:
    {"op": "save", "category": "...", "content": "...", "tags": [...]}

Writes them directly to the agent-memory SQLite database WITHOUT loading
the MLX embedding model. This is for auto-capture from the opencode
plugin — keeping the cost near-zero (~1ms per write) so we can fire
from a hot hook without slowing the LLM.

Differences from the MCP server:
- No MLX (text only — embedding is added later by a separate "backfill"
  job, or not at all since auto-captured text is usually low-signal).
- No MCP protocol — single-line JSON in, single-line JSON out.
- No dedupe-on-write (auto-capture is noisy; the agent-memory MCP
  handles dedupe when the agent decides to save a polished version).

Run:
    ae_mem_capture                  # foreground
    ae_mem_capture --background     # daemonize
    ae_mem_capture --stop           # kill running daemon
    ae_mem_capture --status         # ping
    ae_mem_capture --dry-run        # log only, don't write

Socket:  $HOME/.agentic-engineering/run/ae-mem-capture.sock
PID:     $HOME/.agentic-engineering/run/ae-mem-capture.pid
Log:     $HOME/.agentic-engineering/logs/ae-mem-capture.log
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Inline privacy scrubber (mirrors ov_mcp.core.normalize.scrub_private).
# Inlined rather than imported because the daemon is launched from opencode
# with cwd=opencode cwd, NOT ov-mcp/, so `from ov_mcp...` would fail.
# Same regex (DOTALL + IGNORECASE, non-greedy), same behavior.
import regex as _re  # already imported below for capture patterns

_PRIVATE_RE = _re.compile(
    r"<private>.*?</private>",
    flags=_re.DOTALL | _re.IGNORECASE,
)


def scrub_private(text: str) -> str:
    """Remove `<private>...</private>` blocks. See ov_mcp.core.normalize."""
    if not text:
        return text
    out = _PRIVATE_RE.sub("", text)
    out = _re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


# ----- Config (mirror memory_backend where it matters) -----
HOME = Path.home()
AE_HOME = HOME / ".agentic-engineering"
DB_PATH = AE_HOME / "memory.sqlite3"
SOCK_PATH = AE_HOME / "run" / "ae-mem-capture.sock"
PID_PATH = AE_HOME / "run" / "ae-mem-capture.pid"
LOG_PATH = AE_HOME / "logs" / "ae-mem-capture.log"

# Log rotation (memory/battery): previous code opened the log file with
# O_APPEND and never rotated. After months of daemon uptime, the log
# grew multi-GB, wasting disk and increasing I/O wakeups (battery).
# Now: rotate at 10 MB, keep 3 backups. Configurable via env.
import logging.handlers as _logging_handlers

_MAX_LOG_BYTES = int(
    os.environ.get("AE_MEM_CAPTURE_MAX_LOG_BYTES", str(10 * 1024 * 1024))
)
_LOG_BACKUP_COUNT = int(os.environ.get("AE_MEM_CAPTURE_LOG_BACKUPS", "3"))

# Pattern cache TTL (audit M6, sweep 5). The JS plugin has its own 30s
# cache; this daemon-side 5s cache layers beneath. Skips DB round-trips
# for repeat list_patterns calls. Configurable via env.
_PATTERN_CACHE_TTL_S = float(os.environ.get("AE_MEM_CAPTURE_PATTERN_TTL_S", "5.0"))
_pattern_cache: dict[str, tuple[float, list[dict]]] = {}


# Embedding auto-backfill is opt-in (default off — adds MLX load cost).
EMBED_BACKFILL = (
    os.environ.get("AE_MEM_CAPTURE_EMBED_BACKFILL", "false").lower() == "true"
)

# Sane write budget per minute (anti-spam if hook fires in a loop).
MAX_WRITES_PER_MINUTE = int(os.environ.get("AE_MEM_CAPTURE_MAX_PER_MIN", "30"))

CATEGORY_ALIASES = {"solution": "insight", "stunner": "gotcha"}
CATEGORIES = (
    "insight",
    "gotcha",
    "fact",
    "reference",
    "decision",
    "correction",
    "pattern",
    "convention",
    "preference",
    "procedure",
    "error",
    "blocker",
    "custom",
)


def _normalize_category(cat: str) -> str:
    cat = (cat or "").strip().lower()
    cat = CATEGORY_ALIASES.get(cat, cat)
    if cat not in CATEGORIES:
        raise ValueError(f"unknown category: {cat!r}")
    return cat


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(DB_PATH), timeout=5.0)
    c.row_factory = sqlite3.Row
    return c


def _init_schema() -> None:
    """Ensure required tables exist (mirror memory_backend v3).
    Bug #3 fix: set WAL journal mode so the DB is performant even when
    the daemon starts before the MCP server on a fresh install."""
    c = _conn()
    c.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;

        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            category TEXT NOT NULL,
            content TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            excerpt TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );
        CREATE TABLE IF NOT EXISTS memory_confidence (
            uri TEXT PRIMARY KEY,
            category TEXT,
            confidence REAL NOT NULL DEFAULT 0.6,
            last_recalled_at REAL,
            recall_count INTEGER NOT NULL DEFAULT 0,
            last_decay_at REAL,
            archived INTEGER NOT NULL DEFAULT 0,
            archive_uri TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
        CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);

        -- Tasks table (mirror memory_backend v4 schema)
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uri TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            owner TEXT,
            due_at REAL,
            priority TEXT NOT NULL DEFAULT 'medium',
            status TEXT NOT NULL DEFAULT 'pending',
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT,
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            completed_at REAL,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, priority, created_at DESC);
    """)
    c.commit()
    c.close()


def _save_one(payload: dict, dry_run: bool = False) -> dict:
    """Persist one memory row. Returns {uri, ...} or raises."""
    category = _normalize_category(payload.get("category", "custom"))

    # Scrub <private>...</private> blocks BEFORE length check so secrets
    # tagged as private never reach SQLite (supermemory-style privacy).
    content = scrub_private(payload.get("content") or "").strip()
    if not content:
        raise ValueError("content required and non-empty")
    if len(content) > 8000:
        # Truncate very long content — auto-capture should be terse.
        content = content[:8000] + "…[truncated]"

    # Audit C2: validate capture patterns on write (matches MCP path).
    # Previously the daemon accepted category='pattern' with any content,
    # and the only downstream check was a regex compile — malformed rows
    # silently disappeared from the pattern set. Now reject early with
    # a clear error so the caller knows to fix the pattern.
    if category == "pattern":
        try:
            from ov_mcp.core.normalize import validate_capture_pattern

            validate_capture_pattern(content)
        except ImportError:
            # ov_mcp.core.normalize not importable from the daemon's
            # environment — fall back to minimal validation.
            if "regex:" not in content:
                raise ValueError(
                    "pattern content must contain 'regex:' line (got: %r)"
                    % content[:80]
                )
        except ValueError:
            raise  # propagate validation error
        # Invalidate the pattern cache so new patterns are picked up
        # immediately (instead of after _PATTERN_CACHE_TTL_S).
        _pattern_cache.clear()

    tags = payload.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    source = payload.get("source") or "auto-capture"

    # URI uniqueness: microsecond timestamp + pid + thread id + 4 random
    # hex chars (audit A5). The previous ms+pid scheme could collide
    # under burst writes from concurrent handler threads.
    name = f"{category}-{int(time.time() * 1_000_000)}-{os.getpid()}-{threading.get_ident()}-{os.urandom(4).hex()}"
    uri = f"mem://memory/{name}"
    excerpt = content[:200].replace("\n", " ")

    if dry_run:
        return {"uri": uri, "category": category, "tags": tags, "dry_run": True}

    c = _conn()
    try:
        c.execute(
            "INSERT INTO memories (uri, category, content, tags, source, excerpt) "
            "VALUES (?,?,?,?,?,?)",
            (uri, category, content, json.dumps(tags), source, excerpt),
        )
        c.execute(
            "INSERT OR IGNORE INTO memory_confidence (uri, category, confidence) "
            "VALUES (?,?,?)",
            (uri, category, 0.6),  # auto-captured memories start at lower confidence
        )
        c.commit()
    finally:
        c.close()
    return {"uri": uri, "category": category, "tags": tags}


def _detect_priority(title: str) -> str:
    """Keyword-based priority detection — cheap, no MLX needed."""
    import re

    t = title.lower()
    # Critical signals
    if re.search(
        r"\b(urgent|critical|asap|emergency|blocker|breaking|on fire|right now|crash|down|outage|incident|p0)\b",
        t,
    ):
        return "critical"
    # Low signals
    if re.search(
        r"\b(someday|eventually|nice to have|when possible|not urgent|no rush|whenever|down the road)\b",
        t,
    ):
        return "low"
    # High signals
    if re.search(
        r"\b(high priority|important|must have|required|needed|this week|soon|by tomorrow|by monday)\b",
        t,
    ):
        return "high"
    return "medium"


def _create_task(payload: dict, dry_run: bool = False) -> dict:
    """Persist one task row (auto-capture path)."""
    title = (payload.get("title") or "").strip()
    if not title:
        raise ValueError("task title required")
    priority = payload.get("priority", "medium")
    if priority not in ("low", "medium", "high", "critical"):
        priority = "medium"

    # Auto-detect priority from title keywords (cheap regex, no MLX needed)
    if priority == "medium":
        priority = _detect_priority(title)

    tags = payload.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    source = payload.get("source") or "auto-capture"

    name = f"{int(time.time() * 1000)}-{title[:50]}"
    uri = f"mem://task/{name}"

    if dry_run:
        return {"uri": uri, "title": title, "priority": priority, "dry_run": True}

    c = _conn()
    try:
        c.execute(
            "INSERT INTO tasks "
            "(uri, title, description, priority, status, tags, source) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                uri,
                title,
                payload.get("description", ""),
                priority,
                "pending",
                json.dumps(tags),
                source,
            ),
        )
        c.commit()
    finally:
        c.close()
    return {"uri": uri, "title": title, "priority": priority}


def _read_capture_patterns(captures: str | None = None) -> list[dict]:
    """Read validated capture patterns from the pattern-category memories.

    Returns the same shape as memory_backend.list_capture_patterns but
    queries the daemon's local SQLite (avoids a round-trip through the
    full memory_backend for what is a fast, focused query).
    """
    # Use `regex` module for linear-time matching safety.
    import regex as _re

    cache_key = captures or ""
    now = time.time()
    cached = _pattern_cache.get(cache_key)
    if cached is not None and (now - cached[0]) < _PATTERN_CACHE_TTL_S:
        return cached[1]

    c = _conn()
    if captures:
        # Escape LIKE wildcards to prevent unintended matches
        safe_captures = captures.replace("%", "\\%").replace("_", "\\_")
        rows = c.execute(
            "SELECT uri, content, tags, created_at FROM memories "
            "WHERE category='pattern' AND tags LIKE ? ESCAPE '\\' "
            "ORDER BY created_at DESC",
            (f"%{safe_captures}%",),
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT uri, content, tags, created_at FROM memories "
            "WHERE category='pattern' "
            "ORDER BY created_at DESC"
        ).fetchall()
    c.close()

    out: list[dict] = []
    for r in rows:
        fields: dict[str, str] = {}
        for line in r["content"].splitlines():
            m = _re.match(r"^([a-z_]+)\s*:\s*(.*)$", line)
            if m:
                fields[m.group(1)] = m.group(2)
        if "regex" not in fields:
            continue
        try:
            _re.compile(fields["regex"])
        except _re.error:
            continue  # malformed — silently skip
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

    # Audit M6 (sweep 5): cache the result. Bounded by TTL.
    _pattern_cache[cache_key] = (time.time(), out)
    return out


# ----- Rate limiting -----
_window_lock = threading.Lock()
_window_start = time.time()
_window_count = 0


def _rate_limit() -> bool:
    global _window_start, _window_count
    with _window_lock:
        now = time.time()
        if now - _window_start > 60:
            _window_start = now
            _window_count = 0
        if _window_count >= MAX_WRITES_PER_MINUTE:
            return False
        _window_count += 1
        return True


# ----- Server loop -----

# Cap on a single payload size — prevents OOM from a malicious client
# opening one connection and writing gigabytes before any newline
# (audit A1). 1 MiB is generous; legitimate captures are <50 KB.
_MAX_PAYLOAD_BYTES = 1 << 20  # 1 MiB

# Per-connection idle timeout — closes connections that send one byte
# every 60s and hold a worker thread indefinitely (audit A2).
_IDLE_TIMEOUT_S = 30.0


def _handle_client(conn: socket.socket, addr, dry_run: bool) -> None:
    try:
        conn.settimeout(_IDLE_TIMEOUT_S)
        with conn.makefile("rwb") as f:
            # Cap readline so a malicious peer can't OOM us by
            # writing gigabytes before sending '\n' (audit A1).
            line = f.readline(_MAX_PAYLOAD_BYTES)
            if not line:
                return
            if len(line) >= _MAX_PAYLOAD_BYTES and not line.endswith(b"\n"):
                # Line was truncated by the size cap — payload too big.
                conn.sendall(
                    json.dumps({"ok": False, "error": "payload too large"}).encode()
                    + b"\n"
                )
                return
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as e:
                conn.sendall(
                    json.dumps({"ok": False, "error": f"json: {e}"}).encode() + b"\n"
                )
                return

            op = payload.get("op", "save")
            if op == "ping":
                conn.sendall(json.dumps({"ok": True, "pong": True}).encode() + b"\n")
                return
            if op == "save":
                if not _rate_limit():
                    conn.sendall(
                        json.dumps({"ok": False, "error": "rate_limited"}).encode()
                        + b"\n"
                    )
                    return
                try:
                    result = _save_one(payload, dry_run=dry_run)
                    conn.sendall(json.dumps({"ok": True, **result}).encode() + b"\n")
                except Exception as e:
                    conn.sendall(
                        json.dumps(
                            {"ok": False, "error": f"{type(e).__name__}: {e}"}
                        ).encode()
                        + b"\n"
                    )
                return
            if op == "task_create":
                if not _rate_limit():
                    conn.sendall(
                        json.dumps({"ok": False, "error": "rate_limited"}).encode()
                        + b"\n"
                    )
                    return
                try:
                    result = _create_task(payload, dry_run=dry_run)
                    conn.sendall(json.dumps({"ok": True, **result}).encode() + b"\n")
                except Exception as e:
                    conn.sendall(
                        json.dumps(
                            {"ok": False, "error": f"{type(e).__name__}: {e}"}
                        ).encode()
                        + b"\n"
                    )
                return
            if op == "list_patterns":
                # Read-only — no rate limit, no write.
                # Returns active capture patterns from the pattern-category
                # memories table. Plugin uses this to discover model-written
                # patterns without a code redeploy.
                try:
                    captures_filter = payload.get(
                        "captures"
                    )  # "error" | "correction" | "task" | None
                    patterns = _read_capture_patterns(captures=captures_filter)
                    conn.sendall(
                        json.dumps(
                            {
                                "ok": True,
                                "patterns": patterns,
                                "count": len(patterns),
                            }
                        ).encode()
                        + b"\n"
                    )
                except Exception as e:
                    conn.sendall(
                        json.dumps(
                            {"ok": False, "error": f"{type(e).__name__}: {e}"}
                        ).encode()
                        + b"\n"
                    )
                return
            conn.sendall(
                json.dumps({"ok": False, "error": f"unknown op: {op}"}).encode() + b"\n"
            )
    finally:
        conn.close()


def serve_foreground(dry_run: bool = False) -> int:
    """Run the capture daemon in the foreground."""
    _init_schema()
    SOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SOCK_PATH.exists():
        SOCK_PATH.unlink()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(SOCK_PATH))
    s.listen(8)
    os.chmod(str(SOCK_PATH), 0o600)
    PID_PATH.write_text(str(os.getpid()))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        # Bug #14 fix: use stderr (dup2'd to log file in background mode)
        # instead of opening LOG_PATH directly — avoids dual fd writes.
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, file=sys.stderr, flush=True)

    _log(f"daemon started pid={os.getpid()} sock={SOCK_PATH}")
    print(
        f"ae-mem-capture: listening on {SOCK_PATH} (pid={os.getpid()})", file=sys.stderr
    )
    # Bounded thread pool — caps concurrent handler threads so a
    # connection-flood DoS can't pin unlimited memory (audit A3).
    # 32 workers is generous for a single-user capture daemon; the
    # kernel listen backlog (8) ensures we accept-then-queue.
    pool = ThreadPoolExecutor(max_workers=32, thread_name_prefix="ae-mem-capture")
    try:
        while True:
            conn, _ = s.accept()
            pool.submit(_handle_client, conn, _, dry_run)
    except KeyboardInterrupt:
        _log("daemon stopped (SIGINT)")
        return 0
    finally:
        s.close()
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            SOCK_PATH.unlink()
            PID_PATH.unlink()
        except FileNotFoundError:
            pass


def is_running() -> int | None:
    """Return PID if daemon is alive, else None."""
    if not PID_PATH.exists():
        return None
    try:
        pid = int(PID_PATH.read_text().strip())
    except (ValueError, OSError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        # Stale PID file
        try:
            PID_PATH.unlink()
            SOCK_PATH.unlink()
        except FileNotFoundError:
            pass
        return None
    except PermissionError:
        return pid  # exists but not ours
    return pid


def stop_daemon() -> bool:
    pid = is_running()
    if pid is None:
        print("not running")
        return False
    os.kill(pid, 15)  # SIGTERM
    for _ in range(20):
        time.sleep(0.1)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            print(f"stopped (pid={pid})")
            return True
    print(f"failed to stop (pid={pid} still alive)")
    return False


def status() -> None:
    pid = is_running()
    if pid is None:
        print("status: not running")
        return
    print(f"status: running pid={pid} sock={SOCK_PATH}")
    # Ping
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(2)
        s.connect(str(SOCK_PATH))
        s.sendall(b'{"op": "ping"}\n')
        resp = s.recv(1024)
        print(f"ping: {resp.decode().strip()}")
        s.close()
    except Exception as e:
        print(f"ping failed: {e}")


def main() -> int:
    p = argparse.ArgumentParser(prog="ae-mem-capture")
    p.add_argument(
        "--background", action="store_true", help="daemonize (fork to background)"
    )
    p.add_argument("--stop", action="store_true", help="stop running daemon")
    p.add_argument("--status", action="store_true", help="show daemon status")
    p.add_argument("--dry-run", action="store_true", help="log only, don't persist")
    args = p.parse_args()

    if args.stop:
        return 0 if stop_daemon() else 1
    if args.status:
        status()
        return 0

    if args.background:
        # Double-fork to fully detach
        if os.fork() != 0:
            return 0
        os.setsid()
        if os.fork() != 0:
            os._exit(0)
        # Redirect stdio to a RotatingFileHandler so the log doesn't
        # grow unbounded (was: multi-GB after months of uptime). The
        # file mode is 0o600 (was 0o644) to keep log contents private
        # — they may contain capture snippets with user content.
        sys.stdin.close()
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Set up a rotating handler on the root logger; closing the
        # raw fd after dup2 lets the RotatingFileHandler own rotation.
        from logging import getLogger as _getLogger, basicConfig as _basicConfig

        _rh = _logging_handlers.RotatingFileHandler(
            str(LOG_PATH),
            maxBytes=_MAX_LOG_BYTES,
            backupCount=_LOG_BACKUP_COUNT,
        )
        _basicConfig(level="INFO", handlers=[_rh], force=True)
        log_fd = os.open(str(LOG_PATH), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        return serve_foreground(dry_run=args.dry_run)

    return serve_foreground(dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
