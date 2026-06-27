"""singleton.py — singleton enforcement for the agent-memory MCP server.

## What this is

A 200-line daemon-hygiene helper: PID file with stale-PID cleanup,
parent-death watchdog, SIGTERM handler. Use as a context manager around
your `main()`. That is the entire surface.

Pattern: acquire on enter, release on exit (or signal). On release we
checkpoint the WAL and remove the PID file — the two operations that
must happen before the process dies.

## What this is NOT

- Not a service supervisor. We don't restart, don't respawn, don't
  monitor children. launchd is the supervisor on macOS; this file just
  makes sure *we* exit cleanly when our parent (opencode) goes away.
- Not a lock file. We do NOT block other processes from starting — we
  coexist. The PID file is for visibility (external monitors can read
  it), not mutual exclusion. opencode legitimately spawns short-lived
  stdio MCP servers per session.
- Not cross-platform. The parent-death watchdog is macOS-specific
  (no `prctl(PR_SET_PDEATHSIG)`); Linux would need a different
  signal-delivery strategy. If we ever port, this is the file that
  changes.
- Not a replacement for proper daemonization (double-fork, setsid).
  The MCP server runs as a stdio child of opencode, not a daemon. We
  don't pretend otherwise.

## Why these design choices

| Mechanism | Standard / rationale |
|---|---|
| PID file at `~/.agentic-engineering/run/<name>.pid` | Linux FHS-style; visible to `cat`, `lsof`, `pgrep`. |
| Stale-PID cleanup via `os.kill(pid, 0)` | Industry standard (PostgreSQL, MySQL, Redis all do this). Cheaper than lock files, race-free for visibility. |
| `os.getppid()` polling every 5s | macOS has no `prctl(PR_SET_PDEATHSIG)`. Poll is the portable substitute. |
| Reparent-to-1 detection | When our real parent dies and launchd adopts us, `getppid()` returns 1. That's the signal to exit. |
| Atomic PID write via `.tmp` + `replace()` | A crashed `write()` leaves a corrupt PID file; `os.replace()` is atomic on POSIX. |
| SIGTERM → checkpoint → remove PID → exit | The order matters: checkpoint first (so WAL doesn't grow unbounded), then remove PID file (so the next process sees a clean state), then exit. |
| `atexit` registration as belt-and-suspenders | If the user does `sys.exit()` without raising SIGTERM, we still cleanup. |
| `_signal` re-raise as `SIG_DFL` | Handlers shouldn't return after a terminating signal — re-raise so the default action runs. |

## Cross-references

- Used by `server.py:main()` as a context manager (line ~600).
- The zombie problem this solves is documented as an agent-memory
  stunner (cosine match: search "opencode restart zombie").
- Linux equivalent would use `prctl(PR_SET_PDEATHSIG, SIGTERM)` from
  `<sys/prctl.h>`; tracked as a known portability gap.
- opencode plugin docs: `https://opencode.ai/docs/plugins.md` (this
  is a hosted MCP server, but the lifecycle concerns are similar).

Usage:
    from singleton import Singleton
    with Singleton("agent-memory-mcp", db_path=mb.DB_PATH):
        main()
    # PID file removed; WAL checkpointed; clean shutdown.
"""

from __future__ import annotations

import atexit
import os
import signal
import sqlite3
import sys
import threading
import time
from pathlib import Path

# Default path: ~/.agentic-engineering/run/agent-memory-mcp.pid
_DEFAULT_RUN_DIR = Path.home() / ".agentic-engineering" / "run"


class Singleton:
    """PID-file singleton with stale-PID cleanup and parent-death watchdog."""

    def __init__(
        self,
        name: str,
        run_dir: Path | None = None,
        parent_watch_interval: float = 5.0,
        db_path: Path | None = None,
    ) -> None:
        self.name = name
        self.run_dir = Path(run_dir or _DEFAULT_RUN_DIR)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.pidfile = self.run_dir / f"{name}.pid"
        self.parent_watch_interval = parent_watch_interval
        self.db_path = db_path
        self._stop = threading.Event()
        self._watchdog: threading.Thread | None = None
        self._acquired = False

    # --- context manager ----------------------------------------------------
    def __enter__(self) -> "Singleton":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    # --- acquire / release --------------------------------------------------
    def acquire(self) -> None:
        self._cleanup_stale_pidfile()
        self._write_pidfile()
        self._install_signal_handlers()
        atexit.register(self._cleanup_at_exit)
        self._start_parent_watchdog()
        self._acquired = True

    def release(self) -> None:
        if not self._acquired:
            return
        self._acquired = False
        self._stop.set()
        if self._watchdog and self._watchdog.is_alive():
            self._watchdog.join(timeout=2.0)
        self._checkpoint_wal()
        self._remove_pidfile()

    # --- internals ----------------------------------------------------------
    def _cleanup_stale_pidfile(self) -> None:
        """If pidfile points to a dead PID, remove it."""
        if not self.pidfile.exists():
            return
        try:
            recorded = int(self.pidfile.read_text().strip().split()[0])
        except (ValueError, IndexError, OSError):
            # Corrupt pidfile — remove it.
            self.pidfile.unlink(missing_ok=True)
            return
        try:
            os.kill(recorded, 0)
            # Still alive. We do NOT abort — opencode legitimately spawns
            # short-lived stdio MCP servers per session, and multiple
            # instances can coexist because each holds the DB only briefly.
            # We log to stderr for visibility and proceed.
            print(
                f"[singleton:{self.name}] another instance (pid={recorded}) is alive; "
                f"coexisting (this is normal for stdio MCP).",
                file=sys.stderr,
            )
        except ProcessLookupError:
            # Dead — stale.
            self.pidfile.unlink(missing_ok=True)
        except PermissionError:
            # Owned by another user — leave alone.
            print(
                f"[singleton:{self.name}] pidfile owned by another user; "
                f"pid={recorded}. Leaving untouched.",
                file=sys.stderr,
            )

    def _write_pidfile(self) -> None:
        """Write pid, ppid, start_time, name."""
        payload = f"{os.getpid()} {os.getppid()} {time.time():.3f} {self.name}\n"
        # Atomic write: write to .tmp then rename.
        tmp = self.pidfile.with_suffix(".pid.tmp")
        tmp.write_text(payload)
        tmp.replace(self.pidfile)

    def _remove_pidfile(self) -> None:
        # Only remove if it's ours (PID still matches) — avoid clobbering
        # a pidfile rewritten by a newer instance.
        try:
            recorded = int(self.pidfile.read_text().strip().split()[0])
            if recorded == os.getpid():
                self.pidfile.unlink(missing_ok=True)
        except (ValueError, IndexError, OSError, FileNotFoundError):
            pass

    def _install_signal_handlers(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            try:
                signal.signal(sig, self._on_signal)
            except (ValueError, OSError):
                # SIGTERM handler can't be installed from non-main thread;
                # or we're in a thread that already has a handler.
                pass

    def _on_signal(self, signum: int, _frame) -> None:
        print(
            f"[singleton:{self.name}] caught signal {signum}; shutting down",
            file=sys.stderr,
        )
        self._stop.set()
        self._checkpoint_wal()
        self._remove_pidfile()
        # Re-raise as default handler to actually exit.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    def _cleanup_at_exit(self) -> None:
        if self._acquired:
            self._checkpoint_wal()
            self._remove_pidfile()

    def _checkpoint_wal(self) -> None:
        """Truncate the WAL — bounds WAL file growth over time."""
        if not self.db_path:
            return
        db = Path(self.db_path)
        if not db.exists():
            return
        try:
            conn = sqlite3.connect(str(db), timeout=2.0)
            try:
                # TRUNCATE = checkpoint + truncate WAL to zero length.
                # PASSIVE = don't block writers; FULL = wait for readers.
                # We use TRUNCATE which performs a passive checkpoint then
                # truncates the WAL.
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
        except sqlite3.Error as e:
            print(
                f"[singleton:{self.name}] WAL checkpoint failed: {e}", file=sys.stderr
            )

    # --- parent-death watchdog ---------------------------------------------
    def _start_parent_watchdog(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name=f"singleton-watchdog-{self.name}",
            daemon=True,
        )
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        """Exit if our parent process dies or gets reparented to launchd."""
        original_ppid = os.getppid()
        # If we're already an orphan (parent=1), bail immediately.
        if original_ppid == 1:
            print(f"[singleton:{self.name}] orphan at start; exiting", file=sys.stderr)
            os._exit(0)
        while not self._stop.wait(self.parent_watch_interval):
            ppid = os.getppid()
            if ppid != original_ppid and ppid == 1:
                # Reparented to launchd — our real parent (opencode) is gone.
                print(
                    f"[singleton:{self.name}] parent died (was {original_ppid}, "
                    f"now reparented to launchd); shutting down",
                    file=sys.stderr,
                )
                self._stop.set()
                self._checkpoint_wal()
                self._remove_pidfile()
                os._exit(0)
