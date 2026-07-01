#!/usr/bin/env python3
"""Agent-Memory CLI — manage the memory stack from the terminal.

Usage:
  agent-memory dashboard [-s] [-o] [-k] [-p PORT] [-h]
  agent-memory status
  agent-memory health
  agent-memory settings [get|set KEY VALUE]
  agent-memory help

Subcommands:
  dashboard   Start/stop/manage the web dashboard (port 7861)
  status      Show MCP server status (PID, uptime, health)
  health      Show full health check (same as memory_health tool)
  settings    Get/set configuration settings
  help        Show this message

Dashboard flags:
  -s, --status   Show dashboard status (running? port? uptime?)
  -o, --open     Open dashboard in browser
  -k, --kill     Stop the dashboard server
  -p, --port N   Port to use (default 7861)
  -h, --help     Show help
"""

import os
import sys
import webbrowser


def _parse_dashboard_args(args: list[str]) -> dict:
    """Parse -s -o -k -p N -h flags."""
    flags: dict = {
        "status": False,
        "open": False,
        "kill": False,
        "port": 7861,
        "help": False,
    }
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-s", "--status"):
            flags["status"] = True
        elif a in ("-o", "--open"):
            flags["open"] = True
        elif a in ("-k", "--kill"):
            flags["kill"] = True
        elif a in ("-p", "--port"):
            i += 1
            if i < len(args):
                try:
                    flags["port"] = int(args[i])
                except ValueError:
                    print(f"Invalid port: {args[i]}")
                    sys.exit(1)
        elif a in ("-h", "--help"):
            flags["help"] = True
        else:
            print(f"Unknown flag: {a}")
            flags["help"] = True
        i += 1
    return flags


def cmd_dashboard(args: list[str]) -> None:
    flags = _parse_dashboard_args(args)

    if flags["help"]:
        print(__doc__)
        return

    # Ensure we can import the dashboard module
    ov_path = os.path.dirname(os.path.abspath(__file__))
    if ov_path not in sys.path:
        sys.path.insert(0, ov_path)

    from ov_mcp.dashboard import dashboard_status, stop_dashboard
    from ov_mcp.dashboard.server import DEFAULT_PORT

    if flags["kill"]:
        result = stop_dashboard()
        print(
            "Dashboard stopped." if result["stopped"] else "Dashboard was not running."
        )
        return

    if flags["status"]:
        s = dashboard_status()
        status_str = "🟢 running" if s["running"] else "🔴 stopped"
        print(f"Dashboard: {status_str}")
        if s["running"]:
            print(f"  URL:    {s['url']}")
            print(f"  Uptime: {s['uptime']}")
            print(f"  Port:   {s['port']}")
        return

    # Start dashboard as background subprocess (survives CLI exit)
    port = flags["port"]
    s = dashboard_status()
    if s["running"]:
        print(f"Dashboard already running: {s['url']} (uptime: {s['uptime']})")
        if flags["open"]:
            import webbrowser

            webbrowser.open(s["url"])
        return

    import subprocess, time

    dash_script = os.path.join(ov_path, "ov_mcp", "dashboard", "run.py")
    proc = subprocess.Popen(
        [sys.executable, dash_script, str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.8)
    print(f"Dashboard started: http://localhost:{port}")
    print(f"PID: {proc.pid}")

    if flags["open"]:
        import webbrowser

        webbrowser.open(f"http://localhost:{port}")
        print("Opening in browser...")


def cmd_status() -> None:
    ov_path = os.path.dirname(os.path.abspath(__file__))
    if ov_path not in sys.path:
        sys.path.insert(0, ov_path)
    from ov_mcp.dashboard import dashboard_status as ds
    from ov_mcp.obs import health_check

    print("=== Agent-Memory Status ===")
    # Dashboard
    d = ds()
    print(f"Dashboard: {'🟢 running' if d['running'] else '🔴 stopped'}")
    if d["running"]:
        print(f"  URL: {d['url']} (uptime: {d['uptime']})")

    # Health
    try:
        h = health_check()
        print(f"\nDB: {h.get('status', '?')}")
        print(f"Schema: {h.get('schema_version', '?')}")
        if "llm" in h:
            llm = h["llm"]
            print(
                f"LLM: {llm.get('model', 'none')} ({llm.get('calls', 0)} calls, {llm.get('avg_latency_ms', 0)}ms avg)"
            )
        print(f"Counts: {h.get('counts', {})}")
    except Exception as e:
        print(f"Health check failed: {e}")


def cmd_health() -> None:
    ov_path = os.path.dirname(os.path.abspath(__file__))
    if ov_path not in sys.path:
        sys.path.insert(0, ov_path)
    from ov_mcp.obs import health_check
    import json

    try:
        h = health_check()
        print(json.dumps(h, indent=2, default=str))
    except Exception as e:
        print(json.dumps({"error": str(e)}))


def cmd_settings(args: list[str]) -> None:
    ov_path = os.path.dirname(os.path.abspath(__file__))
    if ov_path not in sys.path:
        sys.path.insert(0, ov_path)
    from ov_mcp.systems import settings as _s

    if not args:
        # Show all
        s = _s.get()
        for k, v in s.items():
            print(f"{k} = {v}")
        return

    sub = args[0]
    if sub == "get":
        key = args[1] if len(args) > 1 else None
        s = _s.get()
        if key:
            print(f"{key} = {s.get(key, 'NOT SET')}")
        else:
            for k, v in s.items():
                print(f"{k} = {v}")
    elif sub == "set":
        if len(args) < 3:
            print("Usage: agent-memory settings set KEY VALUE")
            return
        key, value = args[1], args[2]
        try:
            _s.set(key, value)
            print(f"{key} = {value} (saved)")
        except Exception as e:
            print(f"Error: {e}")
    else:
        print(f"Unknown settings subcommand: {sub}")


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    cmd = args[0]
    rest = args[1:]

    if cmd == "dashboard":
        cmd_dashboard(rest)
    elif cmd == "status":
        cmd_status()
    elif cmd == "health":
        cmd_health()
    elif cmd == "settings":
        cmd_settings(rest)
    elif cmd in ("help", "-h", "--help"):
        print(__doc__)
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
