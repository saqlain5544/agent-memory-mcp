#!/usr/bin/env python3
"""Standalone dashboard runner — run as a background process."""

import sys
import os

# Add parent to path
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from ov_mcp.dashboard.server import DashboardServer

port = int(sys.argv[1]) if len(sys.argv) > 1 else 7861
DashboardServer.start(port)
print(f"Dashboard running on port {port}")

# Keep alive
import signal

signal.pause()
