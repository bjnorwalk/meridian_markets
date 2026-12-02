"""
simple_server.py
----------------

Backward-compatible entry point delegating to the unified server in server.py.
"""

from __future__ import annotations

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from server import run  # noqa: E402


if __name__ == "__main__":
    run()
