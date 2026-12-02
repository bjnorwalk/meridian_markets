"""
check_alerts.py
---------------

Standalone CLI alert evaluator for scheduled post-close regime monitoring.
Evaluates all enabled SQLite alert rules and optionally POSTs JSON webhooks.
"""

from __future__ import annotations

import json
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402


def main() -> int:
    status, payload = api_service.handle_evaluate_alerts({})
    eod = api_service.run_scheduled_eod_briefings(dry_run=False)
    print(json.dumps({"alerts": payload, "eod_briefings": eod}, indent=2))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
