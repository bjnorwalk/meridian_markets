"""
Phase 4 Automated Verification Suite (ROADMAP_SPEC.md Section 4.2):
- SQLite persistence across restart (datasets, experiments, alert rules)
- Alert evaluation determinism & idempotency (no duplicate events for same (rule_id, date))
- Webhook mock dispatch verification
- Markdown tear sheet completeness & section presence
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import pandas as pd

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from api_service import DatasetRegistry  # noqa: E402


class TestPhase4PersistenceAndAlerts(unittest.TestCase):
    def test_sqlite_persistence_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_regime.db")
            cache_dir = os.path.join(tmpdir, "cache")

            # Instance 1: upload CSV, save experiment, create alert rule
            reg1 = DatasetRegistry(db_path=db_path, cache_dir=cache_dir)
            dates = pd.date_range("2025-01-01", periods=50, freq="B")
            csv_txt = "Date,Close\n" + "\n".join(
                f"{d.strftime('%Y-%m-%d')},{100.0 + i * 0.8:.2f}" for i, d in enumerate(dates)
            )
            ds = reg1.register_csv("persist_asset.csv", csv_txt, display_name="PERSIST TEST")
            exp = reg1.storage.save_experiment("Baseline Run", {"mode": "hmm_3"}, {"sharpe": 1.12})
            rule = reg1.storage.create_alert_rule("Streak Alert", "sp500", "returns_3", "streak_gte", 1.0)

            # Instance 2: fresh registry pointing at same SQLite file (simulating full restart)
            reg2 = DatasetRegistry(db_path=db_path, cache_dir=cache_dir)
            ds_ids = {d["id"] for d in reg2.list_datasets()}
            self.assertIn(ds["id"], ds_ids)
            exps = reg2.storage.list_experiments()
            self.assertEqual(len(exps), 1)
            self.assertEqual(exps[0]["id"], exp["id"])
            self.assertEqual(exps[0]["name"], "Baseline Run")
            rules = reg2.storage.list_alert_rules()
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0]["id"], rule["id"])

    def test_alert_determinism_idempotency_and_webhook(self) -> None:
        orig_reg = api_service.REGISTRY
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                api_service.REGISTRY = DatasetRegistry(
                    db_path=os.path.join(tmpdir, "alerts.db"),
                    cache_dir=os.path.join(tmpdir, "cache"),
                )
                status, created = api_service.handle_create_alert(
                    {
                        "name": "Any Active Streak",
                        "dataset_id": "sp500",
                        "regime_mode": "returns_3",
                        "condition_type": "streak_gte",
                        "threshold_value": 1,
                        "webhook_url": "https://example.invalid/webhook",
                    }
                )
                self.assertEqual(status, 200)
                self.assertEqual(len(created["rules"]), 1)

                sent_webhooks = []

                def mock_sender(url, payload):
                    sent_webhooks.append((url, payload))

                # First evaluation triggers 1 event + 1 webhook
                st1, ev1 = api_service.handle_evaluate_alerts({}, webhook_sender=mock_sender)
                self.assertEqual(st1, 200)
                self.assertEqual(len(ev1["newly_triggered"]), 1)
                self.assertEqual(len(sent_webhooks), 1)

                # Repeat evaluation on same date is idempotent (0 new events, 0 duplicate webhooks)
                st2, ev2 = api_service.handle_evaluate_alerts({}, webhook_sender=mock_sender)
                self.assertEqual(st2, 200)
                self.assertEqual(len(ev2["newly_triggered"]), 0)
                self.assertEqual(len(sent_webhooks), 1)
                self.assertEqual(len(ev2["events"]), 1)
            finally:
                api_service.REGISTRY = orig_reg

    def test_markdown_tear_sheet_completeness(self) -> None:
        status, res = api_service.handle_report_markdown({"dataset": "sp500", "regime_mode": "returns_3"})
        self.assertEqual(status, 200)
        md = res["markdown"]
        for required_heading in (
            "## 1. Executive KPI Summary",
            "## 2. Regime Empirical Diagnostics",
            "## 3. Transition Matrix",
            "## 4. Chapman–Kolmogorov",
            "## 5. Monte Carlo Risk Profile",
            "## 6. Walk-Forward Backtest Scorecard",
        ):
            self.assertIn(required_heading, md)


if __name__ == "__main__":
    unittest.main()
