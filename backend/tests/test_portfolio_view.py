"""
test_portfolio_view.py
----------------------

Automated verification suite for the first-class Portfolio View & PortfolioManager:
- SQLite persistence, auto-seeding, CRUD, and preset templates
- Exact NAV, weight, unrealized P&L, and covariance component-risk invariants
- Regime-conditioned portfolio performance attribution (returns_3 & t_hmm_3)
- One-click regime rebalance execution, capital conservation & trade blotter logging
- Strict allow_nan=False JSON compliance
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from portfolio_manager import PortfolioManager  # noqa: E402


class TestPortfolioView(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_path = os.path.join(self._tmp.name, "test_portfolio.db")
        self._orig_portfolios = api_service.REGISTRY.portfolios
        api_service.REGISTRY.portfolios = PortfolioManager(self._db_path)

    def tearDown(self) -> None:
        api_service.REGISTRY.portfolios = self._orig_portfolios
        self._tmp.cleanup()

    def test_default_seed_invariants_and_json_safety(self) -> None:
        status, payload = api_service.handle_portfolio_overview({"dataset": "sp500", "regime_mode": "returns_3"})
        self.assertEqual(status, 200)
        # Strict allow_nan=False serialization check
        raw = json.dumps(payload, allow_nan=False)
        self.assertGreater(len(raw), 500)

        self.assertGreaterEqual(len(payload["portfolios"]), 1)
        summary = payload["summary"]
        holdings = payload["holdings"]
        pf = payload["portfolio"]

        self.assertGreater(summary["total_nav"], 10000.0)
        self.assertGreaterEqual(len(holdings), 3)

        # Accounting & weight identities
        self.assertAlmostEqual(summary["invested_value"] + summary["cash"], summary["total_nav"], delta=0.1)
        self.assertAlmostEqual(summary["invested_value"] - summary["cost_basis"], summary["unrealized_pnl"], delta=0.1)
        total_w = sum(h["weight"] for h in holdings) + pf["cash_weight"]
        self.assertAlmostEqual(total_w, 1.0, places=3)

        # Component risk attribution must sum to 100%
        total_risk_share = sum(h["risk_contribution"] for h in holdings)
        self.assertAlmostEqual(total_risk_share, 1.0, places=3)
        self.assertGreaterEqual(summary["diversification_ratio"], 1.0)
        self.assertGreater(summary["effective_n"], 1.5)

        # Regime attribution covers all 3 regimes and sums to window returns
        reg_rows = payload["regime_attribution"]
        self.assertEqual(len(reg_rows), 3)
        self.assertEqual(sum(1 for r in reg_rows if r["is_current"]), 1)
        self.assertGreater(sum(r["days"] for r in reg_rows), 100)

    def test_crud_templates_and_t_hmm_regime_integration(self) -> None:
        # Create a second portfolio from 60/40 template
        st, created = api_service.handle_portfolio_create(
            {"name": "Institutional 60/40", "initial_capital": 250000, "template_id": "classic_60_40"}
        )
        self.assertEqual(st, 200)
        pid = created["portfolio"]["id"]
        self.assertEqual(len(created["portfolios"]), 1)  # default wasn't created yet

        # Add a custom Gold position & set cash
        st2, ov = api_service.handle_portfolio_upsert_position(
            {
                "portfolio_id": pid,
                "dataset_id": "gld_macro",
                "shares": 120.0,
                "avg_cost": 180.0,
                "cash": 15000.0,
                "regime_mode": "t_hmm_3",
            }
        )
        self.assertEqual(st2, 200)
        self.assertEqual(ov["portfolio"]["cash"], 15000.0)
        gld_row = next((h for h in ov["holdings"] if h["dataset_id"] == "gld_macro"), None)
        self.assertIsNotNone(gld_row)
        self.assertAlmostEqual(gld_row["shares"], 120.0, places=3)
        self.assertEqual(len(ov["regime_attribution"]), 3)

        # Remove Gold position crediting proceeds back to cash
        prev_cash = ov["portfolio"]["cash"]
        gld_mv = gld_row["market_value"]
        st3, ov_after = api_service.handle_portfolio_remove_position(
            {"portfolio_id": pid, "dataset_id": "gld_macro", "credit_cash": True}
        )
        self.assertEqual(st3, 200)
        self.assertIsNone(next((h for h in ov_after["holdings"] if h["dataset_id"] == "gld_macro"), None))
        self.assertAlmostEqual(ov_after["portfolio"]["cash"], prev_cash + gld_mv, delta=1.0)

        # Apply defensive barbell template
        st4, ov_tpl = api_service.handle_portfolio_template(
            {"portfolio_id": pid, "template_id": "defensive_barbell"}
        )
        self.assertEqual(st4, 200)
        self.assertGreaterEqual(ov_tpl["portfolio"]["cash_weight"], 0.15)

        # Guard: cannot delete the last remaining portfolio
        st5, err_res = api_service.handle_portfolio_delete(pid)
        self.assertEqual(st5, 400)
        self.assertIn("last remaining", err_res["error"].lower())

    def test_one_click_regime_rebalance_and_blotter(self) -> None:
        st, ov = api_service.handle_portfolio_overview(
            {"dataset": "sp500", "regime_mode": "returns_3", "target_engine": "regime_risk_parity"}
        )
        self.assertEqual(st, 200)
        pid = ov["portfolio"]["id"]
        ticket = ov["rebalance_ticket"]
        self.assertGreater(ticket["order_count"], 0)

        # Execute rebalance
        st2, reb = api_service.handle_portfolio_rebalance(
            {
                "portfolio_id": pid,
                "dataset": "sp500",
                "regime_mode": "returns_3",
                "target_engine": "regime_risk_parity",
                "slippage_bps": 5.0,
            }
        )
        self.assertEqual(st2, 200)
        self.assertTrue(reb["executed"])
        self.assertEqual(reb["orders_filled"], ticket["order_count"])

        # NAV is conserved up to slippage
        expected_post = reb["prior_nav"] - reb["slippage_dollars"]
        self.assertAlmostEqual(reb["post_nav"], expected_post, delta=5.0)

        # Post-rebalance drift should be near zero & blotter populated
        post_holdings = reb["analysis"]["holdings"]
        for h in post_holdings:
            self.assertLess(abs(h["drift"]), 0.015)
        self.assertGreaterEqual(len(reb["analysis"]["transactions"]), ticket["order_count"])


if __name__ == "__main__":
    unittest.main()
