"""
test_phase13_accounting_xray_tlh.py
-----------------------------------
Verification tests for Phase 13 (v11.0) Gate G-21:
- Exact TWR cash-flow neutrality and benchmark precision (< 1e-6)
- Exact XIRR Newton-Raphson + bisection solver (|NPV| < 1e-6)
- ETF & single-stock Overlap X-Ray duplication & sector normalization (sum == 1.0)
- Tax-Loss Harvesting scanner, 30-day IRS wash-sale guard, and workspace-isolated API roundtrip
"""

from __future__ import annotations

import json
import os
import sys
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service
from portfolio_accounting import (
    compute_overlap_xray,
    compute_twr_from_series,
    scan_tax_loss_harvesting,
    solve_xirr,
)


class TestPhase13AccountingXrayAndTlh(unittest.TestCase):
    def test_gate_g21_twr_cashflow_neutrality_and_benchmark_precision(self) -> None:
        dates = ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
        # Pure market returns: +2%, -1%, +3%, +1%
        rets = [0.02, -0.01, 0.03, 0.01]
        pure_vals = [100000.0]
        for r in rets:
            pure_vals.append(pure_vals[-1] * (1.0 + r))

        twr_pure = compute_twr_from_series(dates, pure_vals)
        expected_cum = pure_vals[-1] / pure_vals[0] - 1.0
        self.assertLess(abs(twr_pure["twr_cumulative"] - expected_cum), 1e-6)

        # Inject a massive +$50,000 external deposit at close on 2025-01-03;
        # TWR must remain completely invariant to external cash flows.
        cf_map = {"2025-01-03": 50000.0}
        vals_with_cf = [100000.0]
        for i, r in enumerate(rets, start=1):
            next_v = vals_with_cf[-1] * (1.0 + r) + cf_map.get(dates[i], 0.0)
            vals_with_cf.append(next_v)

        twr_cf = compute_twr_from_series(dates, vals_with_cf, external_cashflows=cf_map)
        self.assertLess(abs(twr_cf["twr_cumulative"] - expected_cum), 1e-6)

    def test_gate_g21_xirr_npv_residual_and_known_solutions(self) -> None:
        # 1. Exact 1-year 12.00% return
        rate1, resid1 = solve_xirr([("2025-01-01", -10000.0), ("2026-01-01", 11200.0)])
        self.assertIsNotNone(rate1)
        self.assertLess(abs(rate1 - 0.12), 1e-6)
        self.assertLess(abs(resid1), 1e-6)

        # 2. Multi-flow irregular dates (initial buy + deposit + dividend + withdrawal + ending NAV)
        flows = [
            ("2024-01-15", -50000.0),
            ("2024-06-10", -15000.0),
            ("2024-09-20", 650.0),
            ("2025-02-01", 5000.0),
            ("2025-07-15", 72400.0),
        ]
        rate2, resid2 = solve_xirr(flows)
        self.assertIsNotNone(rate2)
        self.assertLess(abs(resid2), 1e-6)
        self.assertGreater(rate2, 0.05)

        # 3. Severe drawdown scenario (-60% loss) exercises negative-rate convergence
        rate3, resid3 = solve_xirr([("2025-01-01", -20000.0), ("2026-01-01", 8000.0)])
        self.assertIsNotNone(rate3)
        self.assertLess(abs(rate3 - (-0.60)), 1e-6)
        self.assertLess(abs(resid3), 1e-6)

    def test_gate_g21_overlap_xray_duplication_and_sector_sum(self) -> None:
        holdings = [
            {"dataset_id": "sp500", "name": "S&P 500 Index", "weight": 0.30, "asset_class": "US Equities"},
            {"dataset_id": "qqq_macro", "name": "Nasdaq-100 ETF (QQQ)", "weight": 0.25, "asset_class": "Growth Equities"},
            {"dataset_id": "aapl", "name": "Apple Inc.", "weight": 0.15, "asset_class": "Equities"},
            {"dataset_id": "tlt_macro", "name": "20Y Treasury ETF (TLT)", "weight": 0.20, "asset_class": "Fixed Income"},
        ]
        xray = compute_overlap_xray(holdings, cash_weight=0.10)

        # Look-through sector weights must sum strictly to 1.000 (+/- 0.001)
        sec_sum = sum(s["weight"] for s in xray["sector_breakdown"])
        self.assertAlmostEqual(sec_sum, 1.0, places=3)

        # Apple must appear as a 3-source duplicate with exact combined weight
        aapl = next((x for x in xray["top_lookthrough_stocks"] if x["symbol"] == "AAPL"), None)
        self.assertIsNotNone(aapl)
        self.assertEqual(aapl["source_count"], 3)
        self.assertTrue(aapl["is_duplicated"])
        expected_aapl = 0.30 * 0.071 + 0.25 * 0.091 + 0.15
        self.assertAlmostEqual(aapl["effective_weight"], expected_aapl, places=4)

        # Pairwise SPY x QQQ overlap must be flagged
        pairs = [p["pair"] for p in xray["pairwise_overlaps"]]
        self.assertTrue(any("SPY" in p and "QQQ" in p for p in pairs))
        self.assertGreater(xray["overlap_score"], 20)

    def test_gate_g21_tlh_wash_sale_and_api_roundtrip(self) -> None:
        holdings = [
            {"dataset_id": "tlt_macro", "name": "20Y Treasury ETF", "market_value": 9000.0, "cost_basis": 14000.0, "unrealized_pnl": -5000.0, "unrealized_pct": -0.357},
            {"dataset_id": "gld_macro", "name": "Gold ETF", "market_value": 12000.0, "cost_basis": 15000.0, "unrealized_pnl": -3000.0, "unrealized_pct": -0.20},
            {"dataset_id": "sp500", "name": "S&P 500", "market_value": 25000.0, "cost_basis": 18000.0, "unrealized_pnl": 7000.0, "unrealized_pct": 0.388},
        ]
        txns = [
            {"side": "BUY", "dataset_id": "tlt_macro", "trade_date": "2026-11-20", "notional": 1000.0},
            {"side": "BUY", "dataset_id": "gld_macro", "trade_date": "2024-06-01", "notional": 15000.0},
        ]
        tlh = scan_tax_loss_harvesting(holdings, txns, as_of_date="2026-12-01", short_term_rate=0.24, long_term_rate=0.15)

        # Profitable SP500 must NOT appear in harvest candidates
        syms = [c["symbol"] for c in tlh["candidates"]]
        self.assertNotIn("SPY", syms)
        self.assertIn("TLT", syms)
        self.assertIn("GLD", syms)

        tlt_c = next(c for c in tlh["candidates"] if c["symbol"] == "TLT")
        gld_c = next(c for c in tlh["candidates"] if c["symbol"] == "GLD")
        self.assertTrue(tlt_c["wash_sale_risk"])
        self.assertEqual(tlt_c["status"], "WASH_SALE_RISK")
        self.assertEqual(tlt_c["clear_date"], "2026-12-21")
        self.assertFalse(gld_c["wash_sale_risk"])
        self.assertEqual(gld_c["status"], "CLEAR_TO_HARVEST")
        self.assertEqual(gld_c["tax_term"], "Long-Term")
        self.assertAlmostEqual(gld_c["estimated_tax_savings"], 450.0, places=2)
        # Immediate savings should count only non-wash-sale-blocked candidates
        self.assertAlmostEqual(tlh["estimated_tax_savings"], 450.0, places=2)

        # Full API roundtrip + workspace isolation check
        ws_a = "test_p13_ws_a"
        ws_b = "test_p13_ws_b"
        st_add, res_add = api_service.handle_portfolio_add_transaction(
            {"side": "DEPOSIT", "trade_date": "2025-06-01", "amount": 5000.0, "note": "G21 deposit"},
            workspace_id=ws_a,
        )
        self.assertEqual(st_add, 200)
        tx_id = int(res_add["transaction"]["id"])
        pid_a = int(res_add["portfolio"]["id"])
        # Strictly JSON-safe (no NaN/Inf)
        json.dumps(res_add, allow_nan=False)
        self.assertLess(res_add["twr_xirr"]["xirr_npv_residual"], 1e-6)

        # Workspace B cannot delete Workspace A's transaction
        st_unauth, _ = api_service.handle_portfolio_delete_transaction(
            {"portfolio_id": pid_a, "transaction_id": tx_id},
            workspace_id=ws_b,
        )
        self.assertIn(st_unauth, (400, 404))

        # Workspace A deletes cleanly
        st_del, res_del = api_service.handle_portfolio_delete_transaction(
            {"portfolio_id": pid_a, "transaction_id": tx_id},
            workspace_id=ws_a,
        )
        self.assertEqual(st_del, 200)
        self.assertTrue(res_del["deleted"])

    def test_blank_portfolio_and_symbol_add_delete_flow(self) -> None:
        ws = "test_easy_holdings_ws"
        st_c, created = api_service.handle_portfolio_create(
            {"name": "Blank Test Desk", "initial_capital": 25000.0, "template_id": "empty"},
            workspace_id=ws,
        )
        self.assertEqual(st_c, 200)
        pid = int(created["portfolio"]["id"])
        self.assertEqual(len(created["portfolio"]["positions"]), 0)
        self.assertAlmostEqual(created["portfolio"]["cash"], 25000.0, places=2)

        # Add by symbol alias ("QQQ" -> resolves cleanly without needing dataset_id)
        st_add, ov_add = api_service.handle_portfolio_upsert_position(
            {"portfolio_id": pid, "symbol": "QQQ", "shares": 10.0, "allow_fetch": False},
            workspace_id=ws,
        )
        self.assertEqual(st_add, 200)
        self.assertEqual(len(ov_add["holdings"]), 1)
        added_ds = ov_add["holdings"][0]["dataset_id"]

        # Delete without crediting cash leaves cash intact at $25,000
        st_rm, ov_rm = api_service.handle_portfolio_remove_position(
            {"portfolio_id": pid, "dataset_id": added_ds, "credit_cash": False},
            workspace_id=ws,
        )
        self.assertEqual(st_rm, 200)
        self.assertEqual(len(ov_rm["holdings"]), 0)
        self.assertAlmostEqual(ov_rm["summary"]["cash"], 25000.0, places=2)


if __name__ == "__main__":
    unittest.main()
