"""
Phase 8 Automated Verification Suite (LONG_TERM_ROADMAP.md Gates G-12 & G-13):
- G-12a: Stress-scaled market impact & larger trade sizes monotonically reduce net OOS return
- G-12b: FIFO / HIFO tax-lot ledger reconciles ending equity to $0.01
- G-13a: Paper-trading daily rebalance is strictly idempotent (0 duplicate orders on same date)
- G-13b: Max-drawdown circuit breaker automatically HALTs new risky orders & logs HALTED event
- Drift Monitor: OOS Brier score, calibration curve, and PSI bounds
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

from drift_monitor import compute_drift_diagnostics  # noqa: E402
from execution_sim import run_microstructure_backtest  # noqa: E402
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402
from paper_trader import PaperTradingEngine  # noqa: E402


class TestPhase8ExecutionPaperDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.chain = build_chain_from_dataframe(cls.df, regime_mode="returns_3")

    def test_gate_g12_microstructure_monotonicity_and_tax_lot_reconciliation(self) -> None:
        # Compare flat spread vs square-root market impact + large order size (small ADV)
        flat = run_microstructure_backtest(
            self.chain,
            initial_capital=100_000.0,
            use_market_impact=False,
            base_spread_bps=1.0,
            stress_spread_mult=1.0,
            tax_lot_method="fifo",
            apply_taxes=True,
        )
        stressed = run_microstructure_backtest(
            self.chain,
            initial_capital=100_000.0,
            adv_dollars=500_000.0,  # large participation -> higher market impact
            use_market_impact=True,
            base_spread_bps=4.0,
            stress_spread_mult=4.0,
            impact_kappa=0.5,
            tax_lot_method="hifo",
            apply_taxes=True,
        )
        json.dumps(flat, allow_nan=False)
        json.dumps(stressed, allow_nan=False)

        # Ledger reconciliation exact to $0.01
        self.assertLessEqual(flat["ledger"]["reconciled_residual"], 0.01)
        self.assertTrue(flat["ledger"]["ledger_balanced"])
        self.assertLessEqual(stressed["ledger"]["reconciled_residual"], 0.01)
        self.assertTrue(stressed["ledger"]["ledger_balanced"])

        # Impact monotonicity: higher slippage/impact produces strictly lower ending equity
        self.assertGreater(flat["ledger"]["trades"], 0)
        self.assertGreater(flat["ledger"]["ending_equity"], stressed["ledger"]["ending_equity"])

    def test_gate_g13_paper_trading_idempotency_and_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "paper.db")
            eng = PaperTradingEngine(db_path)
            pf = eng.create_portfolio("Desk Alpha", initial_cash=100_000.0, max_drawdown_limit=0.10)
            pid = pf["id"]

            # Day 1 rebalance buys ~80% equity
            r1 = eng.execute_rebalance(pid, "2026-05-10", "SP500", market_price=5000.0, target_weight=0.80, current_regime="Bull")
            self.assertTrue(r1["executed"])
            self.assertEqual(len(r1["portfolio"]["orders"]), 1)

            # Re-running same date is strictly idempotent -> 0 duplicate orders
            r1_dup = eng.execute_rebalance(pid, "2026-05-10", "SP500", market_price=5000.0, target_weight=0.80, current_regime="Bull")
            self.assertFalse(r1_dup["executed"])
            self.assertTrue(r1_dup["idempotent_skip"])
            self.assertEqual(len(r1_dup["portfolio"]["orders"]), 1)

            # Day 2 sharp 18% market crash breaches 10% max drawdown -> HALTED + event logged
            r2 = eng.execute_rebalance(pid, "2026-05-11", "SP500", market_price=4100.0, target_weight=0.90, current_regime="Bear")
            self.assertFalse(r2["executed"])
            self.assertTrue(r2["halted"])
            self.assertEqual(r2["portfolio"]["status"], "HALTED")
            halted_evts = [e for e in r2["portfolio"]["events"] if e["event_type"] == "HALTED"]
            self.assertEqual(len(halted_evts), 1)
            # No risky order created while HALTED
            self.assertEqual(len(r2["portfolio"]["orders"]), 1)

    def test_drift_monitor_brier_and_psi(self) -> None:
        drift = compute_drift_diagnostics(self.chain, recent_window=63)
        json.dumps(drift, allow_nan=False)
        self.assertIn(drift["status"], ("HEALTHY", "WATCH", "RECALIBRATE"))
        self.assertGreaterEqual(drift["brier_score"], 0.0)
        self.assertLessEqual(drift["brier_score"], 2.0)
        self.assertGreaterEqual(drift["return_psi"], 0.0)
        self.assertGreaterEqual(drift["vol_psi"], 0.0)
        self.assertGreater(len(drift["calibration"]), 0)


if __name__ == "__main__":
    unittest.main()
