"""
Phase 3 Automated Verification Suite (ROADMAP_SPEC.md Section 3.2):
- Portfolio accounting exactness & leverage bounds
- Zero look-ahead truncation invariance for regime_risk_parity & regime_mean_variance
- Transaction cost monotonicity (0 -> 10 -> 25 bps)
- Shock Monte Carlo monotonicity (10d Bear shock < baseline P50)
- Robustness audit sensitivity grid (zero NaNs) & permutation p-value / DSR bounds
"""

from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from data_feeds import build_offline_companion_datasets  # noqa: E402
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402
from portfolio_backtest import run_portfolio_backtest, run_robustness_audit  # noqa: E402
from stress_test import run_shock_monte_carlo  # noqa: E402


class TestPhase3PortfolioAndRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sp_df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.companions = build_offline_companion_datasets(cls.sp_df)
        cls.ds_map = {
            "sp500": (cls.sp_df, "SP500"),
            "qqq_macro": cls.companions["qqq_macro"],
            "tlt_macro": cls.companions["tlt_macro"],
            "gld_macro": cls.companions["gld_macro"],
        }

    def test_portfolio_leverage_bounds_and_cost_monotonicity(self) -> None:
        vals = []
        for bps in (0.0, 10.0, 25.0):
            res = run_portfolio_backtest(
                self.ds_map,
                reference_id="sp500",
                regime_mode="returns_3",
                engine="regime_risk_parity",
                cost_bps=bps,
                max_leverage=1.0,
            )
            json.dumps(res, allow_nan=False)
            for row in res["series"]["weights"]:
                risky = row[:-1]
                cash = row[-1]
                self.assertLessEqual(sum(abs(x) for x in risky), 1.0 + 1e-3)
                self.assertAlmostEqual(sum(risky) + cash, 1.0, places=3)
            vals.append(res["metrics"]["strategy"]["final_value"])

        self.assertGreaterEqual(vals[0], vals[1])
        self.assertGreaterEqual(vals[1], vals[2])

    def test_portfolio_zero_lookahead_truncation_invariance(self) -> None:
        ds_short = {k: (df.iloc[:1500].reset_index(drop=True), name) for k, (df, name) in self.ds_map.items()}
        ds_long = {k: (df.iloc[:2000].reset_index(drop=True), name) for k, (df, name) in self.ds_map.items()}

        for eng in ("regime_risk_parity", "regime_mean_variance"):
            r_s = run_portfolio_backtest(
                ds_short,
                reference_id="sp500",
                regime_mode="volatility_4",
                engine=eng,
                refit_window=126,
                split_idx_override=1000,
                vol_target=0.12,
            )
            r_l = run_portfolio_backtest(
                ds_long,
                reference_id="sp500",
                regime_mode="volatility_4",
                engine=eng,
                refit_window=126,
                split_idx_override=1000,
                vol_target=0.12,
            )
            ms = dict(zip(r_s["series"]["dates"], r_s["series"]["strategy_equity"]))
            ml = dict(zip(r_l["series"]["dates"], r_l["series"]["strategy_equity"]))
            shared = sorted(set(ms.keys()) & set(ml.keys()))
            self.assertGreater(len(shared), 50)
            for d in shared:
                self.assertAlmostEqual(ms[d], ml[d], places=2, msg=f"Leakage in {eng} on {d}")

    def test_shock_monte_carlo_monotonicity(self) -> None:
        chain = build_chain_from_dataframe(self.sp_df, regime_mode="returns_3")
        res = run_shock_monte_carlo(chain, shock_state="Bear", shock_days=10, horizon=40, n_paths=500, seed=77)
        json.dumps(res, allow_nan=False)
        self.assertLess(res["shocked"]["summary"]["median_price"], res["baseline"]["summary"]["median_price"])
        self.assertLess(res["impact"]["median_return_delta"], 0.0)

    def test_robustness_audit_grid_and_bounds(self) -> None:
        res = run_robustness_audit(self.sp_df, regime_mode="returns_3", n_perm=200, seed=2026)
        json.dumps(res, allow_nan=False)
        self.assertEqual(len(res["sharpe_grid"]), 5)
        self.assertEqual(len(res["sharpe_grid"][0]), 4)
        self.assertGreaterEqual(res["permutation"]["p_value"], 0.0)
        self.assertLessEqual(res["permutation"]["p_value"], 1.0)
        self.assertGreaterEqual(res["dsr"]["value"], 0.0)
        self.assertLessEqual(res["dsr"]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
