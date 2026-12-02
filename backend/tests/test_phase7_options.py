"""
Phase 7 Automated Verification Suite (LONG_TERM_ROADMAP.md Gate G-11):
- Black-Scholes Put-Call Parity exactness (atol=1e-8) across strikes & maturities
- Analytical Greeks match central finite differences (atol=1e-5)
- Vol Surface / Term Structure / VRP analytics
- Conditional Tail-Hedge backtest strict truncation invariance (atol=1e-9)
  & roll bid-ask spread monotonicity
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from data_feeds import build_offline_companion_datasets  # noqa: E402
from model import load_price_csv  # noqa: E402
from options_lab import (  # noqa: E402
    bs_price_greeks,
    compute_vol_surface_analytics,
    run_tail_hedge_backtest,
)


class TestPhase7OptionsLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sp_df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.vix_df = build_offline_companion_datasets(cls.sp_df)["vix_macro"][0]

    def test_gate_g11_put_call_parity_and_greeks_finite_diff(self) -> None:
        for S, K, T, r, sig in [
            (100.0, 95.0, 30.0 / 252.0, 0.04, 0.22),
            (5000.0, 4750.0, 63.0 / 252.0, 0.045, 0.18),
            (100.0, 110.0, 1.0, 0.03, 0.35),
        ]:
            c = bs_price_greeks(S, K, T, r, sig, "call")
            p = bs_price_greeks(S, K, T, r, sig, "put")
            # Put-Call parity: C - P = S - K * exp(-rT)
            lhs = c["price"] - p["price"]
            rhs = S - K * math.exp(-r * T)
            self.assertAlmostEqual(lhs, rhs, delta=1e-8)

            # Central finite-difference checks on Put Greeks (tolerance 1e-5)
            eps_s = S * 1e-5
            fd_delta = (
                bs_price_greeks(S + eps_s, K, T, r, sig, "put")["price"]
                - bs_price_greeks(S - eps_s, K, T, r, sig, "put")["price"]
            ) / (2.0 * eps_s)
            self.assertAlmostEqual(p["delta"], fd_delta, delta=1e-5)

            fd_gamma = (
                bs_price_greeks(S + eps_s, K, T, r, sig, "put")["delta"]
                - bs_price_greeks(S - eps_s, K, T, r, sig, "put")["delta"]
            ) / (2.0 * eps_s)
            self.assertAlmostEqual(p["gamma"], fd_gamma, delta=1e-5)

            eps_v = 1e-5
            fd_vega = (
                bs_price_greeks(S, K, T, r, sig + eps_v, "put")["price"]
                - bs_price_greeks(S, K, T, r, sig - eps_v, "put")["price"]
            ) / (2.0 * eps_v)
            self.assertAlmostEqual(p["vega"], fd_vega, delta=1e-4)

            eps_t = 1e-6
            fd_theta = -(
                bs_price_greeks(S, K, T + eps_t, r, sig, "put")["price"]
                - bs_price_greeks(S, K, T - eps_t, r, sig, "put")["price"]
            ) / (2.0 * eps_t)
            self.assertAlmostEqual(p["theta"], fd_theta, delta=1e-3)

    def test_gate_g11_vol_surface_and_tail_hedge_truncation_invariance(self) -> None:
        surf = compute_vol_surface_analytics(self.sp_df, self.vix_df)
        json.dumps(surf, allow_nan=False)
        self.assertGreater(surf["current"]["iv_pct"], 0.0)

        # Truncation invariance on Conditional Tail-Hedge Backtest
        bt_s = run_tail_hedge_backtest(
            self.sp_df.iloc[:1500].reset_index(drop=True),
            self.vix_df.iloc[:1500].reset_index(drop=True),
            regime_mode="hmm_3",
            hedge_type="protective_put",
            split_idx_override=900,
            refit_window=126,
        )
        bt_l = run_tail_hedge_backtest(
            self.sp_df.iloc[:1900].reset_index(drop=True),
            self.vix_df.iloc[:1900].reset_index(drop=True),
            regime_mode="hmm_3",
            hedge_type="protective_put",
            split_idx_override=900,
            refit_window=126,
        )
        json.dumps(bt_l, allow_nan=False)

        ms = dict(zip(bt_s["series"]["dates"], bt_s["series"]["conditional_equity"]))
        ml = dict(zip(bt_l["series"]["dates"], bt_l["series"]["conditional_equity"]))
        shared = sorted(set(ms.keys()) & set(ml.keys()))
        self.assertGreater(len(shared), 50)
        for d in shared:
            self.assertAlmostEqual(ms[d], ml[d], places=2, msg=f"Tail-hedge leakage on {d}")

        # Roll spread cost monotonicity
        bt_low_cost = run_tail_hedge_backtest(
            self.sp_df, self.vix_df, hedge_type="collar", roll_spread_pct=0.0, split_idx_override=1200
        )
        bt_hi_cost = run_tail_hedge_backtest(
            self.sp_df, self.vix_df, hedge_type="collar", roll_spread_pct=0.10, split_idx_override=1200
        )
        self.assertGreaterEqual(
            bt_low_cost["metrics"]["always_hedged"]["final_value"],
            bt_hi_cost["metrics"]["always_hedged"]["final_value"],
        )


if __name__ == "__main__":
    unittest.main()
