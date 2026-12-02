"""
test_phase11_12_dual_surface.py
-------------------------------

Automated verification suite for Gates G-17, G-18, and G-19:
- G-17: User Auth (register/login/401/logout) & strict per-user portfolio/watchlist isolation
- G-18: Persistent Watchlist CRUD, 52W Ticker Context & SlidingWindowRateLimiter
- G-19: Portfolio Health Score, Historical Crash Test, Markov DCA Planner & Brokerage CSV Importer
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
from investor_insights import parse_brokerage_holdings_csv  # noqa: E402
from market_context import MarketContextManager  # noqa: E402
from portfolio_manager import PortfolioManager  # noqa: E402
from server import SlidingWindowRateLimiter  # noqa: E402
from user_auth import UserAuthManager  # noqa: E402


class TestPhase11And12DualSurface(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_path = os.path.join(self._tmp.name, "test_v8.db")
        self._orig_users = api_service.REGISTRY.users
        self._orig_ctx = api_service.REGISTRY.context
        self._orig_pf = api_service.REGISTRY.portfolios
        api_service.REGISTRY.users = UserAuthManager(self._db_path)
        api_service.REGISTRY.context = MarketContextManager(self._db_path)
        api_service.REGISTRY.portfolios = PortfolioManager(self._db_path)

    def tearDown(self) -> None:
        api_service.REGISTRY.users = self._orig_users
        api_service.REGISTRY.context = self._orig_ctx
        api_service.REGISTRY.portfolios = self._orig_pf
        self._tmp.cleanup()

    def test_gate_g17_auth_lifecycle_and_workspace_isolation(self) -> None:
        st_a, reg_a = api_service.handle_auth_register(
            {"email": "alice@example.com", "password": "secret123", "display_name": "Alice"}
        )
        self.assertEqual(st_a, 200)
        ws_a = reg_a["user"]["workspace_id"]
        tok_a = reg_a["session_token"]

        st_b, reg_b = api_service.handle_auth_register(
            {"email": "bob@example.com", "password": "password456", "display_name": "Bob"}
        )
        self.assertEqual(st_b, 200)
        ws_b = reg_b["user"]["workspace_id"]
        self.assertNotEqual(ws_a, ws_b)

        # Wrong password -> HTTP 401
        st_bad, _ = api_service.handle_auth_login({"email": "alice@example.com", "password": "wrong"})
        self.assertEqual(st_bad, 401)

        # Valid login & session resolution
        st_ok, login_a = api_service.handle_auth_login({"email": "alice@example.com", "password": "secret123"})
        self.assertEqual(st_ok, 200)
        st_me, me = api_service.handle_auth_me(login_a["session_token"])
        self.assertEqual(st_me, 200)
        self.assertTrue(me["authenticated"])
        self.assertEqual(me["user"]["email"], "alice@example.com")

        # Workspace isolation: Alice updates cash to $55,555; Bob's workspace unaffected
        api_service.handle_portfolio_upsert_position({"cash": 55555.0}, workspace_id=ws_a)
        _, ov_a = api_service.handle_portfolio_overview({}, workspace_id=ws_a)
        _, ov_b = api_service.handle_portfolio_overview({}, workspace_id=ws_b)
        self.assertAlmostEqual(ov_a["portfolio"]["cash"], 55555.0, delta=0.1)
        self.assertNotAlmostEqual(ov_b["portfolio"]["cash"], 55555.0, delta=10.0)

        # Logout invalidates session
        api_service.handle_auth_logout(tok_a)
        _, me_after = api_service.handle_auth_me(tok_a)
        self.assertFalse(me_after["authenticated"])

    def test_gate_g18_watchlist_context_and_rate_limiter(self) -> None:
        st, wl = api_service.handle_watchlist_get(workspace_id="ws_test", allow_network=False)
        self.assertEqual(st, 200)
        json.dumps(wl, allow_nan=False)
        self.assertGreaterEqual(len(wl["watchlist"]), 4)

        st2, wl2 = api_service.handle_watchlist_add(
            {"symbol": "MSFT", "label": "Microsoft", "allow_network": False}, workspace_id="ws_test"
        )
        self.assertEqual(st2, 200)
        self.assertTrue(any(r["symbol"] == "MSFT" for r in wl2["watchlist"]))

        st3, wl3 = api_service.handle_watchlist_remove("MSFT", workspace_id="ws_test", allow_network=False)
        self.assertEqual(st3, 200)
        self.assertFalse(any(r["symbol"] == "MSFT" for r in wl3["watchlist"]))

        # Ticker context & simple pulse offline-safe JSON check
        st_ctx, ctx = api_service.handle_ticker_context({"dataset": "sp500", "allow_network": "false"})
        self.assertEqual(st_ctx, 200)
        json.dumps(ctx, allow_nan=False)
        self.assertGreater(ctx["high_52w"], ctx["low_52w"])
        self.assertIn(ctx["risk_tier"], ("Calm", "Moderate", "High", "Extreme"))

        st_p, pulse = api_service.handle_simple_pulse({"dataset": "sp500", "allow_network": "false"})
        self.assertEqual(st_p, 200)
        json.dumps(pulse, allow_nan=False)
        self.assertIn(pulse["weather"]["weather"], ("Clear Skies", "Partly Cloudy", "Storm Watch"))

        # Rate limiter burst guard
        rl = SlidingWindowRateLimiter(max_requests=3, window_seconds=60.0)
        self.assertEqual(rl.allow("ip1")[0], True)
        self.assertEqual(rl.allow("ip1")[0], True)
        self.assertEqual(rl.allow("ip1")[0], True)
        self.assertEqual(rl.allow("ip1"), (False, 0))
        self.assertEqual(rl.allow("ip2")[0], True)

    def test_gate_g19_health_crash_test_dca_and_broker_csv(self) -> None:
        st_ov, ov = api_service.handle_portfolio_overview({"dataset": "sp500"})
        self.assertEqual(st_ov, 200)
        health = ov["health"]
        self.assertGreaterEqual(health["score"], 0.0)
        self.assertLessEqual(health["score"], 100.0)
        self.assertEqual(len(health["checks"]), 5)

        # Crash test
        st_cr, cr = api_service.handle_portfolio_crash_test({"dataset": "sp500"})
        self.assertEqual(st_cr, 200)
        json.dumps(cr, allow_nan=False)
        self.assertEqual(len(cr["scenarios"]), 5)
        for sc in cr["scenarios"]:
            self.assertLess(sc["portfolio_pct"], 0.1)

        # Markov DCA wealth goal planner
        st_dca, dca = api_service.handle_portfolio_dca_plan(
            {"dataset": "sp500", "initial_capital": 50000, "monthly_contribution": 1000, "years": 15, "target_goal": 400000}
        )
        self.assertEqual(st_dca, 200)
        json.dumps(dca, allow_nan=False)
        ser = dca["series"]
        self.assertEqual(len(ser["years"]), 16)
        for p10, p50, p90 in zip(ser["p10"], ser["p50"], ser["p90"]):
            self.assertLessEqual(p10, p50 + 1e-6)
            self.assertLessEqual(p50, p90 + 1e-6)
        self.assertGreaterEqual(dca["summary"]["prob_hit_goal"], 0.0)
        self.assertLessEqual(dca["summary"]["prob_hit_goal"], 1.0)
        # Positive compounding sanity check: median terminal must exceed total cash contributed over 15 years
        self.assertGreater(dca["summary"]["median_terminal"], dca["summary"]["total_contributed"])

        # Brokerage CSV parser & importer (offline-safe using built-in/companion symbols)
        sample_csv = (
            "Ticker,Quantity,Average Cost\n"
            "SPY,12,$520.50\n"
            "TLT,45,$98.00\n"
            "GLD,20,$210.25\n"
            "SPAXX,5000,$1.00\n"
        )
        parsed = parse_brokerage_holdings_csv(sample_csv)
        self.assertEqual([r["symbol"] for r in parsed], ["SPY", "TLT", "GLD"])
        st_imp, imp = api_service.handle_portfolio_import_csv({"csv_text": sample_csv, "allow_fetch": False})
        self.assertEqual(st_imp, 200)
        self.assertEqual(imp["imported_count"], 3)

    def test_data_integrity_alpaca_parser_1d_return_and_real_vix3m(self) -> None:
        from data_feeds import _parse_alpaca_bars_json, get_provider_status
        from options_lab import compute_vol_surface_analytics

        # 1. Alpaca v2 stock bars parser
        alpaca_json = json.dumps({
            "bars": [{"t": f"2026-01-{(i % 28) + 1:02d}T05:00:00Z" if i < 28 else f"2026-02-{(i - 27):02d}T05:00:00Z", "c": 100.0 + i * 1.2} for i in range(45)]
        })
        df_a = _parse_alpaca_bars_json(alpaca_json, "SPY")
        self.assertEqual(len(df_a), 45)
        self.assertAlmostEqual(float(df_a["value"].iloc[-1]), 100.0 + 44 * 1.2, places=3)

        # 2. True 1D return fix: chartPreviousClose (1mo ago = 50.0) must NOT override closes[-2] (99.0 -> 100.0 = +1.01%)
        mock_yahoo_1mo = json.dumps({
            "chart": {
                "result": [{
                    "meta": {"regularMarketPrice": 100.0, "chartPreviousClose": 50.0, "fiftyTwoWeekHigh": 120.0, "fiftyTwoWeekLow": 40.0},
                    "indicators": {"quote": [{"close": [50.0, 60.0, 80.0, 99.0, 100.0]}]},
                }]
            }
        })
        ctx_mgr = MarketContextManager(self._db_path, http_getter=lambda u, t: mock_yahoo_1mo)
        q = ctx_mgr._fetch_fast_yahoo_quote("BTC-USD", "Bitcoin")
        self.assertIsNotNone(q)
        self.assertAlmostEqual(q["day_change_pct"], (100.0 / 99.0) - 1.0, places=4)

        # 3. Real VIX3M term structure wiring
        sp_df, _ = api_service.REGISTRY.get_dataset_df("sp500")
        vix_df, _ = api_service.REGISTRY.get_dataset_df("vix_macro")
        vix3m_df = vix_df.copy()
        vix3m_df["value"] = vix3m_df["value"] + 2.5
        surf = compute_vol_surface_analytics(sp_df, vix_df, vix3m_df)
        self.assertEqual(surf["current"]["vix3m_source"], "live_vix3m")

        # 4. Data provenance status endpoint
        st_ds, ds_status = api_service.handle_data_status()
        self.assertEqual(st_ds, 200)
        json.dumps(ds_status, allow_nan=False)
        self.assertIn("alpaca_data", get_provider_status())


if __name__ == "__main__":
    unittest.main()
