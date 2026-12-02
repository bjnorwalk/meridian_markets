"""
test_v12_5_realtime_providers.py
--------------------------------
Comprehensive deterministic tests for v12.5 Real-Time Data & Provider Expansion Pack:
- Alpaca env var aliases (ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY) & SIP->IEX fallback
- SharedQuoteCache TTL deduplication & multi-provider waterfall (Alpaca, Finnhub, Coinbase, Yahoo)
- Finnhub Market Intelligence (profile, metrics, upcoming earnings, news)
- FRED Macro Regime Pack (T10Y2Y, BAMLH0A0HYM2, DGS10, DTWEXBGS + stress score)
- Real Corporate Dividend & Split Auto-Sync idempotency into Phase 13 ledger
- End-to-end API handlers + strict allow_nan=False JSON validation
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from data_feeds import (  # noqa: E402
    DataFeedError,
    MarketDataFeedManager,
    _alpaca_credentials,
    get_provider_status,
    resolve_feed_url,
)
from paper_trader import AlpacaPaperBroker, create_default_broker  # noqa: E402
from portfolio_manager import PortfolioManager  # noqa: E402
from realtime_providers import RealtimeMarketHub, SharedQuoteCache  # noqa: E402


class TestV125RealtimeProviders(unittest.TestCase):
    def test_alpaca_railway_env_aliases_and_sip_delay(self) -> None:
        env = {
            "ALPACA_API_KEY_ID": "PK_TEST_123",
            "ALPACA_API_SECRET_KEY": "SK_TEST_456",
            "ALPACA_PAPER_LIVE": "1",
            "ALPACA_API_BASE_URL": "https://paper-api.alpaca.markets/v2",
            "ALPACA_DATA_FEED": "sip",
            "ALPACA_END_DELAY_MINUTES": "16",
            "FRED_API_KEY": "FRED_KEY_TEST",
            "FINNHUB_API_KEY": "FH_KEY_TEST",
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(_alpaca_credentials(), ("PK_TEST_123", "SK_TEST_456"))
            status = get_provider_status()
            self.assertEqual(status["alpaca_data"], "connected")
            self.assertEqual(status["alpaca_paper_broker"], "live_paper")
            self.assertEqual(status["fred_api"], "connected")
            self.assertEqual(status["finnhub_api"], "connected")

            broker = create_default_broker()
            self.assertIsInstance(broker, AlpacaPaperBroker)
            self.assertEqual(broker.base_url, "https://paper-api.alpaca.markets")

            src, url = resolve_feed_url("NVDA", source="auto")
            self.assertEqual(src, "alpaca")
            self.assertIn("feed=sip", url)
            self.assertIn("&end=", url)

            # Verify automatic SIP -> IEX fallback on 403
            calls = []
            bars_json = json.dumps({
                "bars": [
                    {"t": f"2026-01-{d:02d}T05:00:00Z", "c": 100.0 + d}
                    for d in range(1, 26)
                ]
            })

            def mock_http(u: str, timeout: float = 10.0) -> str:
                calls.append(u)
                if "feed=sip" in u:
                    raise DataFeedError("Alpaca HTTP 403", status_code=503)
                return bars_json

            with tempfile.TemporaryDirectory() as tmp:
                feeds = MarketDataFeedManager(tmp, http_getter=mock_http)
                df, meta = feeds.fetch_series("NVDA", source="alpaca", force_refresh=True)
                self.assertEqual(len(df), 25)
                self.assertEqual(meta["source"], "alpaca")
                self.assertTrue(any("feed=sip" in c for c in calls))
                self.assertTrue(any("feed=iex" in c for c in calls))

    def test_live_quote_waterfall_and_shared_cache(self) -> None:
        http_calls = []

        def mock_http(url: str, timeout: float = 8.0) -> str:
            http_calls.append(url)
            if "data.alpaca.markets/v2/stocks/snapshots" in url:
                return json.dumps({
                    "NVDA": {
                        "latestTrade": {"p": 142.50},
                        "prevDailyBar": {"c": 139.00},
                        "dailyBar": {"h": 143.20, "l": 138.80, "v": 42000000},
                    }
                })
            if "finnhub.io/api/v1/quote" in url and "symbol=AAPL" in url:
                return json.dumps({"c": 235.40, "pc": 233.10, "d": 2.30, "dp": 0.9867, "h": 236.0, "l": 232.5})
            if "api.coinbase.com/v2/prices/BTC-USD/spot" in url:
                return json.dumps({"data": {"base": "BTC", "currency": "USD", "amount": "96420.50"}})
            if "finance.yahoo.com/v8/finance/chart" in url:
                return json.dumps({
                    "chart": {
                        "result": [{
                            "meta": {"regularMarketPrice": 6050.25, "previousClose": 6010.00},
                            "indicators": {"quote": [{"close": [6010.0, 6050.25]}]},
                        }]
                    }
                })
            raise RuntimeError(f"Unexpected URL {url}")

        env = {
            "ALPACA_API_KEY_ID": "PK_TEST",
            "ALPACA_API_SECRET_KEY": "SK_TEST",
            "FINNHUB_API_KEY": "FH_TEST",
            "REGIME_OFFLINE_MODE": "0",
        }
        with patch.dict(os.environ, env, clear=False), tempfile.TemporaryDirectory() as tmp:
            feeds = MarketDataFeedManager(tmp, http_getter=mock_http)
            hub = RealtimeMarketHub(feeds, http_getter=mock_http, cache=SharedQuoteCache())

            res1 = hub.get_live_quotes(["NVDA", "AAPL", "BTC-USD", "^GSPC"])
            by_sym = {q["symbol"]: q for q in res1["quotes"]}
            self.assertEqual(by_sym["NVDA"]["source"], "alpaca:iex")
            self.assertAlmostEqual(by_sym["NVDA"]["price"], 142.50, places=2)
            self.assertEqual(by_sym["AAPL"]["source"], "finnhub")
            self.assertAlmostEqual(by_sym["AAPL"]["price"], 235.40, places=2)
            self.assertEqual(by_sym["BTC-USD"]["source"], "coinbase")
            self.assertAlmostEqual(by_sym["BTC-USD"]["price"], 96420.50, places=2)
            self.assertEqual(by_sym["^GSPC"]["source"], "yahoo")
            self.assertAlmostEqual(by_sym["^GSPC"]["price"], 6050.25, places=2)

            calls_after_first = len(http_calls)
            res2 = hub.get_live_quotes(["NVDA", "AAPL", "BTC-USD", "^GSPC"])
            # Second batch hits shared TTL cache with zero extra network calls
            self.assertEqual(len(http_calls), calls_after_first)
            self.assertGreaterEqual(res2["cache_stats"]["hits"], 4)
            json.dumps(res2, allow_nan=False)

    def test_finnhub_intelligence_and_fred_macro_pack(self) -> None:
        def mock_http(url: str, timeout: float = 8.0) -> str:
            if "/stock/profile2" in url:
                return json.dumps({
                    "name": "NVIDIA Corp",
                    "ticker": "NVDA",
                    "exchange": "NASDAQ",
                    "finnhubIndustry": "Semiconductors",
                    "marketCapitalization": 3450000.0,
                    "country": "US",
                })
            if "/stock/metric" in url:
                return json.dumps({
                    "metric": {
                        "peTTM": 48.2,
                        "beta": 1.65,
                        "dividendYieldIndicatedAnnual": 0.03,
                        "epsTTM": 2.95,
                        "revenueGrowthTTMYoy": 94.0,
                        "roeTTM": 115.2,
                        "52WeekHigh": 152.89,
                        "52WeekLow": 75.60,
                    }
                })
            if "/calendar/earnings" in url:
                return json.dumps({
                    "earningsCalendar": [
                        {"date": "2027-02-26", "quarter": 4, "year": 2027, "epsEstimate": 0.85, "revenueEstimate": 38500000000, "hour": "amc"}
                    ]
                })
            if "/company-news" in url:
                return json.dumps([
                    {"headline": "NVIDIA announces next-gen Blackwell ramp", "source": "Reuters", "url": "https://example.com/nvda", "datetime": 1796180000, "summary": "Strong datacenter demand."}
                ])
            if "api.stlouisfed.org/fred/series/observations" in url:
                val_map = {"T10Y2Y": -0.25, "BAMLH0A0HYM2": 5.85, "DGS10": 4.60, "DTWEXBGS": 124.5}
                base_val = 1.0
                for sid, v in val_map.items():
                    if f"series_id={sid}" in url:
                        base_val = v
                        break
                obs = [{"date": f"2026-11-{d:02d}", "value": f"{base_val + (d - 25) * 0.002:.3f}"} for d in range(1, 26)]
                return json.dumps({"observations": obs})
            raise RuntimeError(f"Unexpected URL {url}")

        env = {"FINNHUB_API_KEY": "FH_TEST", "FRED_API_KEY": "FRED_TEST", "REGIME_OFFLINE_MODE": "0"}
        with patch.dict(os.environ, env, clear=False), tempfile.TemporaryDirectory() as tmp:
            feeds = MarketDataFeedManager(tmp, http_getter=mock_http)
            hub = RealtimeMarketHub(feeds, http_getter=mock_http)

            intel = hub.get_symbol_intelligence("NVDA", allow_network=True, force_refresh=True)
            self.assertEqual(intel["provider"], "finnhub")
            self.assertEqual(intel["profile"]["industry"], "Semiconductors")
            self.assertAlmostEqual(intel["metrics"]["pe_ttm"], 48.2, places=1)
            self.assertEqual(intel["upcoming_earnings"]["date"], "2027-02-26")
            self.assertEqual(intel["upcoming_earnings"]["session"], "After Close")
            self.assertEqual(len(intel["news"]), 1)
            self.assertEqual(intel["news"][0]["link"], "https://example.com/nvda")
            json.dumps(intel, allow_nan=False)

            macro = hub.get_fred_macro_snapshot(force_refresh=True, allow_network=True)
            self.assertTrue(macro["available"])
            self.assertTrue(macro["fred_api_connected"])
            self.assertEqual(len(macro["indicators"]), 4)
            by_k = {i["key"]: i for i in macro["indicators"]}
            self.assertEqual(by_k["yield_curve_10y2y"]["status"], "Inverted")
            self.assertEqual(by_k["hy_credit_oas"]["status"], "Stressed")
            self.assertGreaterEqual(macro["stress_score"], 65)
            self.assertEqual(macro["backdrop"], "Credit / Curve Stress")
            json.dumps(macro, allow_nan=False)

    def test_dividend_auto_sync_idempotency(self) -> None:
        yahoo_events = json.dumps({
            "chart": {
                "result": [{
                    "events": {
                        "dividends": {
                            "1785000000": {"amount": 0.68, "date": 1785000000},
                            "1793000000": {"amount": 0.72, "date": 1793000000},
                        },
                        "splits": {
                            "1790000000": {"numerator": 2, "denominator": 1, "splitRatio": "2:1", "date": 1790000000},
                        },
                    }
                }]
            }
        })

        def mock_http(url: str, timeout: float = 8.0) -> str:
            return yahoo_events

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "div_test.db")
            pm = PortfolioManager(db_path)
            pf = pm.create_portfolio(name="Div Test", initial_capital=50000.0, template_id=None, workspace_id="ws_div")
            pm.upsert_position(
                portfolio_id=pf["id"],
                dataset_id="qqq_macro",
                shares=100.0,
                avg_cost=450.0,
                trade_date="2026-01-05",
                dataset_name="Nasdaq-100 ETF (QQQ)",
                workspace_id="ws_div",
            )

            feeds = MarketDataFeedManager(tmp, http_getter=mock_http)
            hub = RealtimeMarketHub(feeds, http_getter=mock_http)

            with patch.dict(os.environ, {"REGIME_OFFLINE_MODE": "0"}, clear=False):
                first = hub.sync_portfolio_dividends(pm, pf["id"], workspace_id="ws_div", allow_network=True, lookback_days=730)
                self.assertEqual(first["synced_count"], 2)
                self.assertEqual(first["skipped_duplicates"], 0)
                self.assertAlmostEqual(first["total_dividend_cash"], 140.0, places=2)
                self.assertEqual(len(first["splits_detected"]), 1)

                # Re-running sync must be 100% idempotent
                second = hub.sync_portfolio_dividends(pm, pf["id"], workspace_id="ws_div", allow_network=True, lookback_days=730)
                self.assertEqual(second["synced_count"], 0)
                self.assertEqual(second["skipped_duplicates"], 2)
                self.assertAlmostEqual(second["total_dividend_cash"], 0.0, places=2)

                # Confirm DIVIDEND rows exist in portfolio_transactions
                txns = pm.list_transactions(pf["id"], workspace_id="ws_div")
                div_txns = [t for t in txns if t["side"] == "DIVIDEND"]
                self.assertEqual(len(div_txns), 2)

    def test_api_handlers_offline_strict_json(self) -> None:
        st1, d1 = api_service.handle_live_quotes({"symbols": "SP500,QQQ", "allow_network": "false"})
        self.assertEqual(st1, 200)
        self.assertGreaterEqual(len(d1["quotes"]), 2)
        json.dumps(d1, allow_nan=False)

        st2, d2 = api_service.handle_market_intelligence({"dataset": "sp500", "allow_network": "false"})
        self.assertEqual(st2, 200)
        self.assertIn("metrics", d2)
        json.dumps(d2, allow_nan=False)

        st3, d3 = api_service.handle_fred_macro({"allow_network": "false"})
        self.assertEqual(st3, 200)
        self.assertIn("stress_score", d3)
        json.dumps(d3, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
