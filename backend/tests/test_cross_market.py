"""
Phase 2 Automated Verification Suite (ROADMAP_SPEC.md Section 2.2):
- Date inner-join alignment & <40 overlap rejection
- Regime-conditioned correlation matrix symmetry, 1.0 diagonal, [-1, 1] bounds
- Lead-lag synthetic 2-day lag recovery (MI peaks strictly at lag=2)
- Macro-conditioned multinomial logistic transition stochasticity across z in [-2, +3]
- DataFeed cache hit (0 outbound HTTP calls) & offline timeout resilience
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from cross_market import (  # noqa: E402
    align_datasets,
    compute_cross_market_analysis,
    compute_lead_lag_mi,
    compute_macro_conditioned_transitions,
    evaluate_macro_matrix,
)
from data_feeds import DataFeedError, MarketDataFeedManager, build_offline_companion_datasets  # noqa: E402
from model import load_price_csv  # noqa: E402


class TestPhase2CrossMarket(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sp_df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.companions = build_offline_companion_datasets(cls.sp_df)

    def test_date_alignment_and_min_overlap_guard(self) -> None:
        short_df = self.sp_df.iloc[:20].copy()
        with self.assertRaises(ValueError):
            align_datasets({"a": (self.sp_df, "A"), "b": (short_df, "B")}, min_overlap=40)

        merged, ids, _ = align_datasets(
            {"sp500": (self.sp_df, "SP500"), "tlt": self.companions["tlt_macro"]}, min_overlap=40
        )
        self.assertEqual(len(merged), len(self.sp_df))
        self.assertEqual(ids, ["sp500", "tlt"])

    def test_regime_conditioned_correlation_validity(self) -> None:
        ds_map = {
            "sp500": (self.sp_df, "SP500"),
            "qqq_macro": self.companions["qqq_macro"],
            "tlt_macro": self.companions["tlt_macro"],
            "gld_macro": self.companions["gld_macro"],
        }
        res = compute_cross_market_analysis(ds_map, reference_id="sp500", regime_mode="returns_3")
        json.dumps(res, allow_nan=False)

        for name, block in [("overall", {"matrix": res["overall_corr"]}), *res["regime_corrs"].items()]:
            M = np.asarray(block["matrix"], dtype=float)
            np.testing.assert_allclose(M, M.T, atol=1e-9, err_msg=f"Asymmetric corr in {name}")
            np.testing.assert_allclose(np.diag(M), np.ones(M.shape[0]), atol=1e-9)
            self.assertTrue(np.all((M >= -1.0) & (M <= 1.0)))

    def test_lead_lag_synthetic_recovery(self) -> None:
        rng = np.random.default_rng(99)
        states = ["Bear", "Sideways", "Bull"]
        driver = [states[i] for i in rng.integers(0, 3, size=800)]
        # Target copies driver with an exact 2-day lag
        target = ["Sideways", "Sideways"] + driver[:-2]
        stats = compute_lead_lag_mi(driver, target, states, states, lags=(1, 2, 3, 5))
        by_lag = {r["lag"]: r["mutual_info_bits"] for r in stats}
        self.assertGreater(by_lag[2], by_lag[1] + 0.5)
        self.assertGreater(by_lag[2], by_lag[3] + 0.5)
        self.assertGreater(by_lag[2], by_lag[5] + 0.5)

    def test_macro_conditioned_transitions_stochasticity(self) -> None:
        vix_df, vix_name = self.companions["vix_macro"]
        res = compute_macro_conditioned_transitions(
            self.sp_df, vix_df, ref_name="SP500", macro_name=vix_name, regime_mode="returns_3"
        )
        json.dumps(res, allow_nan=False)
        b0 = np.asarray(res["intercepts"], dtype=float)
        b1 = np.asarray(res["slopes"], dtype=float)
        for z in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
            P_z = evaluate_macro_matrix(b0, b1, z)
            np.testing.assert_allclose(P_z.sum(axis=1), np.ones(3), atol=1e-6)
            self.assertTrue(np.all((P_z > 0.0) & (P_z < 1.0)))

    def test_data_feed_cache_and_offline_resilience(self) -> None:
        calls = {"count": 0}
        dates = pd.date_range("2025-01-01", periods=60, freq="B")
        csv_body = "Date,Close\n" + "\n".join(
            f"{d.strftime('%Y-%m-%d')},{100.0 + i * 0.5:.2f}" for i, d in enumerate(dates)
        )

        def mock_ok(url: str, timeout: float) -> str:
            calls["count"] += 1
            return csv_body

        def mock_timeout(url: str, timeout: float) -> str:
            raise DataFeedError("Simulated network timeout", status_code=503)

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = MarketDataFeedManager(tmpdir, ttl_seconds=3600, http_getter=mock_ok)
            df1, meta1 = mgr.fetch_series("QQQ", source="stooq")
            self.assertEqual(calls["count"], 1)
            self.assertFalse(meta1["from_cache"])
            self.assertEqual(len(df1), 60)

            # Second fetch hits disk cache -> 0 outbound HTTP calls
            df2, meta2 = mgr.fetch_series("QQQ", source="stooq")
            self.assertEqual(calls["count"], 1)
            self.assertTrue(meta2["from_cache"])
            self.assertEqual(len(df2), 60)

            # Yahoo Finance chart JSON parsing + alias resolution + curated search
            yahoo_payload = json.dumps({
                "chart": {
                    "result": [{
                        "meta": {"symbol": "AAPL", "shortName": "Apple Inc."},
                        "timestamp": [1704153600 + i * 86400 for i in range(40)],
                        "indicators": {"adjclose": [{"adjclose": [150.0 + i * 0.8 for i in range(40)]}]},
                    }]
                }
            })
            mgr_y = MarketDataFeedManager(tmpdir, ttl_seconds=3600, http_getter=lambda u, t: yahoo_payload)
            df_y, meta_y = mgr_y.fetch_series("AAPL", source="auto")
            self.assertEqual(len(df_y), 40)
            self.assertEqual(meta_y["source"], "yahoo")
            self.assertIn("Apple", meta_y["name"])

            # Offline-safe curated ticker search works even when network getter fails
            mgr_off = MarketDataFeedManager(tmpdir, ttl_seconds=3600, http_getter=mock_timeout)
            matches = mgr_off.search_tickers("nvidia", limit=5)
            self.assertGreaterEqual(len(matches), 1)
            self.assertEqual(matches[0]["symbol"], "NVDA")

            # Offline failure returns clean DataFeedError with 503 status
            mgr_fail = MarketDataFeedManager(tmpdir, ttl_seconds=3600, http_getter=mock_timeout)
            with self.assertRaises(DataFeedError) as ctx:
                mgr_fail.fetch_series("NVDA", source="stooq")
            self.assertEqual(ctx.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
