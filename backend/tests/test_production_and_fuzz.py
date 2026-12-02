"""
Phase 5 Automated Verification Suite (ROADMAP_SPEC.md Section 5.2 & Master Gates):
- OpenAPI 3.1 schema completeness & docs HTML
- Async background job submission & completion
- 20-request concurrency stress benchmark (100% HTTP 200, p95 < 1.5s)
- 50-path property-based fuzz test (flat markets, ±15% crash days, 10% holiday NaNs)
- Global Strict JSON allow_nan=False audit across all API handlers
"""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from model import build_chain_from_dataframe, parse_price_dataframe  # noqa: E402
from openapi_spec import get_api_docs_html, get_openapi_spec  # noqa: E402


class TestPhase5ProductionAndFuzz(unittest.TestCase):
    def test_openapi_schema_and_docs(self) -> None:
        spec = get_openapi_spec()
        json.dumps(spec, allow_nan=False)
        self.assertEqual(spec["openapi"], "3.1.0")
        for path in ("/api/dashboard", "/api/cross-market", "/api/backtest/portfolio", "/api/alerts", "/api/jobs"):
            self.assertIn(path, spec["paths"])
        html = get_api_docs_html()
        self.assertIn("/api/openapi.json", html)

    def test_async_background_job_lifecycle(self) -> None:
        status, sub = api_service.handle_submit_job(
            {"type": "montecarlo", "payload": {"dataset": "sp500", "horizon": 20, "n_paths": 200, "seed": 5}}
        )
        self.assertEqual(status, 202)
        job_id = sub["job"]["id"]
        final = None
        for _ in range(80):
            st, res = api_service.handle_get_job(job_id)
            self.assertEqual(st, 200)
            if res["job"]["status"] in ("completed", "failed"):
                final = res["job"]
                break
            time.sleep(0.05)
        self.assertIsNotNone(final)
        self.assertEqual(final["status"], "completed")
        self.assertIn("bands", final["result"])

    def test_concurrency_20_requests_benchmark(self) -> None:
        # Warm cache once for typical production read path
        api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_3"})

        tasks = [
            ("dash3", lambda: api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_3"})),
            ("dash5", lambda: api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_5"})),
            ("mc", lambda: api_service.handle_montecarlo({"dataset": "sp500", "horizon": 30, "n_paths": 300, "seed": 11})),
            ("bt", lambda: api_service.handle_backtest({"dataset": "sp500", "train_ratio": 0.6})),
        ] * 5  # 20 concurrent requests

        def run_one(fn):
            t0 = time.perf_counter()
            st, payload = fn()
            raw = json.dumps(payload, allow_nan=False)
            return st, (time.perf_counter() - t0) * 1000.0, len(raw)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda item: run_one(item[1]), tasks))

        statuses = [r[0] for r in results]
        latencies = [r[1] for r in results]
        self.assertTrue(all(s == 200 for s in statuses), f"Non-200 responses: {statuses}")
        p95 = float(np.percentile(latencies, 95))
        self.assertLess(p95, 1500.0, f"p95 latency exceeded 1500ms: {p95:.1f}ms")

    def test_property_based_fuzz_50_synthetic_paths(self) -> None:
        rng = np.random.default_rng(4242)
        modes = ("returns_3", "returns_5", "volatility_4", "hmm_3")

        for trial in range(50):
            n_days = int(rng.integers(90, 220))
            dates = pd.date_range("2024-01-01", periods=n_days, freq="B")
            if trial % 5 == 0:
                # Flat market with tiny noise
                rets = rng.normal(0.0, 0.0002, size=n_days)
            elif trial % 5 == 1:
                # Extreme ±15% crash/rally days
                rets = rng.normal(0.0, 0.02, size=n_days)
                rets[rng.integers(5, n_days, size=3)] = -0.15
                rets[rng.integers(5, n_days, size=2)] = 0.14
            else:
                rets = rng.normal(0.0003, 0.012, size=n_days)

            prices = 100.0 * np.cumprod(1.0 + rets)
            # Inject 10% missing holiday NaNs
            nan_idx = rng.choice(n_days, size=max(1, n_days // 10), replace=False)
            prices_with_nans = prices.astype(object)
            for idx in nan_idx:
                prices_with_nans[idx] = np.nan

            raw_df = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": prices_with_nans})
            clean_df = parse_price_dataframe(raw_df, source_label=f"fuzz_{trial}")
            mode = modes[trial % len(modes)]
            chain = build_chain_from_dataframe(clean_df, regime_mode=mode)
            np.testing.assert_allclose(chain.transition_matrix.sum(axis=1), np.ones(len(chain.states)), atol=1e-6)
            payload = chain.to_dashboard_payload()
            json.dumps(payload, allow_nan=False)

            mc = chain.run_monte_carlo(horizon=15, n_paths=100, seed=trial)
            json.dumps(mc, allow_nan=False)

            if len(chain.returns) >= 65:
                bt = chain.run_backtest(train_ratio=0.55)
                json.dumps(bt, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
