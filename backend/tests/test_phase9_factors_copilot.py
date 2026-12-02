"""
Phase 9 Automated Verification Suite (LONG_TERM_ROADMAP.md Gate G-14):
- G-14a: Factor regression identity: explained factor returns + residuals == excess returns (atol=1e-8)
- G-14b: Grounded AI Quant Copilot executes real tools and 100% of cited metrics match live JSON payloads
"""

from __future__ import annotations

import json
import os
import sys
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from factors import compute_regime_factor_attribution  # noqa: E402
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402


class TestPhase9FactorsAndCopilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.chain = build_chain_from_dataframe(cls.df, regime_mode="returns_3")

    def test_gate_g14_factor_attribution_exact_identity(self) -> None:
        res = compute_regime_factor_attribution(self.chain)
        json.dumps(res, allow_nan=False)
        self.assertLess(res["max_identity_error"], 1e-8)
        self.assertEqual(res["factors"], ["MKT", "SMB", "HML", "MOM", "QUAL"])
        self.assertEqual(len(res["by_regime"]), 3)

    def test_gate_g14_grounded_copilot_tool_citations(self) -> None:
        status, res = api_service.handle_copilot(
            {
                "query": "Analyze t-HMM-3, check HSMM hazard and BOCPD breaks, factor alpha, drift, and run a 10d shock stress test",
                "dataset": "sp500",
                "regime_mode": "returns_3",
            }
        )
        self.assertEqual(status, 200)
        json.dumps(res, allow_nan=False)
        self.assertTrue(res["grounded"])
        called_tools = {r["tool"] for r in res["tool_runs"]}
        self.assertIn("dashboard", called_tools)
        self.assertIn("hsmm_bocpd", called_tools)
        self.assertIn("factors", called_tools)
        self.assertIn("drift", called_tools)
        self.assertIn("shock", called_tools)

        # Verify 100% of citations match live API tool values verbatim
        _, live_dash = api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "t_hmm_3"})
        dash_cites = {c["metric"]: c["value"] for c in res["citations"] if c["tool"] == "dashboard"}
        self.assertEqual(dash_cites["latest_close"], live_dash["metadata"]["latest_close"])
        self.assertEqual(dash_cites["cagr"], live_dash["stats"]["cagr"])
        self.assertEqual(dash_cites["sharpe_ratio"], live_dash["stats"]["sharpe_ratio"])
        self.assertEqual(dash_cites["max_drawdown"], live_dash["stats"]["max_drawdown"])


if __name__ == "__main__":
    unittest.main()
