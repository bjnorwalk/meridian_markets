"""
test_v13_5_groq_copilot_and_pg.py
---------------------------------
Unit tests for v13.5 Groq-Powered Streaming Regime Copilot & Railway Postgres Env Hardening:
- Tool planner coverage for FRED macro, Finnhub intelligence, user portfolio, and guided surface
- Mocked Groq sync & SSE streaming with verified run_id citations and strict allow_nan=False JSON
- Automatic deterministic fallback when Groq API errors or GROQ_API_KEY is absent
- Railway Postgres env aliases (DATABASE_PRIVATE_URL, PGHOST/PGUSER/PGDATABASE) & NumPy scalar sanitization
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from copilot import (  # noqa: E402
    plan_copilot_tools,
    run_grounded_copilot,
    stream_grounded_copilot,
)
from db_adapter import _sanitize_pg_params, resolve_database_target  # noqa: E402


class TestV135GroqCopilotAndPg(unittest.TestCase):
    def test_planner_selects_fred_intel_and_user_portfolio(self) -> None:
        p1 = [name for name, _ in plan_copilot_tools("Explain today's yield curve macro and my portfolio health + XIRR", {"dataset": "sp500"})]
        self.assertIn("dashboard", p1)
        self.assertIn("fred_macro", p1)
        self.assertIn("user_portfolio", p1)

        p2 = [name for name, _ in plan_copilot_tools("Check P/E valuation and upcoming earnings", {"dataset": "sp500"})]
        self.assertIn("market_intel", p2)

        p3 = [name for name, _ in plan_copilot_tools("How does the market look?", {"dataset": "sp500", "surface": "guided"})]
        self.assertIn("fred_macro", p3)
        self.assertIn("user_portfolio", p3)

    def test_groq_sync_and_fallback_preserve_verified_citations(self) -> None:
        runner = api_service._build_copilot_tool_runner(workspace_id="default")

        # 1) Mock successful Groq completion
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_123", "REGIME_OFFLINE_MODE": "0"}, clear=False):
            with patch("copilot._call_groq_sync", return_value=("Synthesized Groq Brief referencing verified metrics.", "llama-3.3-70b-versatile")):
                res = run_grounded_copilot(
                    "Summarize my portfolio health and current regime",
                    {"dataset": "sp500", "allow_network": False, "surface": "pro"},
                    tool_runner=runner,
                )
        self.assertEqual(res["llm_provider"], "groq")
        self.assertEqual(res["llm_model"], "llama-3.3-70b-versatile")
        self.assertTrue(res["grounded"])
        self.assertIn("Synthesized Groq Brief", res["answer"])
        self.assertGreaterEqual(len(res["citations"]), 4)
        json.dumps(res, allow_nan=False)

        # 2) Mock Groq failure -> graceful deterministic_fallback
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_123", "REGIME_OFFLINE_MODE": "0"}, clear=False):
            with patch("copilot._call_groq_sync", side_effect=RuntimeError("Groq HTTP 429")):
                res_fb = run_grounded_copilot(
                    "Summarize my portfolio health",
                    {"dataset": "sp500", "allow_network": False, "surface": "guided"},
                    tool_runner=runner,
                )
        self.assertEqual(res_fb["llm_provider"], "deterministic_fallback")
        self.assertIn("Regime Telemetry", res_fb["answer"])
        self.assertTrue(res_fb["grounded"])
        json.dumps(res_fb, allow_nan=False)

    def test_groq_sse_streaming_events_order_and_reconstruction(self) -> None:
        runner = api_service._build_copilot_tool_runner(workspace_id="default")

        def fake_streamer(messages, api_key, model):
            # Verify system prompt enforces strict grounding
            self.assertIn("STRICT GROUNDING RULES", messages[0]["content"])
            yield ("Market regime is ", "llama-3.3-70b-versatile")
            yield ("calm and constructive.", "llama-3.3-70b-versatile")

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test_123", "REGIME_OFFLINE_MODE": "0"}, clear=False):
            events = list(
                stream_grounded_copilot(
                    "How is my portfolio health?",
                    {"dataset": "sp500", "allow_network": False, "surface": "guided"},
                    tool_runner=runner,
                    groq_streamer=fake_streamer,
                )
            )
        names = [e[0] for e in events]
        self.assertEqual(names[0], "meta")
        self.assertEqual(names[-1], "done")
        self.assertEqual(names.count("delta"), 2)
        self.assertEqual(events[-1][1]["answer"], "Market regime is calm and constructive.")
        self.assertEqual(events[-1][1]["llm_provider"], "groq")
        for _, payload in events:
            json.dumps(payload, allow_nan=False)

    def test_railway_postgres_env_aliases_and_numpy_param_sanitization(self) -> None:
        with patch.dict(os.environ, {"DATABASE_PRIVATE_URL": "postgres://pg:pw@internal:5432/db"}, clear=True):
            self.assertEqual(resolve_database_target(), "postgresql://pg:pw@internal:5432/db")

        with patch.dict(
            os.environ,
            {"PGHOST": "pg.internal", "PGPORT": "5432", "PGUSER": "postgres", "PGPASSWORD": "pw", "PGDATABASE": "railway"},
            clear=True,
        ):
            self.assertEqual(resolve_database_target(), "postgresql://postgres:pw@pg.internal:5432/railway")

        clean = _sanitize_pg_params([np.float64(42.5), np.int64(10), np.bool_(True), "NVDA"])
        self.assertIs(type(clean[0]), float)
        self.assertIs(type(clean[1]), int)
        self.assertIs(type(clean[2]), bool)
        self.assertEqual(clean[3], "NVDA")


if __name__ == "__main__":
    unittest.main()
