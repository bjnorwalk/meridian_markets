"""
Automated verification tests for the Quantitative Markov Market Dashboard.
Covers data cleaning (holiday NaN fix), Markov stochastic properties,
all 3 regime modes, Monte Carlo simulation, walk-forward backtesting,
CSV upload, and live HTTP API + static serving.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402


class TestQuantitativeMarkovEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.csv_path = os.path.join(BACKEND_DIR, "data", "SP500.csv")
        cls.df = load_price_csv(cls.csv_path)

    def test_holiday_rows_cleaned_before_returns(self) -> None:
        # SP500.csv has 2610 rows with 95 blank holiday rows -> 2515 clean trading days
        self.assertEqual(len(self.df), 2515)
        self.assertFalse(self.df["value"].isna().any())
        self.assertTrue(self.df["observation_date"].is_monotonic_increasing)

        chain = build_chain_from_dataframe(self.df, regime_mode="returns_3", threshold=0.005)
        self.assertEqual(chain.metadata["num_observations"], 2514)
        self.assertEqual(len(chain.returns), 2514)
        self.assertEqual(len(chain.return_dates), 2514)
        self.assertFalse(np.isnan(chain.returns).any())

    def test_all_regime_modes_and_stochastic_properties(self) -> None:
        expected_sizes = {"returns_3": 3, "returns_5": 5, "volatility_4": 4}
        for mode, n_states in expected_sizes.items():
            chain = build_chain_from_dataframe(self.df, regime_mode=mode, threshold=0.005)
            self.assertEqual(len(chain.states), n_states)
            self.assertEqual(chain.transition_matrix.shape, (n_states, n_states))
            np.testing.assert_allclose(chain.transition_matrix.sum(axis=1), np.ones(n_states), atol=1e-6)

            pi = chain.stationary_distribution()
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
            np.testing.assert_allclose(pi @ chain.transition_matrix, pi, atol=1e-4)

            mfpt = chain.mean_first_passage_times()
            self.assertEqual(len(mfpt), n_states)
            for i in range(n_states):
                self.assertIsNotNone(mfpt[i][i])
                self.assertGreater(mfpt[i][i], 1.0)

            spectral = chain.spectral_metrics()
            self.assertGreaterEqual(spectral["spectral_gap"], 0.0)
            self.assertLessEqual(spectral["spectral_gap"], 1.0)
            self.assertGreaterEqual(spectral["mixing_steps_1pct"], 1)

    def test_monte_carlo_ordering_and_risk_metrics(self) -> None:
        chain = build_chain_from_dataframe(self.df, regime_mode="returns_3", threshold=0.005)
        mc = chain.run_monte_carlo(start_state="Bull", horizon=30, n_paths=400, seed=42)
        b = mc["bands"]
        for t in range(31):
            self.assertLessEqual(b["p5"][t], b["p10"][t])
            self.assertLessEqual(b["p10"][t], b["p25"][t])
            self.assertLessEqual(b["p25"][t], b["p50"][t])
            self.assertLessEqual(b["p50"][t], b["p75"][t])
            self.assertLessEqual(b["p75"][t], b["p90"][t])
            self.assertLessEqual(b["p90"][t], b["p95"][t])
        self.assertLessEqual(mc["summary"]["cvar_95"], mc["summary"]["var_95"] + 1e-9)
        self.assertGreaterEqual(mc["summary"]["prob_positive"], 0.0)
        self.assertLessEqual(mc["summary"]["prob_positive"], 1.0)

    def test_walk_forward_backtest_modes(self) -> None:
        chain = build_chain_from_dataframe(self.df, regime_mode="volatility_4")
        for strat_type in ("signal_map", "prob_weighted"):
            bt = chain.run_backtest(
                strategy_type=strat_type,
                train_ratio=0.6,
                cost_bps=5.0,
                cash_rate=0.04,
            )
            self.assertGreater(bt["config"]["oos_days"], 500)
            self.assertGreater(bt["metrics"]["strategy"]["final_value"], 0)
            self.assertGreater(bt["metrics"]["benchmark"]["final_value"], 0)
            self.assertEqual(len(bt["series"]["dates"]), len(bt["series"]["strategy_equity"]))

    def test_api_service_handlers_and_csv_upload(self) -> None:
        # Dashboard endpoint (5-state)
        status, dash = api_service.handle_dashboard({"regime_mode": "returns_5", "threshold": "0.006"})
        self.assertEqual(status, 200)
        self.assertEqual(len(dash["states"]), 5)
        self.assertEqual(len(dash["matrix"]), 5)
        self.assertIn("history", dash)
        self.assertIn("second_order", dash)

        # Predict endpoint
        status, pred = api_service.handle_predict({"state": "Bull", "steps": 8})
        self.assertEqual(status, 200)
        self.assertEqual(len(pred["simulation"]), 9)
        self.assertEqual(len(pred["trajectory"]["steps"]), 20)
        self.assertGreater(len(pred["recommendations"]), 0)

        # Monte Carlo endpoint
        status, mc = api_service.handle_montecarlo({"state": "Bear", "horizon": 20, "n_paths": 200, "seed": 7})
        self.assertEqual(status, 200)
        self.assertEqual(len(mc["days"]), 21)

        # Backtest endpoint
        status, bt = api_service.handle_backtest({"strategy_type": "signal_map", "train_ratio": 0.6})
        self.assertEqual(status, 200)
        self.assertIn("strategy", bt["metrics"])
        self.assertIn("benchmark", bt["metrics"])

        # Custom CSV upload with holiday gap
        dates = api_service.pd.date_range("2025-01-01", periods=80, freq="B")
        csv_rows = ["Date,Close"]
        p = 100.0
        for idx, d in enumerate(dates):
            if idx == 10:
                csv_rows.append(f"{d.strftime('%Y-%m-%d')},")  # simulate holiday NaN
            else:
                p *= 1.008 if idx % 3 != 0 else 0.991
                csv_rows.append(f"{d.strftime('%Y-%m-%d')},{p:.2f}")

        status, up = api_service.handle_upload({"filename": "sample_qqq.csv", "csv_text": "\n".join(csv_rows)})
        self.assertEqual(status, 200)
        self.assertEqual(up["dataset"]["rows"], 79)

        # Query dashboard on uploaded dataset
        ds_id = up["dataset"]["id"]
        status, custom_dash = api_service.handle_dashboard({"dataset": ds_id, "regime_mode": "returns_3"})
        self.assertEqual(status, 200)
        self.assertEqual(custom_dash["metadata"]["num_observations"], 78)

        # Static frontend assets exist on disk
        frontend_dir = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))
        for rel in ("index.html", "styles.css", "js/app.js", "js/api.js", "js/charts.js", "js/matrix.js", "js/stateGraph.js"):
            self.assertTrue(os.path.isfile(os.path.join(frontend_dir, rel)), f"Missing {rel}")


if __name__ == "__main__":
    unittest.main()
