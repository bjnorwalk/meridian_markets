"""
Phase 1 Automated Verification Suite (ROADMAP_SPEC.md Section 1.2):
- EM log-likelihood monotonicity & convergence
- Probability simplex & entropy bounds
- Strictly causal HMM filtering truncation invariance (atol=1e-9)
- Walk-forward backtest truncation invariance across HMM & volatility modes
- Canonical state ordering determinism
- Bootstrap 95% CI validity & sample-size width shrinkage
- Chapman-Kolmogorov synthetic 1st-order recovery
- Strict JSON allow_nan=False & cold latency budget
"""

from __future__ import annotations

import json
import os
import sys
import time
import unittest

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from hmm import fit_gaussian_hmm  # noqa: E402
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402
from stats_diagnostics import bootstrap_transition_cis, chapman_kolmogorov_tests  # noqa: E402


class TestPhase1HMMAndStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))

    def test_hmm_em_monotonicity_simplex_and_determinism(self) -> None:
        for mode, k in (("hmm_3", 3), ("hmm_4", 4)):
            t0 = time.perf_counter()
            c1 = build_chain_from_dataframe(self.df, regime_mode=mode)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 2500.0, f"{mode} exceeded 2500ms budget: {elapsed_ms:.1f}ms")

            hmm = c1.hmm_result
            self.assertIsNotNone(hmm)
            assert hmm is not None

            # EM monotonicity
            for idx in range(1, len(hmm.ll_history)):
                self.assertGreaterEqual(
                    hmm.ll_history[idx],
                    hmm.ll_history[idx - 1] - 1e-6,
                    f"EM log-likelihood decreased at iter {idx}: {hmm.ll_history[idx - 1]} -> {hmm.ll_history[idx]}",
                )
            self.assertLessEqual(hmm.n_iter, 100)

            # Simplex & entropy bounds
            np.testing.assert_allclose(hmm.filtered_probs.sum(axis=1), np.ones(len(c1.returns)), atol=1e-6)
            np.testing.assert_allclose(hmm.smoothed_probs.sum(axis=1), np.ones(len(c1.returns)), atol=1e-6)
            self.assertTrue(np.all((hmm.entropy >= 0.0) & (hmm.entropy <= 1.0)))
            np.testing.assert_allclose(c1.transition_matrix.sum(axis=1), np.ones(k), atol=1e-6)

            # Determinism across repeated runs
            c2 = build_chain_from_dataframe(self.df, regime_mode=mode)
            np.testing.assert_allclose(c1.transition_matrix, c2.transition_matrix, atol=1e-6)
            self.assertEqual(c1.state_sequence, c2.state_sequence)

            # Strict JSON serialization (no NaN / Inf)
            payload = c1.to_dashboard_payload()
            raw_json = json.dumps(payload, allow_nan=False)
            self.assertIn("bootstrap_ci", raw_json)
            self.assertIn("chapman_kolmogorov", raw_json)
            self.assertIn("rolling_persistence", raw_json)

    def test_causal_filtering_truncation_invariance(self) -> None:
        c_full = build_chain_from_dataframe(self.df, regime_mode="hmm_3")
        hmm = c_full.hmm_result
        assert hmm is not None

        raw_obs = np.column_stack([c_full.returns, np.log(np.maximum(c_full.rolling_vol, 1e-4))])
        f_1500, h_1500, _ = hmm.filter_raw(raw_obs[:1500])
        f_2000, h_2000, _ = hmm.filter_raw(raw_obs[:2000])
        np.testing.assert_allclose(f_1500, f_2000[:1500], atol=1e-9)
        np.testing.assert_allclose(h_1500, h_2000[:1500], atol=1e-9)

    def test_walk_forward_backtest_truncation_invariance(self) -> None:
        df_short = self.df.iloc[:1500].reset_index(drop=True)
        df_long = self.df.iloc[:2000].reset_index(drop=True)

        for mode in ("returns_3", "volatility_4", "hmm_3"):
            c_short = build_chain_from_dataframe(df_short, regime_mode=mode)
            c_long = build_chain_from_dataframe(df_long, regime_mode=mode)
            bt_short = c_short.run_backtest(
                strategy_type="signal_map",
                refit_window=126,
                split_idx_override=1000,
            )
            bt_long = c_long.run_backtest(
                strategy_type="signal_map",
                refit_window=126,
                split_idx_override=1000,
            )
            # Compare exact OOS start equity points over shared dates
            # Build date->equity map to ignore downsampling stride differences
            map_s = dict(zip(bt_short["series"]["dates"], bt_short["series"]["strategy_equity"]))
            map_l = dict(zip(bt_long["series"]["dates"], bt_long["series"]["strategy_equity"]))
            shared = sorted(set(map_s.keys()) & set(map_l.keys()))
            self.assertGreater(len(shared), 50)
            for d in shared:
                self.assertAlmostEqual(map_s[d], map_l[d], places=2, msg=f"Leakage detected in {mode} on {d}")

    def test_bootstrap_ci_validity_and_shrinkage(self) -> None:
        P = np.array([[0.6, 0.25, 0.15], [0.2, 0.5, 0.3], [0.15, 0.25, 0.6]])
        counts_small = (P * 60).astype(int)
        counts_large = (P * 800).astype(int)

        ci_small = bootstrap_transition_cis(P, counts_small, n_boot=600, seed=2026)
        ci_large = bootstrap_transition_cis(P, counts_large, n_boot=600, seed=2026)

        for i in range(3):
            for j in range(3):
                self.assertGreaterEqual(ci_small["low"][i][j], 0.0)
                self.assertLessEqual(ci_small["low"][i][j], P[i, j] + 1e-4)
                self.assertGreaterEqual(ci_small["high"][i][j], P[i, j] - 1e-4)
                self.assertLessEqual(ci_small["high"][i][j], 1.0)

        self.assertLess(ci_large["avg_half_width"], ci_small["avg_half_width"])

    def test_chapman_kolmogorov_on_synthetic_markov_chain(self) -> None:
        P_true = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
        names = ["Bear", "Sideways", "Bull"]
        rng = np.random.default_rng(12345)
        seq = [0]
        for _ in range(4999):
            seq.append(int(rng.choice(3, p=P_true[seq[-1]])))
        seq_names = [names[i] for i in seq]
        ck = chapman_kolmogorov_tests(seq_names, names, P_true, horizons=(2, 5, 10))
        ck2 = next(r for r in ck if r["horizon"] == 2)
        self.assertLess(ck2["l1_divergence"], 0.03)
        self.assertGreater(ck2["p_value"], 0.001)


if __name__ == "__main__":
    unittest.main()
