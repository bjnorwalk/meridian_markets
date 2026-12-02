"""
Phase 6 Automated Verification Suite (LONG_TERM_ROADMAP.md Gates G-09 & G-10):
- G-09: Student-t HMM achieves strictly higher out-of-sample log-likelihood and
  lower BIC than Gaussian HMM on SP500.csv (including 2020 COVID shock), with
  heavier tails (lower nu) in stress regimes.
- G-10a: HSMM predicts peak exit hazard within ±2 days on synthetic 15-day blocks.
- G-10b: BOCPD detects synthetic volatility step-change with >0.80 reset prob
  within 5 trading days AND preserves strict 1e-9 causal truncation invariance.
- MS-GARCH + Student-t Copula Monte Carlo & Weekly x Daily hierarchical regimes.
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from data_feeds import build_offline_companion_datasets  # noqa: E402
from hmm import fit_gaussian_hmm  # noqa: E402
from hmm_student_t import fit_student_t_hmm  # noqa: E402
from hsmm import (  # noqa: E402
    analyze_hsmm_durations,
    compute_hierarchical_regimes,
    run_bocpd,
    run_copula_msgarch_mc,
)
from model import build_chain_from_dataframe, load_price_csv  # noqa: E402


class TestPhase6Econometrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_price_csv(os.path.join(BACKEND_DIR, "data", "SP500.csv"))
        cls.companions = build_offline_companion_datasets(cls.df)

    def test_gate_g09_student_t_beats_gaussian_oos_and_bic(self) -> None:
        base_chain = build_chain_from_dataframe(self.df, regime_mode="returns_3")
        rets = base_chain.returns
        vol = base_chain.rolling_vol
        raw_obs = np.column_stack([rets, np.log(np.maximum(vol, 1e-4))])

        # 70/30 train/test split for out-of-sample log-likelihood comparison
        split = int(len(rets) * 0.7)
        g_train = fit_gaussian_hmm(rets[:split], vol[:split], n_states=3, n_starts=3, max_iter=65)
        t_train = fit_student_t_hmm(rets[:split], vol[:split], n_states=3, n_starts=3, max_iter=65)

        _, _, g_oos_ll = g_train.filter_raw(raw_obs[split:])
        _, _, t_oos_ll = t_train.filter_raw(raw_obs[split:])
        self.assertGreater(
            t_oos_ll,
            g_oos_ll,
            f"Expected Student-t OOS LL ({t_oos_ll:.2f}) > Gaussian OOS LL ({g_oos_ll:.2f})",
        )

        # Full-sample BIC comparison (Student-t has +K extra nu parameters)
        g_full = fit_gaussian_hmm(rets, vol, n_states=3, n_starts=3, max_iter=65)
        t_full = fit_student_t_hmm(rets, vol, n_states=3, n_starts=3, max_iter=65)
        T = len(rets)
        k_g = (3 - 1) + 3 * 2 + 4 * 3
        k_t = k_g + 3
        bic_g = k_g * math.log(T) - 2.0 * g_full.log_likelihood
        bic_t = k_t * math.log(T) - 2.0 * t_full.log_likelihood
        self.assertLess(bic_t, bic_g, f"Expected Student-t BIC ({bic_t:.1f}) < Gaussian BIC ({bic_g:.1f})")

        # Learned degrees of freedom valid and finite
        self.assertTrue(np.all(t_full.nus > 2.1))
        # Stress state (index 0) should be heavier-tailed than at least one calmer state
        self.assertLess(float(t_full.nus[0]), float(np.max(t_full.nus)))

        # Integration via build_chain_from_dataframe
        t_chain = build_chain_from_dataframe(self.df, regime_mode="t_hmm_3")
        payload = t_chain.to_dashboard_payload()
        json.dumps(payload, allow_nan=False)
        self.assertEqual(payload["hmm"]["family"], "student_t")
        self.assertEqual(len(payload["hmm"]["nus"]), 3)

    def test_gate_g10_hsmm_fixed_duration_hazard_recovery(self) -> None:
        # Synthetic sequence alternating exact 15-day blocks
        seq = (["Bear"] * 15 + ["Bull"] * 15) * 12
        res = analyze_hsmm_durations(seq, ["Bear", "Bull"], max_dur=30)
        json.dumps(res, allow_nan=False)
        for st in res["states"]:
            self.assertLessEqual(
                abs(st["peak_exit_day"] - 15),
                2,
                f"HSMM peak exit day {st['peak_exit_day']} not within ±2 of 15 for {st['name']}",
            )

    def test_gate_g10_bocpd_step_detection_and_truncation_invariance(self) -> None:
        rng = np.random.default_rng(2026)
        # 120 calm days (0.4% daily vol) followed by sudden 8x volatility regime shock (3.5% daily vol)
        calm = rng.normal(0.0005, 0.004, size=120)
        shock = rng.normal(-0.015, 0.035, size=80)
        series = np.concatenate([calm, shock])

        res_full = run_bocpd(series, hazard_lambda=80.0)
        # Check max changepoint reset probability within 5 days of t*=120
        window_cp = res_full["full_cp_prob"][120:126]
        self.assertGreater(
            float(np.max(window_cp)),
            0.80,
            f"BOCPD failed to detect vol break within 5d: max cp_prob={np.max(window_cp):.3f}",
        )

        # Strict causal truncation invariance (atol=1e-9)
        res_trunc = run_bocpd(series[:140], hazard_lambda=80.0)
        np.testing.assert_allclose(res_trunc["full_cp_prob"], res_full["full_cp_prob"][:140], atol=1e-9)

    def test_copula_msgarch_and_hierarchical_regimes(self) -> None:
        ds_map = {
            "sp500": (self.df, "SP500"),
            "qqq_macro": self.companions["qqq_macro"],
            "tlt_macro": self.companions["tlt_macro"],
            "gld_macro": self.companions["gld_macro"],
        }
        mc = run_copula_msgarch_mc(ds_map, reference_id="sp500", horizon=30, n_paths=300, seed=7)
        json.dumps(mc, allow_nan=False)
        self.assertLess(mc["summary"]["crisis_copula_nu"], mc["summary"]["calm_copula_nu"])
        self.assertLessEqual(mc["summary"]["cvar_95"], mc["summary"]["var_95"] + 1e-9)

        chain = build_chain_from_dataframe(self.df, regime_mode="returns_3")
        hier = compute_hierarchical_regimes(chain)
        json.dumps(hier, allow_nan=False)
        self.assertEqual(len(hier["weekly_states"]), 3)


if __name__ == "__main__":
    unittest.main()
