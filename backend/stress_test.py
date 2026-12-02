"""
stress_test.py
--------------

Phase 3 Scenario Shock Monte Carlo Stress Engine:
Pins the first K trading days (1 <= K <= 30) to a forced stress regime before
releasing paths back to the learned Markov transition matrix, paired directly
against an unshocked baseline using shared random draws for clean comparison.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from model import MarkovChain


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _simulate_paths_with_optional_shock(
    chain: MarkovChain,
    start_idx: int,
    horizon: int,
    n_paths: int,
    initial_price: float,
    shock_idx: Optional[int],
    shock_days: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_states = len(chain.states)
    cdf = np.cumsum(chain.transition_matrix, axis=1)
    cdf[:, -1] = 1.0

    fallback_all = chain.returns if len(chain.returns) > 0 else np.array([0.0004, -0.0004, 0.005, -0.005])
    pools: List[np.ndarray] = []
    for st in chain.states:
        pool = chain.state_return_pools.get(st.name, np.array([], dtype=float))
        pools.append(pool if len(pool) > 0 else fallback_all)

    paths = np.empty((n_paths, horizon + 1), dtype=float)
    paths[:, 0] = initial_price
    cur_states = np.full(n_paths, start_idx, dtype=int)

    for t in range(1, horizon + 1):
        u = rng.random(n_paths)
        r_idx_u = rng.random(n_paths)

        if shock_idx is not None and t <= shock_days:
            nxt_states = np.full(n_paths, shock_idx, dtype=int)
        else:
            row_cdfs = cdf[cur_states]
            nxt_states = np.minimum((u[:, None] > row_cdfs).sum(axis=1), n_states - 1)

        step_rets = np.empty(n_paths, dtype=float)
        for s_idx in range(n_states):
            mask = nxt_states == s_idx
            cnt = int(mask.sum())
            if cnt > 0:
                pool = pools[s_idx]
                pick = np.minimum((r_idx_u[mask] * len(pool)).astype(int), len(pool) - 1)
                step_rets[mask] = pool[pick]

        paths[:, t] = paths[:, t - 1] * (1.0 + step_rets)
        cur_states = nxt_states

    return paths


def run_shock_monte_carlo(
    chain: MarkovChain,
    shock_state: Optional[str] = None,
    shock_days: int = 10,
    start_state: Optional[str] = None,
    horizon: int = 45,
    n_paths: int = 500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compare a K-day forced-regime shock simulation against the paired baseline."""
    shock_days = max(1, min(30, int(shock_days)))
    horizon = max(shock_days + 5, min(126, int(horizon)))
    n_paths = max(100, min(2000, int(n_paths)))

    if start_state is None:
        start_state = chain.metadata.get("current_state") or chain.states[-1].name
    start_idx = chain.state_index(start_state)

    if shock_state is None:
        shock_idx = 0  # Canonical lowest-return / crisis state
    else:
        shock_idx = chain.state_index(shock_state)

    initial_price = max(1e-4, _safe_float(chain.metadata.get("latest_close"), 100.0))

    base_paths = _simulate_paths_with_optional_shock(
        chain, start_idx, horizon, n_paths, initial_price, shock_idx=None, shock_days=0, seed=seed
    )
    shock_paths = _simulate_paths_with_optional_shock(
        chain, start_idx, horizon, n_paths, initial_price, shock_idx=shock_idx, shock_days=shock_days, seed=seed
    )

    def summarize(paths: np.ndarray) -> Tuple[Dict[str, List[float]], Dict[str, float]]:
        pct_keys = [10, 50, 90]
        pcts = np.percentile(paths, pct_keys, axis=0)
        bands = {f"p{p}": [round(_safe_float(v), 2) for v in pcts[i]] for i, p in enumerate(pct_keys)}
        term_ret = (paths[:, -1] / initial_price) - 1.0
        peaks = np.maximum.accumulate(paths, axis=1)
        max_dd = ((paths / peaks) - 1.0).min(axis=1)
        var95 = float(np.percentile(term_ret, 5))

        # Recovery days after shock ends (first day t > shock_days where price >= initial_price)
        rec_days: List[int] = []
        for row in paths:
            post = np.where(row[shock_days + 1 :] >= initial_price)[0]
            if len(post) > 0:
                rec_days.append(int(post[0] + 1))

        summary = {
            "median_price": round(_safe_float(np.median(paths[:, -1])), 2),
            "p10_price": round(_safe_float(np.percentile(paths[:, -1], 10)), 2),
            "median_return": round(_safe_float(np.median(term_ret)), 5),
            "prob_positive": round(_safe_float(np.mean(term_ret > 0)), 4),
            "var_95": round(_safe_float(var95), 5),
            "median_max_drawdown": round(_safe_float(np.median(max_dd)), 5),
            "recovery_rate": round(_safe_float(len(rec_days) / n_paths), 4),
            "median_recovery_days": round(_safe_float(np.median(rec_days)), 1) if rec_days else None,
        }
        return bands, summary

    base_bands, base_sum = summarize(base_paths)
    shock_bands, shock_sum = summarize(shock_paths)

    return {
        "shock_state": chain.states[shock_idx].name,
        "shock_days": shock_days,
        "start_state": chain.states[start_idx].name,
        "horizon": horizon,
        "n_paths": n_paths,
        "initial_price": round(initial_price, 2),
        "days": list(range(0, horizon + 1)),
        "baseline": {"bands": base_bands, "summary": base_sum},
        "shocked": {"bands": shock_bands, "summary": shock_sum},
        "impact": {
            "median_price_delta": round(shock_sum["median_price"] - base_sum["median_price"], 2),
            "median_return_delta": round(shock_sum["median_return"] - base_sum["median_return"], 5),
            "drawdown_delta": round(shock_sum["median_max_drawdown"] - base_sum["median_max_drawdown"], 5),
        },
    }
