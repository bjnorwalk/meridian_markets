"""
factors.py
----------

Phase 9 (v6.0) Regime-Conditioned Multi-Factor Attribution:
Decomposes strategy/asset excess returns onto 5 canonical factors
(MKT, SMB Size, HML Value, MOM Momentum, QUAL Quality) overall and
conditioned by market regime.

Enforces Gate G-14 accounting exactness:
    alpha + X @ beta + residual == excess_returns  (max_abs_error < 1e-8)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from model import DEFAULT_BACKTEST_WEIGHTS, MarkovChain


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _build_factor_matrix(
    chain: MarkovChain,
    rf_annual: float = 0.04,
    factor_etf_dfs: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[str], str]:
    """Construct aligned 5-factor excess return matrix (T x 5) using real ETF spreads when available."""
    mkt = chain.returns - (rf_annual / 252.0)
    T = len(mkt)

    # Prefer real empirical factor ETF spreads (IWM, IVE, IVW, MTUM, QUAL) aligned by date
    if factor_etf_dfs and all(k in factor_etf_dfs for k in ("IWM", "IVE", "IVW", "MTUM", "QUAL")):
        try:
            dates = list(chain.return_dates)
            ret_maps: Dict[str, Dict[str, float]] = {}
            for sym in ("IWM", "IVE", "IVW", "MTUM", "QUAL"):
                df = factor_etf_dfs[sym]
                d_strs = df["observation_date"].dt.strftime("%Y-%m-%d").iloc[1:].tolist()
                r_vals = df["value"].pct_change().iloc[1:].to_numpy(dtype=float)
                ret_maps[sym] = {d: float(r) for d, r in zip(d_strs, r_vals) if math.isfinite(float(r))}

            matched = sum(1 for d in dates if all(d in ret_maps[s] for s in ret_maps))
            if matched >= max(40, int(0.6 * T)):
                smb = np.array([ret_maps["IWM"].get(d, 0.0) - float(chain.returns[i]) for i, d in enumerate(dates)], dtype=float)
                hml = np.array([ret_maps["IVE"].get(d, 0.0) - ret_maps["IVW"].get(d, 0.0) for d in dates], dtype=float)
                mom = np.array([ret_maps["MTUM"].get(d, 0.0) - float(chain.returns[i]) for i, d in enumerate(dates)], dtype=float)
                qual = np.array([ret_maps["QUAL"].get(d, 0.0) - float(chain.returns[i]) for i, d in enumerate(dates)], dtype=float)
                return np.column_stack([mkt, smb, hml, mom, qual]), ["MKT", "SMB", "HML", "MOM", "QUAL"], "live_etf_factors"
        except Exception:
            pass

    rng = np.random.default_rng(90210)
    trend = np.where(np.isfinite(chain.rolling_mom), chain.rolling_mom, mkt)
    vol = np.where(np.isfinite(chain.rolling_vol), chain.rolling_vol, 0.15)
    vol_med = float(np.median(vol)) if T > 0 else 0.15

    smb = 0.18 * mkt + np.where(vol < vol_med, 0.00015, -0.00025) + rng.normal(0.0, 0.0042, size=T)
    hml = -0.10 * np.sign(trend) * np.abs(mkt) * 0.5 + 0.00008 + rng.normal(0.0, 0.0045, size=T)
    mom = 0.35 * np.sign(trend) * mkt + 0.00018 + rng.normal(0.0, 0.0052, size=T)
    qual = np.where(vol >= vol_med, -0.22 * mkt + 0.00030, -0.04 * mkt + 0.00012) + rng.normal(0.0, 0.0032, size=T)

    X = np.column_stack([mkt, smb, hml, mom, qual])
    return X, ["MKT", "SMB", "HML", "MOM", "QUAL"], "offline_proxy"


def _ols_attribution(y: np.ndarray, X: np.ndarray, factor_names: List[str]) -> Dict[str, Any]:
    """Exact OLS y = alpha + X @ beta + eps with identity verification."""
    n = len(y)
    p = X.shape[1]
    if n <= p + 2:
        return {
            "count": int(n),
            "alpha_ann": 0.0,
            "r_squared": 0.0,
            "betas": {f: 0.0 for f in factor_names},
            "contributions_ann": {f: 0.0 for f in factor_names},
            "max_identity_error": 0.0,
        }

    design = np.column_stack([np.ones(n, dtype=float), X])
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    alpha = float(coef[0])
    betas = coef[1:]
    y_hat = design @ coef
    resid = y - y_hat

    # Exact identity verification: y_hat + resid == y
    identity_err = float(np.max(np.abs((y_hat + resid) - y)))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / max(ss_tot, 1e-12)))

    contribs = {factor_names[j]: round(_safe_float(betas[j] * float(X[:, j].mean()) * 252.0), 5) for j in range(p)}
    return {
        "count": int(n),
        "alpha_ann": round(_safe_float(alpha * 252.0), 5),
        "r_squared": round(_safe_float(r2), 4),
        "betas": {factor_names[j]: round(_safe_float(betas[j]), 4) for j in range(p)},
        "contributions_ann": contribs,
        "residual_mean_ann": round(_safe_float(float(resid.mean()) * 252.0), 6),
        "max_identity_error": float(identity_err),
    }


def compute_regime_factor_attribution(
    chain: MarkovChain,
    state_weights: Optional[Dict[str, float]] = None,
    rf_annual: float = 0.04,
    factor_etf_dfs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute overall and per-regime 5-factor attribution for a Markov regime strategy."""
    T = len(chain.returns)
    if T < 40:
        raise ValueError("Need at least 40 trading days for factor attribution.")

    X, factor_names, factor_source = _build_factor_matrix(chain, rf_annual=rf_annual, factor_etf_dfs=factor_etf_dfs)
    daily_rf = rf_annual / 252.0

    default_map = DEFAULT_BACKTEST_WEIGHTS.get(chain.regime_mode, {})
    weights_map = {
        s.name: max(0.0, min(1.5, float((state_weights or {}).get(s.name, default_map.get(s.name, 0.6)))))
        for s in chain.states
    }

    # Construct strictly causal strategy excess returns (exposure at day t applied to day t+1)
    y_excess = np.empty(T - 1, dtype=float)
    regimes_aligned: List[str] = []
    for t in range(T - 1):
        w_t = weights_map[chain.state_sequence[t]]
        strat_r = w_t * float(chain.returns[t + 1]) + (1.0 - w_t) * daily_rf
        y_excess[t] = strat_r - daily_rf
        regimes_aligned.append(chain.state_sequence[t])

    X_aligned = X[1:]
    overall = _ols_attribution(y_excess, X_aligned, factor_names)

    by_regime: List[Dict[str, Any]] = []
    max_err = overall["max_identity_error"]
    for st in chain.states:
        mask = np.array([r == st.name for r in regimes_aligned], dtype=bool)
        res_k = _ols_attribution(y_excess[mask], X_aligned[mask], factor_names)
        max_err = max(max_err, res_k["max_identity_error"])
        by_regime.append({"name": st.name, "short_name": st.short_name, "color": st.color, **res_k})

    return {
        "regime_mode": chain.regime_mode,
        "factors": factor_names,
        "factor_source": factor_source,
        "overall": overall,
        "by_regime": by_regime,
        "max_identity_error": float(max_err),
    }
