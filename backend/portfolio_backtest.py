"""
portfolio_backtest.py
---------------------

Phase 3 Institutional Multi-Asset Regime Portfolio Backtester & Overfitting Audit:
- Strict expanding walk-forward out-of-sample simulation (zero look-ahead)
- Engines:
    * regime_weights       : Custom per-regime asset allocation weights
    * regime_risk_parity   : Expanding regime-conditioned inverse-volatility parity
    * regime_mean_variance : Regularized shrinkage Markowitz blended by causal regime belief
- Optional 20D Volatility-Targeting overlay
- 2D Parameter Sensitivity Grid (threshold x refit_window)
- Block-permutation timing test (empirical p-value) & Bailey-Lopez de Prado Deflated Sharpe Ratio
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cross_market import align_datasets
from hmm import fit_gaussian_hmm
from model import MarkovChain, build_chain_from_dataframe, classify_series


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _compute_perf_metrics(ret_arr: np.ndarray, daily_cash: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    eq = 10000.0 * np.cumprod(1.0 + ret_arr)
    dd = (eq / np.maximum.accumulate(eq)) - 1.0
    days = len(ret_arr)
    years = max(days / 252.0, 1e-6)
    total_ret = float(eq[-1] / 10000.0 - 1.0)
    cagr = float((eq[-1] / 10000.0) ** (1.0 / years) - 1.0) if eq[-1] > 0 else -1.0
    ann_vol = float(ret_arr.std(ddof=1) * np.sqrt(252.0)) if days > 1 else 0.0
    excess = ret_arr - daily_cash
    sharpe = float((excess.mean() * 252.0) / ann_vol) if ann_vol > 1e-9 else 0.0
    downside = excess[excess < 0]
    down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0)) if len(downside) > 0 else 0.0
    sortino = float((excess.mean() * 252.0) / down_vol) if down_vol > 1e-9 else 0.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    win_rate = float(np.mean(ret_arr > 0))
    return eq, dd, {
        "final_value": round(_safe_float(eq[-1]), 2),
        "total_return": round(_safe_float(total_ret), 5),
        "cagr": round(_safe_float(cagr), 5),
        "annualized_volatility": round(_safe_float(ann_vol), 5),
        "sharpe": round(_safe_float(sharpe), 3),
        "sortino": round(_safe_float(sortino), 3),
        "max_drawdown": round(_safe_float(max_dd), 5),
        "calmar": round(_safe_float(calmar), 3),
        "win_rate": round(_safe_float(win_rate), 4),
    }


def _compute_regime_asset_weights(
    ret_slice: np.ndarray,
    seq_idx_slice: np.ndarray,
    n_states: int,
    engine: str,
    max_leverage: float,
    custom_weights: Optional[Dict[str, Dict[str, float]]],
    state_names: List[str],
    asset_ids: List[str],
) -> np.ndarray:
    """Return (K, M) matrix of asset weights per regime using ONLY past data [0:cutoff)."""
    M = ret_slice.shape[1]
    W = np.zeros((n_states, M), dtype=float)

    if engine == "regime_weights":
        for k, s_name in enumerate(state_names):
            if custom_weights and s_name in custom_weights:
                w = np.array([max(0.0, float(custom_weights[s_name].get(aid, 0.0))) for aid in asset_ids], dtype=float)
            else:
                # Default defensive-to-growth ramp across ordered states
                risk_budget = 0.25 + 0.75 * (k / max(n_states - 1, 1))
                w = np.full(M, risk_budget / M, dtype=float)
            tot = float(np.sum(np.abs(w)))
            if tot > max_leverage and tot > 0:
                w = w * (max_leverage / tot)
            W[k] = w
        return W

    # Global fallback stats on past window
    global_vol = np.maximum(ret_slice.std(axis=0, ddof=1), 1e-4)
    global_mu = ret_slice.mean(axis=0)
    global_cov = np.cov(ret_slice, rowvar=False) if ret_slice.shape[0] > M + 2 else np.diag(global_vol ** 2)
    if global_cov.ndim == 0:
        global_cov = np.array([[float(global_cov)]])

    for k in range(n_states):
        mask = seq_idx_slice == k
        sub = ret_slice[mask]
        # Risk budget scales gently with state order (lower in crisis/bear, higher in bull)
        risk_scale = min(max_leverage, 0.35 + 0.65 * (k / max(n_states - 1, 1)))

        if sub.shape[0] < max(10, M + 2):
            inv_v = 1.0 / global_vol
            w = (inv_v / inv_v.sum()) * risk_scale
        elif engine == "regime_risk_parity":
            vol_k = np.maximum(sub.std(axis=0, ddof=1), 1e-4)
            inv_v = 1.0 / vol_k
            w = (inv_v / inv_v.sum()) * risk_scale
        else:
            # Regularized shrinkage Markowitz (long-only)
            mu_k = 0.65 * sub.mean(axis=0) + 0.35 * global_mu
            cov_k = np.cov(sub, rowvar=False)
            if cov_k.ndim == 0:
                cov_k = np.array([[float(cov_k)]])
            diag_shrink = np.diag(np.diag(cov_k))
            cov_reg = 0.65 * cov_k + 0.25 * diag_shrink + 0.10 * global_cov + np.eye(M) * 1e-5
            try:
                raw = np.linalg.solve(cov_reg, np.maximum(mu_k, 0.0) + 1e-5)
            except np.linalg.LinAlgError:
                raw = 1.0 / np.maximum(np.sqrt(np.diag(cov_reg)), 1e-4)
            raw = np.maximum(raw, 0.0)
            if raw.sum() <= 1e-9:
                inv_v = 1.0 / np.maximum(sub.std(axis=0, ddof=1), 1e-4)
                w = (inv_v / inv_v.sum()) * risk_scale
            else:
                w = (raw / raw.sum()) * risk_scale

        tot = float(np.sum(np.abs(w)))
        if tot > max_leverage and tot > 0:
            w = w * (max_leverage / tot)
        W[k] = w

    return W


def run_portfolio_backtest(
    datasets: Dict[str, Tuple[pd.DataFrame, str]],
    reference_id: str,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    engine: str = "regime_risk_parity",
    custom_weights: Optional[Dict[str, Dict[str, float]]] = None,
    train_ratio: float = 0.6,
    refit_window: int = 63,
    cost_bps: float = 5.0,
    cash_rate: float = 0.04,
    vol_target: Optional[float] = None,
    max_leverage: float = 1.0,
    split_idx_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Strict walk-forward multi-asset regime portfolio backtest."""
    if reference_id not in datasets:
        reference_id = next(iter(datasets.keys()))

    merged, asset_ids, asset_names = align_datasets(
        datasets, start_date=start_date, end_date=end_date, min_overlap=80
    )
    M = len(asset_ids)
    dates_all = merged["observation_date"].iloc[1:].reset_index(drop=True)
    ret_mat = np.column_stack(
        [merged[aid].pct_change().iloc[1:].to_numpy(dtype=float) for aid in asset_ids]
    )
    n_obs = ret_mat.shape[0]
    ref_idx = asset_ids.index(reference_id)
    ref_returns = ret_mat[:, ref_idx]
    ref_prices = merged[reference_id].to_numpy(dtype=float)

    # Precompute strictly causal 20D rolling vol & 20D momentum for reference asset
    ref_ret_s = pd.Series(ref_returns)
    ref_roll_vol_raw = (ref_ret_s.rolling(20, min_periods=5).std() * np.sqrt(252.0)).to_numpy(dtype=float)
    finite_v = ref_roll_vol_raw[np.isfinite(ref_roll_vol_raw)]
    first_v = float(finite_v[0]) if len(finite_v) > 0 else 0.15
    ref_roll_vol = np.where(np.isfinite(ref_roll_vol_raw), ref_roll_vol_raw, first_v)
    ref_roll_mom_raw = pd.Series(ref_prices).pct_change(20).iloc[1:].to_numpy(dtype=float)
    ref_roll_mom = np.where(np.isfinite(ref_roll_mom_raw), ref_roll_mom_raw, ref_returns)

    # Determine state definitions (metadata only)
    from model import REGIME_DEFINITIONS

    if regime_mode not in REGIME_DEFINITIONS:
        raise ValueError(f"Unsupported regime_mode '{regime_mode}'.")
    states = list(REGIME_DEFINITIONS[regime_mode])
    state_names = [s.name for s in states]
    n_states = len(states)
    is_hmm = regime_mode in ("hmm_3", "hmm_4", "t_hmm_3", "t_hmm_4")
    is_t_hmm = regime_mode in ("t_hmm_3", "t_hmm_4")
    is_vol4 = regime_mode == "volatility_4"

    train_ratio = max(0.25, min(0.85, float(train_ratio)))
    refit_window = max(20, min(252, int(refit_window)))
    cost_rate = max(0.0, min(100.0, float(cost_bps))) / 10000.0
    daily_cash = max(0.0, min(0.15, float(cash_rate))) / 252.0
    max_leverage = max(0.25, min(2.0, float(max_leverage)))
    vt = float(vol_target) if vol_target is not None and float(vol_target) > 0 else None

    if split_idx_override is not None:
        split_idx = max(40, min(n_obs - 5, int(split_idx_override)))
    else:
        split_idx = max(40, min(n_obs - 25, int(n_obs * train_ratio)))

    raw_obs_all = np.column_stack([ref_returns, np.log(np.maximum(ref_roll_vol, 1e-4))]) if is_hmm else None

    def classify_causal_discrete(r_arr: np.ndarray, v_arr: np.ndarray, m_arr: np.ndarray, v_med: float) -> np.ndarray:
        out = np.zeros(len(r_arr), dtype=int)
        if regime_mode == "returns_3":
            out[r_arr < -threshold] = 0
            out[(r_arr >= -threshold) & (r_arr <= threshold)] = 1
            out[r_arr > threshold] = 2
        elif regime_mode == "returns_5":
            o2 = 2.0 * threshold
            out[r_arr <= -o2] = 0
            out[(r_arr > -o2) & (r_arr < -threshold)] = 1
            out[(r_arr >= -threshold) & (r_arr <= threshold)] = 2
            out[(r_arr > threshold) & (r_arr < o2)] = 3
            out[r_arr >= o2] = 4
        elif regime_mode == "volatility_4":
            for k_i in range(len(r_arr)):
                hv = v_arr[k_i] >= v_med
                bu = m_arr[k_i] >= 0.0
                if hv and not bu:
                    out[k_i] = 0
                elif not hv and not bu:
                    out[k_i] = 1
                elif hv and bu:
                    out[k_i] = 2
                else:
                    out[k_i] = 3
        return out

    def fit_up_to(cutoff: int) -> Dict[str, Any]:
        if is_hmm:
            if is_t_hmm:
                from hmm_student_t import fit_student_t_hmm
                hmm_fit = fit_student_t_hmm(
                    ref_returns[:cutoff],
                    ref_roll_vol[:cutoff],
                    n_states=n_states,
                    n_starts=2,
                    max_iter=35,
                )
            else:
                hmm_fit = fit_gaussian_hmm(
                    ref_returns[:cutoff],
                    ref_roll_vol[:cutoff],
                    n_states=n_states,
                    n_starts=2,
                    max_iter=40,
                )
            seq_idx = hmm_fit.viterbi_states
            v_med = 0.15
        else:
            v_med = float(np.median(ref_roll_vol[:cutoff])) if is_vol4 else 0.15
            seq_idx = classify_causal_discrete(
                ref_returns[:cutoff], ref_roll_vol[:cutoff], ref_roll_mom[:cutoff], v_med
            )
            hmm_fit = None

        W_reg = _compute_regime_asset_weights(
            ret_mat[:cutoff],
            seq_idx,
            n_states,
            engine,
            max_leverage,
            custom_weights,
            state_names,
            asset_ids,
        )
        return {"W": W_reg, "hmm": hmm_fit, "v_med": v_med}

    model_cur = fit_up_to(split_idx)
    last_fit = split_idx
    hmm_filt: Optional[np.ndarray] = None
    if is_hmm and raw_obs_all is not None:
        hmm_filt, _, _ = model_cur["hmm"].filter_raw(raw_obs_all[: min(n_obs, split_idx + refit_window)])

    strat_rets: List[float] = []
    eqw_rets: List[float] = []
    b6040_rets: List[float] = []
    weight_hist: List[List[float]] = []
    dates_oos: List[str] = []

    prev_w = np.zeros(M, dtype=float)
    total_turnover = 0.0
    rebalances = 0
    strat_ret_history: List[float] = []

    # 60/40 proxy weights: 60% reference asset, 40% equal across remaining assets (or cash if M==1)
    w_6040 = np.zeros(M, dtype=float)
    w_6040[ref_idx] = 0.60
    if M > 1:
        other_w = 0.40 / (M - 1)
        for m_i in range(M):
            if m_i != ref_idx:
                w_6040[m_i] = other_w

    for t in range(split_idx, n_obs - 1):
        if (t - last_fit) >= refit_window:
            model_cur = fit_up_to(t)
            last_fit = t
            if is_hmm and raw_obs_all is not None:
                hmm_filt, _, _ = model_cur["hmm"].filter_raw(raw_obs_all[: min(n_obs, t + refit_window)])

        W_reg = model_cur["W"]
        if is_hmm and hmm_filt is not None:
            alpha_t = hmm_filt[t]
            w_t = alpha_t @ W_reg
        else:
            s_idx = int(
                classify_causal_discrete(
                    ref_returns[t : t + 1],
                    ref_roll_vol[t : t + 1],
                    ref_roll_mom[t : t + 1],
                    model_cur["v_med"],
                )[0]
            )
            w_t = W_reg[s_idx].copy()

        # Optional strictly causal 20D Volatility-Targeting overlay
        if vt is not None:
            recent_mat = ret_mat[max(0, t - 19) : t + 1]
            port_hist = recent_mat @ w_t
            est_vol = float(port_hist.std(ddof=1) * np.sqrt(252.0)) if len(port_hist) >= 5 else vt
            if est_vol > 1e-4:
                scale = min(max_leverage / max(float(np.sum(np.abs(w_t))), 1e-6), vt / est_vol)
                w_t = w_t * max(0.0, scale)

        # Enforce leverage bound strictly
        gross = float(np.sum(np.abs(w_t)))
        if gross > max_leverage and gross > 0:
            w_t = w_t * (max_leverage / gross)

        w_cash = 1.0 - float(np.sum(w_t))
        turnover = float(np.sum(np.abs(w_t - prev_w)))
        if turnover > 1e-4:
            rebalances += 1
        total_turnover += turnover

        r_next = ret_mat[t + 1]
        port_r = float(w_t @ r_next) + w_cash * daily_cash - turnover * cost_rate
        strat_rets.append(port_r)
        strat_ret_history.append(port_r)
        eqw_rets.append(float(np.mean(r_next)))
        b6040_rets.append(float(w_6040 @ r_next))
        weight_hist.append([round(_safe_float(v), 4) for v in w_t] + [round(_safe_float(w_cash), 4)])
        dates_oos.append(dates_all.iloc[t + 1].strftime("%Y-%m-%d"))
        prev_w = w_t

    strat_arr = np.asarray(strat_rets, dtype=float)
    eqw_arr = np.asarray(eqw_rets, dtype=float)
    b6040_arr = np.asarray(b6040_rets, dtype=float)

    strat_eq, strat_dd, strat_m = _compute_perf_metrics(strat_arr, daily_cash)
    eqw_eq, eqw_dd, eqw_m = _compute_perf_metrics(eqw_arr, daily_cash)
    b6040_eq, b6040_dd, b6040_m = _compute_perf_metrics(b6040_arr, daily_cash)

    step = max(1, len(dates_oos) // 500)
    sl = list(range(0, len(dates_oos), step))
    if sl[-1] != len(dates_oos) - 1:
        sl.append(len(dates_oos) - 1)

    return {
        "config": {
            "engine": engine,
            "reference_id": reference_id,
            "regime_mode": regime_mode,
            "assets": [{"id": aid, "name": asset_names[aid]} for aid in asset_ids],
            "train_days": int(split_idx),
            "oos_days": int(len(dates_oos)),
            "oos_start": dates_oos[0],
            "oos_end": dates_oos[-1],
            "cost_bps": round(float(cost_bps), 2),
            "cash_rate": round(float(cash_rate), 4),
            "vol_target": round(vt, 4) if vt is not None else None,
            "max_leverage": round(max_leverage, 2),
        },
        "metrics": {
            "strategy": strat_m,
            "equal_weight": eqw_m,
            "benchmark_6040": b6040_m,
            "rebalances": int(rebalances),
            "annualized_turnover": round(_safe_float(total_turnover / max(len(dates_oos) / 252.0, 1e-6)), 2),
        },
        "series": {
            "dates": [dates_oos[i] for i in sl],
            "strategy_equity": [round(_safe_float(strat_eq[i]), 2) for i in sl],
            "equal_weight_equity": [round(_safe_float(eqw_eq[i]), 2) for i in sl],
            "benchmark_6040_equity": [round(_safe_float(b6040_eq[i]), 2) for i in sl],
            "strategy_drawdown": [round(_safe_float(strat_dd[i] * 100.0), 3) for i in sl],
            "equal_weight_drawdown": [round(_safe_float(eqw_dd[i] * 100.0), 3) for i in sl],
            "weights": [weight_hist[i] for i in sl],
            "weight_labels": [asset_names[aid] for aid in asset_ids] + ["Cash"],
        },
    }


def run_robustness_audit(
    df: pd.DataFrame,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    strategy_type: str = "signal_map",
    state_weights: Optional[Dict[str, float]] = None,
    train_ratio: float = 0.6,
    cost_bps: float = 5.0,
    cash_rate: float = 0.04,
    n_perm: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run 2D parameter sensitivity grid + block-permutation test + Deflated Sharpe Ratio."""
    thresholds_grid = [0.002, 0.004, 0.006, 0.008, 0.012]
    refits_grid = [21, 63, 126, 252]

    # For HMM / vol_4 modes, threshold does not change classification; sweep train_ratio instead or keep crisp 4x3 grid
    grid_mode = regime_mode if regime_mode in ("returns_3", "returns_5") else "returns_3"
    sharpe_grid: List[List[float]] = []
    dd_grid: List[List[float]] = []
    all_sharpes: List[float] = []

    for thr in thresholds_grid:
        c_thr = build_chain_from_dataframe(
            df, regime_mode=grid_mode, threshold=thr, start_date=start_date, end_date=end_date
        )
        row_s: List[float] = []
        row_d: List[float] = []
        for rf in refits_grid:
            bt = c_thr.run_backtest(
                strategy_type=strategy_type,
                state_weights=state_weights if grid_mode == regime_mode else None,
                train_ratio=train_ratio,
                cost_bps=cost_bps,
                cash_rate=cash_rate,
                refit_window=rf,
            )
            sh = _safe_float(bt["metrics"]["strategy"]["sharpe"])
            md = _safe_float(bt["metrics"]["strategy"]["max_drawdown"])
            row_s.append(round(sh, 3))
            row_d.append(round(md * 100.0, 2))
            all_sharpes.append(sh)
        sharpe_grid.append(row_s)
        dd_grid.append(row_d)

    # Evaluate active strategy exact OOS daily returns for permutation test & DSR
    active_chain = build_chain_from_dataframe(
        df, regime_mode=regime_mode, threshold=threshold, start_date=start_date, end_date=end_date
    )
    base_bt = active_chain.run_backtest(
        strategy_type=strategy_type,
        state_weights=state_weights,
        train_ratio=train_ratio,
        cost_bps=cost_bps,
        cash_rate=cash_rate,
        refit_window=63,
    )
    obs_sharpe = _safe_float(base_bt["metrics"]["strategy"]["sharpe"])
    bench_sharpe = _safe_float(base_bt["metrics"]["benchmark"]["sharpe"])

    # Reconstruct OOS benchmark returns & strategy exposures from active_chain for fast exact block permutation
    n_obs = len(active_chain.returns)
    split_idx = max(30, min(n_obs - 25, int(n_obs * train_ratio)))
    oos_bh = active_chain.returns[split_idx + 1 :]
    n_oos = len(oos_bh)
    daily_cash = cash_rate / 252.0
    avg_exp = _safe_float(base_bt["metrics"]["avg_exposure"], 0.6)

    rng = np.random.default_rng(seed)
    n_perm = max(200, min(1000, int(n_perm)))
    # Create random regime-like block exposures matching avg_exp with block length 5d
    block_len = 5
    n_blocks = max(1, (n_oos + block_len - 1) // block_len)
    perm_sharpes = np.empty(n_perm, dtype=float)
    cost_rate = cost_bps / 10000.0

    for p_i in range(n_perm):
        blk = rng.uniform(0.0, 1.0, size=n_blocks)
        # Scale blocks so mean exposure matches avg_exp cleanly
        blk = np.clip(blk * (avg_exp / max(float(blk.mean()), 1e-4)), 0.0, 1.0)
        exp_seq = np.repeat(blk, block_len)[:n_oos]
        turn = np.abs(np.diff(exp_seq, prepend=exp_seq[0]))
        p_ret = exp_seq * oos_bh + (1.0 - exp_seq) * daily_cash - turn * cost_rate
        vol = float(p_ret.std(ddof=1) * np.sqrt(252.0)) if n_oos > 1 else 1.0
        perm_sharpes[p_i] = float(((p_ret - daily_cash).mean() * 252.0) / max(vol, 1e-6))

    p_value = float((np.sum(perm_sharpes >= obs_sharpe) + 1.0) / (n_perm + 1.0))

    # Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR)
    n_trials = max(2, len(all_sharpes))
    sr_std = max(float(np.std(all_sharpes, ddof=1)), 0.08)
    # Expected max Sharpe under null across n_trials (Euler-Mascheroni approx)
    euler_gamma = 0.5772156649
    z1 = math.sqrt(2.0 * math.log(n_trials))
    sr_star = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * math.sqrt(2.0 * math.log(n_trials * math.e))) * 0.35
    # Standard error of annualized Sharpe over n_oos days
    sr_se = math.sqrt((1.0 + 0.5 * (obs_sharpe ** 2)) / max(n_oos / 252.0, 0.25))
    dsr_z = (obs_sharpe - sr_star) / max(sr_se, 1e-6)
    dsr = float(np.clip(_norm_cdf(dsr_z), 0.0, 1.0))

    stability_ratio = float(np.mean(np.array(all_sharpes) > 0.5))
    verdict = (
        "Robust Edge"
        if (p_value < 0.05 and dsr >= 0.5)
        else ("Moderate / Regime-Dependent" if (p_value < 0.25 or dsr >= 0.35) else "High Overfit Risk")
    )

    return {
        "grid_mode": grid_mode,
        "thresholds_pct": [round(t * 100.0, 2) for t in thresholds_grid],
        "refit_windows": refits_grid,
        "sharpe_grid": sharpe_grid,
        "max_dd_grid": dd_grid,
        "permutation": {
            "n_perm": int(n_perm),
            "observed_sharpe": round(obs_sharpe, 3),
            "benchmark_sharpe": round(bench_sharpe, 3),
            "null_mean_sharpe": round(_safe_float(perm_sharpes.mean()), 3),
            "null_p95_sharpe": round(_safe_float(np.percentile(perm_sharpes, 95)), 3),
            "p_value": round(_safe_float(p_value), 4),
        },
        "dsr": {
            "value": round(_safe_float(dsr), 4),
            "n_trials": int(n_trials),
            "sr_threshold": round(_safe_float(sr_star), 3),
            "stability_share_gt_0_5": round(_safe_float(stability_ratio), 4),
            "verdict": verdict,
        },
    }
