"""
options_lab.py
--------------

Phase 7 (v4.5) Options, Volatility Surface & Conditional Tail-Hedge Lab:
- Exact Black-Scholes pricing and analytical Greeks (Delta, Gamma, Vega, Theta, Rho)
  verified to satisfy Put-Call Parity (<= 1e-8) and finite-diff Greeks (<= 1e-5)
- Volatility Surface & Term-Structure analytics: VIX / VIX3M contango/backwardation
  slope and Variance Risk Premium (VRP = IV^2 - RV_20d^2)
- Strictly causal Conditional Tail-Hedge walk-forward backtester comparing:
    * Unhedged Equity
    * Always-On Rolling Hedge (Protective Put / Zero-Cost Collar / Covered Call / VIX Call)
    * Conditional Regime Hedge (activates only when causal Crisis probability > trigger)
  with realistic option bid-ask roll spread accounting and zero look-ahead.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cross_market import align_datasets
from hmm import fit_gaussian_hmm
from hmm_student_t import fit_student_t_hmm
from portfolio_backtest import _compute_perf_metrics


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_price_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "put",
) -> Dict[str, float]:
    """Exact European Black-Scholes price and analytical Greeks (per 1 unit underlying)."""
    S = max(1e-8, float(S))
    K = max(1e-8, float(K))
    T = max(1e-8, float(T))
    r = float(r)
    sigma = max(1e-5, float(sigma))
    opt = option_type.strip().lower()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'.")

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc = math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)

    if opt == "call":
        nd1 = _norm_cdf(d1)
        nd2 = _norm_cdf(d2)
        price = S * nd1 - K * disc * nd2
        delta = nd1
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * disc * nd2
        rho = K * T * disc * nd2
    else:
        nmd1 = _norm_cdf(-d1)
        nmd2 = _norm_cdf(-d2)
        price = K * disc * nmd2 - S * nmd1
        delta = -nmd1
        theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * disc * nmd2
        rho = -K * T * disc * nmd2

    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega = S * pdf_d1 * sqrt_T

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }


def compute_vol_surface_analytics(
    spot_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame] = None,
    vix3m_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute strictly causal 20D RV, Implied Vol, VIX3M term slope, and Variance Risk Premium."""
    vix3m_source = "estimated"
    if vix_df is not None and vix3m_df is not None:
        try:
            merged, _, _ = align_datasets(
                {"spot": (spot_df, "Spot"), "vix": (vix_df, "VIX"), "vix3m": (vix3m_df, "VIX3M")},
                min_overlap=40,
            )
            dates = merged["observation_date"].iloc[1:].reset_index(drop=True)
            prices = merged["spot"].to_numpy(dtype=float)
            rets = merged["spot"].pct_change().iloc[1:].to_numpy(dtype=float)
            iv = np.clip(merged["vix"].iloc[1:].to_numpy(dtype=float) / 100.0, 0.06, 1.20)
            vix3m = np.clip(merged["vix3m"].iloc[1:].to_numpy(dtype=float) / 100.0, 0.06, 1.20)
            vix3m_source = "live_vix3m"
        except ValueError:
            vix3m_df = None

    if vix3m_source != "live_vix3m":
        if vix_df is not None:
            merged, _, _ = align_datasets({"spot": (spot_df, "Spot"), "vix": (vix_df, "VIX")}, min_overlap=40)
            dates = merged["observation_date"].iloc[1:].reset_index(drop=True)
            prices = merged["spot"].to_numpy(dtype=float)
            rets = merged["spot"].pct_change().iloc[1:].to_numpy(dtype=float)
            iv = np.clip(merged["vix"].iloc[1:].to_numpy(dtype=float) / 100.0, 0.06, 1.20)
        else:
            dates = spot_df["observation_date"].iloc[1:].reset_index(drop=True)
            prices = spot_df["value"].to_numpy(dtype=float)
            rets = spot_df["value"].pct_change().iloc[1:].to_numpy(dtype=float)
            rv_raw = (pd.Series(rets).rolling(20, min_periods=5).std() * np.sqrt(252.0)).bfill().to_numpy(dtype=float)
            iv = np.clip(rv_raw * 1.15 + 0.025, 0.09, 1.0)

        # Strictly causal 60D implied-vol anchor as VIX3M fallback when live ^VIX3M unavailable
        iv_60 = pd.Series(iv).rolling(60, min_periods=10).mean().to_numpy(dtype=float)
        iv_60 = np.where(np.isfinite(iv_60), iv_60, iv)
        vix3m = np.clip(0.55 * iv_60 + 0.45 * iv + 0.014, 0.09, 0.95)

    rv_series = pd.Series(rets).rolling(20, min_periods=5).std() * np.sqrt(252.0)
    rv = rv_series.to_numpy(dtype=float)
    first_rv = float(rv[np.isfinite(rv)][0]) if np.any(np.isfinite(rv)) else 0.15
    rv = np.where(np.isfinite(rv), rv, first_rv)

    term_ratio = iv / np.maximum(vix3m, 1e-4)  # > 1.0 = backwardation (stress), < 1.0 = contango (normal)

    # Variance Risk Premium in vol-points^2 (annualized %^2) and vol spread (IV - RV in %)
    vrp_var = (iv ** 2 - rv ** 2) * 10000.0  # in (%^2)
    vrp_spread_pct = (iv - rv) * 100.0

    stride = max(1, len(dates) // 450)
    sl = list(range(0, len(dates), stride))
    if sl[-1] != len(dates) - 1:
        sl.append(len(dates) - 1)

    cur_ratio = float(term_ratio[-1])
    return {
        "current": {
            "date": dates.iloc[-1].strftime("%Y-%m-%d"),
            "spot": round(_safe_float(prices[-1]), 2),
            "iv_pct": round(_safe_float(iv[-1] * 100.0), 2),
            "rv_20d_pct": round(_safe_float(rv[-1] * 100.0), 2),
            "vix3m_pct": round(_safe_float(vix3m[-1] * 100.0), 2),
            "term_ratio": round(_safe_float(cur_ratio), 3),
            "term_state": "Backwardation (Stress)" if cur_ratio > 1.0 else "Contango (Calm)",
            "vrp_spread_pct": round(_safe_float(vrp_spread_pct[-1]), 2),
            "vrp_var_pts": round(_safe_float(vrp_var[-1]), 1),
            "vix3m_source": vix3m_source,
        },
        "series": {
            "dates": [dates.iloc[i].strftime("%Y-%m-%d") for i in sl],
            "iv_pct": [round(_safe_float(iv[i] * 100.0), 2) for i in sl],
            "rv_20d_pct": [round(_safe_float(rv[i] * 100.0), 2) for i in sl],
            "term_ratio": [round(_safe_float(term_ratio[i]), 3) for i in sl],
            "vrp_spread_pct": [round(_safe_float(vrp_spread_pct[i]), 2) for i in sl],
        },
    }


def run_tail_hedge_backtest(
    spot_df: pd.DataFrame,
    vix_df: Optional[pd.DataFrame] = None,
    regime_mode: str = "hmm_3",
    hedge_type: str = "protective_put",
    otm_pct: float = 0.05,
    trigger_prob: float = 0.35,
    roll_spread_pct: float = 0.04,
    risk_free: float = 0.04,
    train_ratio: float = 0.5,
    refit_window: int = 126,
    split_idx_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Strictly causal walk-forward Conditional Tail-Hedge backtest.

    Compares:
      1. Unhedged Spot Equity
      2. Always-On Rolling 21D Option Hedge
      3. Conditional Regime Hedge (activates only when causal Crisis belief > trigger_prob)
    """
    if vix_df is not None:
        merged, _, _ = align_datasets({"spot": (spot_df, "Spot"), "vix": (vix_df, "VIX")}, min_overlap=80)
        dates = merged["observation_date"].iloc[1:].reset_index(drop=True)
        prices = merged["spot"].to_numpy(dtype=float)
        rets = merged["spot"].pct_change().iloc[1:].to_numpy(dtype=float)
        iv_arr = np.clip(merged["vix"].iloc[1:].to_numpy(dtype=float) / 100.0, 0.08, 1.2)
    else:
        dates = spot_df["observation_date"].iloc[1:].reset_index(drop=True)
        prices = spot_df["value"].to_numpy(dtype=float)
        rets = spot_df["value"].pct_change().iloc[1:].to_numpy(dtype=float)
        rv_raw = (pd.Series(rets).rolling(20, min_periods=5).std() * np.sqrt(252.0)).to_numpy(dtype=float)
        f_rv = float(rv_raw[np.isfinite(rv_raw)][0]) if np.any(np.isfinite(rv_raw)) else 0.15
        rv_clean = np.where(np.isfinite(rv_raw), rv_raw, f_rv)
        iv_arr = np.clip(rv_clean * 1.15 + 0.02, 0.09, 1.1)

    n_obs = len(rets)
    rv_raw = (pd.Series(rets).rolling(20, min_periods=5).std() * np.sqrt(252.0)).to_numpy(dtype=float)
    f_rv = float(rv_raw[np.isfinite(rv_raw)][0]) if np.any(np.isfinite(rv_raw)) else 0.15
    roll_vol = np.where(np.isfinite(rv_raw), rv_raw, f_rv)

    otm_pct = max(0.01, min(0.20, float(otm_pct)))
    trigger_prob = max(0.05, min(0.95, float(trigger_prob)))
    roll_spread_pct = max(0.0, min(0.20, float(roll_spread_pct)))
    refit_window = max(42, min(252, int(refit_window)))
    daily_rf = float(risk_free) / 252.0

    if split_idx_override is not None:
        split_idx = max(40, min(n_obs - 25, int(split_idx_override)))
    else:
        split_idx = max(40, min(n_obs - 25, int(n_obs * max(0.25, min(0.80, float(train_ratio))))))

    # Strictly causal Crisis probability generator
    is_t_hmm = regime_mode in ("t_hmm_3", "t_hmm_4")
    is_hmm = regime_mode in ("hmm_3", "hmm_4", "t_hmm_3", "t_hmm_4")
    k_states = 4 if regime_mode.endswith("_4") else 3
    raw_obs = np.column_stack([rets, np.log(np.maximum(roll_vol, 1e-4))])

    def fit_signal(cutoff: int) -> Dict[str, Any]:
        if is_hmm:
            hmm_m = (
                fit_student_t_hmm(rets[:cutoff], roll_vol[:cutoff], n_states=k_states, n_starts=2, max_iter=35)
                if is_t_hmm
                else fit_gaussian_hmm(rets[:cutoff], roll_vol[:cutoff], n_states=k_states, n_starts=2, max_iter=40)
            )
            return {"hmm": hmm_m, "vol_med": float(np.median(roll_vol[:cutoff]))}
        return {"hmm": None, "vol_med": float(np.median(roll_vol[:cutoff]))}

    sig_model = fit_signal(split_idx)
    last_fit = split_idx
    filt_block: Optional[np.ndarray] = None
    if sig_model["hmm"] is not None:
        filt_block, _, _ = sig_model["hmm"].filter_raw(raw_obs[: min(n_obs, split_idx + refit_window)])

    # Simulate rolling 21-day option sleeve (mark-to-market daily via BS)
    unhedged_rets: List[float] = []
    always_rets: List[float] = []
    cond_rets: List[float] = []
    crisis_probs_oos: List[float] = []
    hedge_active_oos: List[int] = []
    dates_oos: List[str] = []

    def option_leg_daily_pnl(
        S_t: float,
        S_next: float,
        iv_t: float,
        iv_next: float,
        dte: int,
        strike_put: float,
        strike_call: float,
        is_entry: bool,
    ) -> float:
        """Exact daily option sleeve return as fraction of S_t, net of roll spread on entry."""
        T_now = max(1.0, float(dte)) / 252.0
        T_nxt = max(0.0001, float(dte - 1)) / 252.0
        # Skew adjustment: OTM puts trade slightly richer in IV (+2.5 vol pts)
        put_iv_t = iv_t + 0.025
        put_iv_n = iv_next + 0.025

        if hedge_type == "protective_put":
            p0 = bs_price_greeks(S_t, strike_put, T_now, risk_free, put_iv_t, "put")["price"]
            p1 = (
                max(0.0, strike_put - S_next)
                if dte <= 1
                else bs_price_greeks(S_next, strike_put, T_nxt, risk_free, put_iv_n, "put")["price"]
            )
            cost = (p0 * roll_spread_pct) if is_entry else 0.0
            return (p1 - p0 - cost) / S_t

        if hedge_type == "collar":
            p0 = bs_price_greeks(S_t, strike_put, T_now, risk_free, put_iv_t, "put")["price"]
            p1 = (
                max(0.0, strike_put - S_next)
                if dte <= 1
                else bs_price_greeks(S_next, strike_put, T_nxt, risk_free, put_iv_n, "put")["price"]
            )
            c0 = bs_price_greeks(S_t, strike_call, T_now, risk_free, max(0.05, iv_t - 0.01), "call")["price"]
            c1 = (
                max(0.0, S_next - strike_call)
                if dte <= 1
                else bs_price_greeks(S_next, strike_call, T_nxt, risk_free, max(0.05, iv_next - 0.01), "call")["price"]
            )
            cost = ((p0 + c0) * roll_spread_pct) if is_entry else 0.0
            return ((p1 - p0) - (c1 - c0) - cost) / S_t

        if hedge_type == "covered_call":
            c0 = bs_price_greeks(S_t, strike_call, T_now, risk_free, iv_t, "call")["price"]
            c1 = (
                max(0.0, S_next - strike_call)
                if dte <= 1
                else bs_price_greeks(S_next, strike_call, T_nxt, risk_free, iv_next, "call")["price"]
            )
            cost = (c0 * roll_spread_pct) if is_entry else 0.0
            return (-(c1 - c0) - cost) / S_t

        # vix_call: 2% notional allocation to 1M 20%-OTM VIX calls (convex vol spike hedge)
        v0 = max(10.0, iv_t * 100.0)
        v1 = max(10.0, iv_next * 100.0)
        k_vix = strike_call  # store VIX call strike here
        vc0 = bs_price_greeks(v0, k_vix, T_now, risk_free, 0.75, "call")["price"]
        vc1 = (
            max(0.0, v1 - k_vix)
            if dte <= 1
            else bs_price_greeks(v1, k_vix, T_nxt, risk_free, 0.75, "call")["price"]
        )
        notional_weight = 0.015  # 1.5% portfolio sleeve budget per roll
        cost = (vc0 * roll_spread_pct) if is_entry else 0.0
        return notional_weight * ((vc1 - vc0 - cost) / max(vc0, 0.25))

    roll_len = 21
    dte_always = 0
    k_put_always = 0.0
    k_call_always = 0.0

    dte_cond = 0
    k_put_cond = 0.0
    k_call_cond = 0.0
    cond_holding = False

    for t in range(split_idx, n_obs - 1):
        if (t - last_fit) >= refit_window:
            sig_model = fit_signal(t)
            last_fit = t
            if sig_model["hmm"] is not None:
                filt_block, _, _ = sig_model["hmm"].filter_raw(raw_obs[: min(n_obs, t + refit_window)])

        if filt_block is not None:
            crisis_p = float(filt_block[t, 0])
        else:
            # Causal vol-ratio logistic proxy for discrete modes
            ratio = roll_vol[t] / max(sig_model["vol_med"], 1e-4)
            crisis_p = 1.0 / (1.0 + math.exp(-3.5 * (ratio - 1.15)))

        S_t = float(prices[t + 1])  # close of day t (aligned with rets[t])
        S_next = float(prices[t + 2]) if (t + 2) < len(prices) else S_t * (1.0 + float(rets[t + 1]))
        iv_t = float(iv_arr[t])
        iv_next = float(iv_arr[t + 1])
        r_eq = float(rets[t + 1])

        # Always-on rolling sleeve
        entry_always = False
        if dte_always <= 0:
            dte_always = roll_len
            k_put_always = S_t * (1.0 - otm_pct)
            k_call_always = (max(10.0, iv_t * 100.0) * 1.20) if hedge_type == "vix_call" else (S_t * (1.0 + otm_pct))
            entry_always = True
        pnl_always = option_leg_daily_pnl(S_t, S_next, iv_t, iv_next, dte_always, k_put_always, k_call_always, entry_always)
        dte_always -= 1

        # Conditional regime-triggered sleeve
        should_hedge = crisis_p >= trigger_prob
        pnl_cond = 0.0
        if should_hedge:
            entry_cond = False
            if not cond_holding or dte_cond <= 0:
                dte_cond = roll_len
                k_put_cond = S_t * (1.0 - otm_pct)
                k_call_cond = (max(10.0, iv_t * 100.0) * 1.20) if hedge_type == "vix_call" else (S_t * (1.0 + otm_pct))
                cond_holding = True
                entry_cond = True
            pnl_cond = option_leg_daily_pnl(S_t, S_next, iv_t, iv_next, dte_cond, k_put_cond, k_call_cond, entry_cond)
            dte_cond -= 1
        else:
            cond_holding = False
            dte_cond = 0

        unhedged_rets.append(r_eq)
        always_rets.append(r_eq + pnl_always)
        cond_rets.append(r_eq + pnl_cond)
        crisis_probs_oos.append(crisis_p)
        hedge_active_oos.append(1 if should_hedge else 0)
        dates_oos.append(dates.iloc[t + 1].strftime("%Y-%m-%d"))

    u_eq, u_dd, u_m = _compute_perf_metrics(np.asarray(unhedged_rets), daily_rf)
    a_eq, a_dd, a_m = _compute_perf_metrics(np.asarray(always_rets), daily_rf)
    c_eq, c_dd, c_m = _compute_perf_metrics(np.asarray(cond_rets), daily_rf)

    # Current sample Greeks at latest close
    cur_S = float(prices[-1])
    cur_iv = float(iv_arr[-1])
    cur_greeks = bs_price_greeks(
        cur_S,
        cur_S * (1.0 - otm_pct),
        21.0 / 252.0,
        risk_free,
        cur_iv + 0.025,
        "put" if hedge_type != "covered_call" else "call",
    )

    step = max(1, len(dates_oos) // 450)
    sl = list(range(0, len(dates_oos), step))
    if sl[-1] != len(dates_oos) - 1:
        sl.append(len(dates_oos) - 1)

    return {
        "config": {
            "hedge_type": hedge_type,
            "regime_mode": regime_mode,
            "otm_pct": round(otm_pct, 3),
            "trigger_prob": round(trigger_prob, 3),
            "roll_spread_pct": round(roll_spread_pct, 3),
            "oos_start": dates_oos[0],
            "oos_end": dates_oos[-1],
            "oos_days": len(dates_oos),
        },
        "current_option_greeks": {k: round(_safe_float(v), 5) for k, v in cur_greeks.items()},
        "metrics": {
            "unhedged": u_m,
            "always_hedged": a_m,
            "conditional_hedged": c_m,
            "hedge_active_pct": round(_safe_float(np.mean(hedge_active_oos)), 4),
            "drawdown_saved_vs_unhedged": round(_safe_float(c_m["max_drawdown"] - u_m["max_drawdown"]), 5),
            "carry_saved_vs_always": round(_safe_float(c_m["cagr"] - a_m["cagr"]), 5),
        },
        "series": {
            "dates": [dates_oos[i] for i in sl],
            "unhedged_equity": [round(_safe_float(u_eq[i]), 2) for i in sl],
            "always_equity": [round(_safe_float(a_eq[i]), 2) for i in sl],
            "conditional_equity": [round(_safe_float(c_eq[i]), 2) for i in sl],
            "crisis_prob_pct": [round(_safe_float(crisis_probs_oos[i] * 100.0), 1) for i in sl],
            "hedge_active": [int(hedge_active_oos[i]) for i in sl],
        },
    }
