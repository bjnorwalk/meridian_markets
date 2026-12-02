"""
hsmm.py
-------

Phase 6 (v4.0) Frontier Econometric Modules:
1. Hidden Semi-Markov Model (HSMM) explicit duration distributions (Negative Binomial /
   shifted Poisson) and age-dependent exit hazard curves h_k(d) = P(D = d | D >= d)
2. Adams & MacKay (2007) Bayesian Online Changepoint Detection (BOCPD) with
   Normal-Inverse-Gamma conjugate Student-t predictive likelihood (strictly causal)
3. Regime-Switching GARCH(1,1) + Student-t Copula Multi-Asset Monte Carlo
4. Weekly x Daily Hierarchical Regime Matrix
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cross_market import align_datasets
from model import MarkovChain, build_chain_from_dataframe


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


# ---------------- 1. HSMM Explicit Duration & Hazard Analysis ----------------

def _fit_shifted_duration_pmf(durations: Sequence[int], max_dur: int = 40) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit a shifted Negative-Binomial (or shifted Poisson if underdispersed) PMF on durations >= 1."""
    d_grid = np.arange(1, max_dur + 1, dtype=int)
    if not durations:
        pmf = np.full(max_dur, 1.0 / max_dur)
        return pmf, {"family": "uniform", "mean": float(max_dur / 2.0), "std": 0.0}

    arr = np.asarray(durations, dtype=float)
    mean_d = float(arr.mean())
    var_d = float(arr.var(ddof=1)) if len(arr) > 1 else 0.0
    shifted_mean = max(0.05, mean_d - 1.0)

    # Shifted Negative Binomial when overdispersed (var > shifted_mean),
    # Shifted Poisson / sharp Gaussian-discrete when concentrated around a fixed duration
    pmf = np.zeros(max_dur, dtype=float)
    if var_d <= 0.35 * max(shifted_mean, 1.0):
        # Concentrated duration (e.g. semi-periodic / fixed-length blocks) -> sharp discrete kernel + Poisson blend
        sigma = max(0.75, math.sqrt(max(var_d, 0.25)))
        raw = np.exp(-0.5 * ((d_grid - mean_d) / sigma) ** 2)
        pmf = raw / raw.sum()
        family = "concentrated_semi_markov"
    elif var_d > shifted_mean * 1.15:
        # Negative binomial on k = d - 1 >= 0
        r_param = max(0.3, (shifted_mean ** 2) / max(var_d - shifted_mean, 1e-4))
        p_param = r_param / (r_param + shifted_mean)
        for idx, d in enumerate(d_grid):
            k = int(d - 1)
            log_p = (
                math.lgamma(k + r_param)
                - math.lgamma(k + 1)
                - math.lgamma(r_param)
                + r_param * math.log(p_param)
                + k * math.log(max(1.0 - p_param, 1e-12))
            )
            pmf[idx] = math.exp(log_p)
        pmf /= max(pmf.sum(), 1e-12)
        family = "neg_binomial"
    else:
        # Shifted Poisson on k = d - 1 >= 0
        lam = shifted_mean
        for idx, d in enumerate(d_grid):
            k = int(d - 1)
            pmf[idx] = math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))
        pmf /= max(pmf.sum(), 1e-12)
        family = "shifted_poisson"

    return pmf, {
        "family": family,
        "mean": round(mean_d, 2),
        "std": round(math.sqrt(max(var_d, 0.0)), 2),
        "n_segments": int(len(arr)),
    }


def analyze_hsmm_durations(
    state_sequence: Sequence[str],
    state_names: Sequence[str],
    state_colors: Optional[Dict[str, str]] = None,
    max_dur: int = 35,
) -> Dict[str, Any]:
    """Fit HSMM explicit duration PMFs and age-dependent exit hazard curves per regime."""
    if not state_sequence:
        return {"days": list(range(1, max_dur + 1)), "states": []}

    segments: Dict[str, List[int]] = {s: [] for s in state_names}
    cur = state_sequence[0]
    run = 1
    for s in state_sequence[1:]:
        if s == cur:
            run += 1
        else:
            if cur in segments:
                segments[cur].append(run)
            cur = s
            run = 1
    if cur in segments:
        segments[cur].append(run)

    # Active current run length at the tail
    current_state = state_sequence[-1]
    current_age = run

    out_states: List[Dict[str, Any]] = []
    for name in state_names:
        durs = segments.get(name, [])
        pmf, params = _fit_shifted_duration_pmf(durs, max_dur=max_dur)
        # Survival S(d) = P(D >= d) = sum_{u >= d} pmf(u); hazard h(d) = pmf(d) / S(d)
        survival = np.cumsum(pmf[::-1])[::-1]
        hazard = np.where(survival > 1e-9, pmf / np.maximum(survival, 1e-9), 1.0)
        hazard = np.clip(hazard, 0.0, 1.0)

        # Peak modal duration (where PMF peaks — strongest expected exit age)
        peak_dur_day = int(np.argmax(pmf) + 1)
        # Hazard trend: compare late hazard (near modal/mean age) vs day-1 hazard
        ref_idx = min(max_dur - 1, max(1, int(round(params["mean"])) - 1))
        hazard_slope = float(hazard[ref_idx] - hazard[0])

        out_states.append(
            {
                "name": name,
                "color": (state_colors or {}).get(name, "#b9d2f2"),
                "family": params["family"],
                "mean_duration": params["mean"],
                "std_duration": params["std"],
                "n_segments": params.get("n_segments", 0),
                "peak_exit_day": peak_dur_day,
                "day1_hazard": round(_safe_float(hazard[0]), 4),
                "modal_hazard": round(_safe_float(hazard[peak_dur_day - 1]), 4),
                "aging_effect": "Increasing Hazard (Aging)" if hazard_slope > 0.04 else ("Sticky / Decreasing" if hazard_slope < -0.04 else "Near-Memoryless"),
                "pmf": [round(_safe_float(v), 5) for v in pmf],
                "hazard": [round(_safe_float(v), 5) for v in hazard],
            }
        )

    return {
        "days": list(range(1, max_dur + 1)),
        "current_state": current_state,
        "current_age": int(current_age),
        "states": out_states,
    }


# ---------------- 2. Bayesian Online Changepoint Detection (BOCPD) ----------------

def run_bocpd(
    returns: np.ndarray,
    dates: Optional[Sequence[Any]] = None,
    hazard_lambda: float = 80.0,
    max_run_len: int = 220,
) -> Dict[str, Any]:
    """Strictly causal Adams & MacKay (2007) Bayesian Online Changepoint Detection.

    Uses Normal-Inverse-Gamma conjugate prior with exact Student-t predictive density
    on daily returns so volatility/mean shifts reset the run-length distribution immediately.
    """
    x_arr = np.asarray(returns, dtype=float)
    T = len(x_arr)
    if T < 10:
        return {"dates": [], "map_run_length": [], "cp_prob": [], "breakpoints": []}

    # Fixed data-independent prior (essential for strict 1e-9 causal truncation invariance!)
    mu0 = 0.0
    kappa0 = 0.2
    alpha0 = 1.5
    beta0 = 0.00015  # ~1.0% daily vol prior scale
    h = 1.0 / max(10.0, float(hazard_lambda))

    # Active run-length posterior & sufficient stats arrays (capped at max_run_len for O(T * R) speed)
    R = np.array([1.0], dtype=float)
    mu = np.array([mu0], dtype=float)
    kappa = np.array([kappa0], dtype=float)
    alpha = np.array([alpha0], dtype=float)
    beta = np.array([beta0], dtype=float)

    map_rl = np.zeros(T, dtype=int)
    cp_prob = np.zeros(T, dtype=float)
    breakpoints: List[Dict[str, Any]] = []

    for t in range(T):
        x = float(x_arr[t])
        # Exact Student-t predictive log-density for each candidate run length
        df = 2.0 * alpha
        scale_sq = (beta * (kappa + 1.0)) / (alpha * kappa)
        z_sq = ((x - mu) ** 2) / np.maximum(scale_sq, 1e-12)

        # Vectorized log Student-t density via lgamma
        log_pred = np.array(
            [
                math.lgamma(0.5 * (df[i] + 1.0))
                - math.lgamma(0.5 * df[i])
                - 0.5 * math.log(df[i] * math.pi * max(scale_sq[i], 1e-12))
                - 0.5 * (df[i] + 1.0) * math.log1p(z_sq[i] / df[i])
                for i in range(len(R))
            ],
            dtype=float,
        )
        max_lp = float(np.max(log_pred))
        pred = np.exp(log_pred - max_lp)

        # Growth probabilities (r -> r + 1) and changepoint probability (r -> 0)
        growth = R * pred * (1.0 - h)
        cp = float(np.sum(R * pred * h))

        new_R = np.empty(min(len(R) + 1, max_run_len), dtype=float)
        new_R[0] = cp
        keep = len(new_R) - 1
        new_R[1:] = growth[:keep]
        norm = float(new_R.sum())
        if norm > 0:
            new_R /= norm
        else:
            new_R[:] = 0.0
            new_R[0] = 1.0

        # Update conjugate Normal-Inverse-Gamma sufficient statistics
        new_kappa = np.empty(len(new_R), dtype=float)
        new_mu = np.empty(len(new_R), dtype=float)
        new_alpha = np.empty(len(new_R), dtype=float)
        new_beta = np.empty(len(new_R), dtype=float)

        new_kappa[0] = kappa0
        new_mu[0] = mu0
        new_alpha[0] = alpha0
        new_beta[0] = beta0

        k_prev = kappa[:keep]
        m_prev = mu[:keep]
        a_prev = alpha[:keep]
        b_prev = beta[:keep]

        new_kappa[1:] = k_prev + 1.0
        new_mu[1:] = (k_prev * m_prev + x) / (k_prev + 1.0)
        new_alpha[1:] = a_prev + 0.5
        new_beta[1:] = b_prev + 0.5 * (k_prev * ((x - m_prev) ** 2)) / (k_prev + 1.0)

        R, kappa, mu, alpha, beta = new_R, new_kappa, new_mu, new_alpha, new_beta

        map_rl[t] = int(np.argmax(R))
        # Probability that a structural break occurred within the last 5 trading days
        short_mass = float(np.sum(R[: min(6, len(R))]))
        cp_prob[t] = short_mass

        if t >= 15 and map_rl[t] <= 3 and map_rl[t - 1] >= 12:
            d_str = (
                dates[t].strftime("%Y-%m-%d")
                if (dates is not None and hasattr(dates[t], "strftime"))
                else (str(dates[t]) if dates is not None else str(t))
            )
            breakpoints.append(
                {
                    "index": int(t),
                    "date": d_str,
                    "prev_run_length": int(map_rl[t - 1]),
                    "cp_prob": round(_safe_float(short_mass), 4),
                    "return_pct": round(_safe_float(x * 100.0), 2),
                }
            )

    stride = max(1, T // 350)
    sl = list(range(0, T, stride))
    if sl[-1] != T - 1:
        sl.append(T - 1)

    date_strs = [
        (dates[i].strftime("%Y-%m-%d") if (dates is not None and hasattr(dates[i], "strftime")) else str(i))
        for i in sl
    ]

    return {
        "hazard_lambda": float(hazard_lambda),
        "dates": date_strs,
        "map_run_length": [int(map_rl[i]) for i in sl],
        "cp_prob": [round(_safe_float(cp_prob[i]), 4) for i in sl],
        "current_run_length": int(map_rl[-1]),
        "current_cp_prob": round(_safe_float(cp_prob[-1]), 4),
        "breakpoints": breakpoints[-12:],
        "full_cp_prob": cp_prob,  # internal numpy array stripped before JSON if needed
    }


# ---------------- 3. MS-GARCH(1,1) + Student-t Copula Multi-Asset Monte Carlo ----------------

def run_copula_msgarch_mc(
    datasets: Dict[str, Tuple[pd.DataFrame, str]],
    reference_id: str,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    horizon: int = 30,
    n_paths: int = 500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Multi-asset Regime-Switching GARCH(1,1) + Student-t Copula Monte Carlo.

    In Crisis/Bear states, lower copula degrees of freedom (nu=4) induce realistic
    left-tail correlation tightening across assets; in Bull states, nu=20 keeps tails mild.
    """
    merged, ids, names = align_datasets(datasets, min_overlap=60)
    if reference_id not in ids:
        reference_id = ids[0]
    ref_df = pd.DataFrame({"observation_date": merged["observation_date"], "value": merged[reference_id]})
    chain = build_chain_from_dataframe(ref_df, regime_mode=regime_mode, threshold=threshold)

    M = len(ids)
    K = len(chain.states)
    ret_mat = np.column_stack([merged[aid].pct_change().iloc[1:].to_numpy(dtype=float) for aid in ids])
    seq_idx = np.array([chain.state_index(s) for s in chain.state_sequence], dtype=int)

    # Per-regime means, GARCH unconditional vols, and Cholesky correlation factors
    mu_k = np.zeros((K, M), dtype=float)
    vol_k = np.zeros((K, M), dtype=float)
    chol_k: List[np.ndarray] = []
    nu_k = np.linspace(4.0, 20.0, K)  # Tight tail dependence in stress (k=0), calm in bull (k=K-1)

    global_vol = np.maximum(ret_mat.std(axis=0, ddof=1), 1e-4)
    global_corr = np.corrcoef(ret_mat, rowvar=False)
    global_corr = np.where(np.isfinite(global_corr), global_corr, np.eye(M))

    for k in range(K):
        sub = ret_mat[seq_idx == k]
        if sub.shape[0] >= M + 5:
            mu_k[k] = sub.mean(axis=0)
            vol_k[k] = np.maximum(sub.std(axis=0, ddof=1), 1e-4)
            c_mat = np.corrcoef(sub, rowvar=False)
            c_mat = np.where(np.isfinite(c_mat), c_mat, global_corr)
        else:
            mu_k[k] = ret_mat.mean(axis=0)
            vol_k[k] = global_vol
            c_mat = global_corr
        c_mat = 0.5 * (c_mat + c_mat.T)
        np.fill_diagonal(c_mat, 1.0)
        # Shrink slightly for guaranteed PSD Cholesky
        c_mat = 0.92 * c_mat + 0.08 * np.eye(M)
        chol_k.append(np.linalg.cholesky(c_mat))

    horizon = max(5, min(126, int(horizon)))
    n_paths = max(100, min(2000, int(n_paths)))
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(chain.transition_matrix, axis=1)
    cdf[:, -1] = 1.0

    start_idx = chain.state_index(chain.metadata["current_state"])
    cur_states = np.full(n_paths, start_idx, dtype=int)
    # Equal-weight multi-asset basket starting at $10,000
    w_basket = np.full(M, 1.0 / M, dtype=float)
    eq_paths = np.empty((n_paths, horizon + 1), dtype=float)
    eq_paths[:, 0] = 10000.0

    # GARCH(1,1) state variance recursion per path & asset
    alpha_g, beta_g = 0.08, 0.86
    var_t = np.tile(vol_k[start_idx] ** 2, (n_paths, 1))
    prev_eps_sq = var_t.copy()

    for t in range(1, horizon + 1):
        u = rng.random(n_paths)
        nxt_states = np.minimum((u[:, None] > cdf[cur_states]).sum(axis=1), K - 1)

        step_asset_rets = np.empty((n_paths, M), dtype=float)
        for k in range(K):
            mask = nxt_states == k
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            omega = (1.0 - alpha_g - beta_g) * (vol_k[k] ** 2)
            var_k_next = np.maximum(omega[None, :] + alpha_g * prev_eps_sq[mask] + beta_g * var_t[mask], 1e-8)
            var_t[mask] = var_k_next

            # Student-t copula shock: Z_t = (Z @ L^T) / sqrt(chi2(nu)/nu) scaled to unit variance
            z_norm = rng.standard_normal((cnt, M)) @ chol_k[k].T
            nu = float(nu_k[k])
            chi = rng.chisquare(nu, size=(cnt, 1)) / nu
            scale_unit = math.sqrt((nu - 2.0) / nu)
            t_shock = (z_norm / np.sqrt(np.maximum(chi, 1e-6))) * scale_unit

            eps = t_shock * np.sqrt(var_k_next)
            prev_eps_sq[mask] = eps ** 2
            step_asset_rets[mask] = mu_k[k][None, :] + eps

        port_r = step_asset_rets @ w_basket
        eq_paths[:, t] = eq_paths[:, t - 1] * np.maximum(0.05, 1.0 + port_r)
        cur_states = nxt_states

    pcts = np.percentile(eq_paths, [5, 10, 50, 90, 95], axis=0)
    term_ret = (eq_paths[:, -1] / 10000.0) - 1.0
    var95 = float(np.percentile(term_ret, 5))
    cvar95 = float(term_ret[term_ret <= var95].mean()) if np.any(term_ret <= var95) else var95

    return {
        "assets": [{"id": aid, "name": names[aid]} for aid in ids],
        "horizon": horizon,
        "n_paths": n_paths,
        "days": list(range(0, horizon + 1)),
        "bands": {
            "p5": [round(_safe_float(v), 2) for v in pcts[0]],
            "p10": [round(_safe_float(v), 2) for v in pcts[1]],
            "p50": [round(_safe_float(v), 2) for v in pcts[2]],
            "p90": [round(_safe_float(v), 2) for v in pcts[3]],
            "p95": [round(_safe_float(v), 2) for v in pcts[4]],
        },
        "summary": {
            "median_value": round(_safe_float(np.median(eq_paths[:, -1])), 2),
            "expected_return": round(_safe_float(term_ret.mean()), 5),
            "prob_positive": round(_safe_float(np.mean(term_ret > 0)), 4),
            "var_95": round(_safe_float(var95), 5),
            "cvar_95": round(_safe_float(cvar95), 5),
            "crisis_copula_nu": round(float(nu_k[0]), 1),
            "calm_copula_nu": round(float(nu_k[-1]), 1),
        },
    }


# ---------------- 4. Weekly x Daily Hierarchical Regime Matrix ----------------

def compute_hierarchical_regimes(chain: MarkovChain) -> Dict[str, Any]:
    """Couple weekly macro trend regimes (Bear/Sideways/Bull) with daily tactical states."""
    if chain.source_df is None or len(chain.returns) < 30:
        return {"weekly_states": [], "daily_states": [], "matrix": []}

    df = chain.source_df.copy().set_index("observation_date")
    weekly = df["value"].resample("W-FRI").last().dropna()
    w_ret = weekly.pct_change().dropna()
    w_labels: Dict[pd.Timestamp, str] = {}
    for dt, r in w_ret.items():
        if r > 0.008:
            w_labels[dt] = "Weekly Bull"
        elif r < -0.008:
            w_labels[dt] = "Weekly Bear"
        else:
            w_labels[dt] = "Weekly Neutral"

    w_names = ["Weekly Bear", "Weekly Neutral", "Weekly Bull"]
    d_names = [s.name for s in chain.states]
    w_map = {n: i for i, n in enumerate(w_names)}
    d_map = {n: i for i, n in enumerate(d_names)}
    counts = np.zeros((len(w_names), len(d_names)), dtype=int)

    w_dates = sorted(w_labels.keys())
    if not w_dates:
        return {"weekly_states": w_names, "daily_states": d_names, "matrix": []}

    w_idx = 0
    for d_dt, d_st in zip(chain.return_dates, chain.state_sequence):
        while w_idx + 1 < len(w_dates) and w_dates[w_idx + 1] <= d_dt:
            w_idx += 1
        w_st = w_labels[w_dates[w_idx]]
        counts[w_map[w_st], d_map[d_st]] += 1

    probs = np.zeros_like(counts, dtype=float)
    row_sums = counts.sum(axis=1)
    for i in range(len(w_names)):
        if row_sums[i] > 0:
            probs[i] = counts[i] / row_sums[i]

    return {
        "weekly_states": w_names,
        "daily_states": d_names,
        "counts": counts.tolist(),
        "probs": [[round(_safe_float(v), 4) for v in row] for row in probs],
    }
