"""
cross_market.py
---------------

Phase 2 Cross-Market & Exogenous Macro-Conditioned Markov Intelligence:
- Multi-asset date inner-join alignment
- Regime-conditioned correlation matrices (Bull vs Bear vs Shift Delta)
- Lead-lag Cross-Markov lift & mutual information I(S_driver_t; S_target_{t+lag})
- Inhomogeneous (macro-conditioned) multinomial logistic transition model
  P(S_{t+1} = j | S_t = i, z_t) = softmax_j(b_{i,j,0} + b_{i,j,1} * z_t)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from model import build_chain_from_dataframe, classify_series


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def align_datasets(
    datasets: Dict[str, Tuple[pd.DataFrame, str]],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_overlap: int = 40,
) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    """Inner-join multiple price DataFrames on observation_date."""
    if len(datasets) < 2:
        raise ValueError("Select at least 2 datasets for cross-market analysis.")

    ids = list(datasets.keys())
    names = {ds_id: datasets[ds_id][1] for ds_id in ids}

    merged: Optional[pd.DataFrame] = None
    for ds_id in ids:
        df = datasets[ds_id][0][["observation_date", "value"]].copy()
        df = df.rename(columns={"value": ds_id})
        if merged is None:
            merged = df
        else:
            merged = pd.merge(merged, df, on="observation_date", how="inner")

    assert merged is not None
    if start_date:
        merged = merged[merged["observation_date"] >= pd.to_datetime(start_date)]
    if end_date:
        merged = merged[merged["observation_date"] <= pd.to_datetime(end_date)]
    merged = merged.sort_values("observation_date").reset_index(drop=True)

    if len(merged) < min_overlap:
        raise ValueError(
            f"Only {len(merged)} overlapping trading days across selected series; at least {min_overlap} required."
        )
    return merged, ids, names


def _safe_corr_matrix(ret_matrix: np.ndarray) -> np.ndarray:
    """Compute guaranteed symmetric correlation matrix with 1.0 diagonal and [-1, 1] bounds."""
    M = ret_matrix.shape[1]
    if ret_matrix.shape[0] < 3:
        return np.eye(M, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(ret_matrix, rowvar=False)
    if C.ndim == 0:
        C = np.array([[1.0]])
    C = np.where(np.isfinite(C), C, 0.0)
    C = 0.5 * (C + C.T)
    C = np.clip(C, -1.0, 1.0)
    np.fill_diagonal(C, 1.0)
    return C


def compute_lead_lag_mi(
    driver_seq: Sequence[str],
    target_seq: Sequence[str],
    driver_states: Sequence[str],
    target_states: Sequence[str],
    lags: Sequence[int] = (1, 2, 3, 5),
) -> List[Dict[str, Any]]:
    """Compute mutual information (bits) and max conditional lift for each lag l."""
    T = min(len(driver_seq), len(target_seq))
    d_map = {s: i for i, s in enumerate(driver_states)}
    t_map = {s: i for i, s in enumerate(target_states)}
    nd, nt = len(driver_states), len(target_states)

    out: List[Dict[str, Any]] = []
    for lag in lags:
        if T <= lag + 10:
            continue
        joint = np.zeros((nd, nt), dtype=float)
        for t in range(T - lag):
            i = d_map[driver_seq[t]]
            j = t_map[target_seq[t + lag]]
            joint[i, j] += 1.0
        total = joint.sum()
        if total <= 0:
            continue

        p_xy = joint / total
        p_x = p_xy.sum(axis=1)
        p_y = p_xy.sum(axis=0)

        mi = 0.0
        best_lift = 0.0
        best_pair = ""
        best_cond_prob = 0.0
        for i in range(nd):
            for j in range(nt):
                if p_xy[i, j] > 1e-12 and p_x[i] > 1e-12 and p_y[j] > 1e-12:
                    mi += p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i] * p_y[j]))
                    cond = p_xy[i, j] / p_x[i]
                    lift = cond - p_y[j]
                    if abs(lift) > abs(best_lift):
                        best_lift = lift
                        best_cond_prob = cond
                        best_pair = f"{driver_states[i]} → {target_states[j]}"

        out.append(
            {
                "lag": int(lag),
                "mutual_info_bits": round(_safe_float(max(0.0, mi)), 5),
                "max_lift": round(_safe_float(best_lift), 4),
                "best_pair": best_pair,
                "best_cond_prob": round(_safe_float(best_cond_prob), 4),
            }
        )
    return out


def compute_cross_market_analysis(
    datasets: Dict[str, Tuple[pd.DataFrame, str]],
    reference_id: str,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Run regime-conditioned correlations and lead-lag cross-Markov analysis."""
    if reference_id not in datasets:
        reference_id = next(iter(datasets.keys()))

    merged, ids, names = align_datasets(datasets, start_date=start_date, end_date=end_date, min_overlap=40)
    ref_df = pd.DataFrame({"observation_date": merged["observation_date"], "value": merged[reference_id]})
    ref_chain = build_chain_from_dataframe(ref_df, regime_mode=regime_mode, threshold=threshold)
    ref_states = [s.name for s in ref_chain.states]

    # Aligned daily returns for all assets (length = len(merged) - 1 == len(ref_chain.state_sequence))
    ret_cols = [merged[ds_id].pct_change().iloc[1:].to_numpy(dtype=float) for ds_id in ids]
    ret_mat = np.column_stack(ret_cols)
    overall_corr = _safe_corr_matrix(ret_mat)

    regime_corrs: Dict[str, Any] = {}
    for st in ref_chain.states:
        mask = np.array([s == st.name for s in ref_chain.state_sequence], dtype=bool)
        count = int(mask.sum())
        corr_m = _safe_corr_matrix(ret_mat[mask]) if count >= 5 else overall_corr.copy()
        regime_corrs[st.name] = {
            "count": count,
            "color": st.color,
            "short_name": st.short_name,
            "matrix": [[round(_safe_float(v), 4) for v in row] for row in corr_m],
        }

    # Bear vs Bull correlation shift (lowest-order regime minus highest-order regime)
    bear_name = ref_chain.states[0].name
    bull_name = ref_chain.states[-1].name
    bear_mat = np.asarray(regime_corrs[bear_name]["matrix"], dtype=float)
    bull_mat = np.asarray(regime_corrs[bull_name]["matrix"], dtype=float)
    delta_mat = bear_mat - bull_mat
    np.fill_diagonal(delta_mat, 0.0)

    # Lead-lag cross-Markov lift for each companion asset -> reference_id
    # Use fast discrete classification for companion drivers if HMM selected
    driver_mode = regime_mode if regime_mode in ("returns_3", "returns_5", "volatility_4") else "returns_3"
    lead_lag: List[Dict[str, Any]] = []
    for ds_id in ids:
        if ds_id == reference_id:
            continue
        drv_df = pd.DataFrame({"observation_date": merged["observation_date"], "value": merged[ds_id]})
        drv_states_obj, drv_seq, _, _, _, _, _, _ = classify_series(
            drv_df, regime_mode=driver_mode, threshold=threshold
        )
        drv_names = [s.name for s in drv_states_obj]
        lag_stats = compute_lead_lag_mi(drv_seq, ref_chain.state_sequence, drv_names, ref_states, lags=(1, 2, 3, 5))
        best_lag = max(lag_stats, key=lambda x: x["mutual_info_bits"]) if lag_stats else None
        lead_lag.append(
            {
                "driver_id": ds_id,
                "driver_name": names[ds_id],
                "target_id": reference_id,
                "target_name": names[reference_id],
                "lags": lag_stats,
                "best_lag": best_lag,
            }
        )

    lead_lag.sort(
        key=lambda x: x["best_lag"]["mutual_info_bits"] if x["best_lag"] else 0.0,
        reverse=True,
    )

    return {
        "reference_id": reference_id,
        "reference_name": names[reference_id],
        "regime_mode": regime_mode,
        "overlap_days": int(len(merged)),
        "start_date": merged["observation_date"].iloc[0].strftime("%Y-%m-%d"),
        "end_date": merged["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
        "assets": [{"id": ds_id, "name": names[ds_id]} for ds_id in ids],
        "states": [
            {"name": s.name, "short_name": s.short_name, "color": s.color} for s in ref_chain.states
        ],
        "overall_corr": [[round(_safe_float(v), 4) for v in row] for row in overall_corr],
        "regime_corrs": regime_corrs,
        "corr_delta": {
            "from_regime": bear_name,
            "to_regime": bull_name,
            "matrix": [[round(_safe_float(v), 4) for v in row] for row in delta_mat],
        },
        "lead_lag": lead_lag,
    }


def _fit_row_multinomial_logistic(
    z_vals: np.ndarray,
    y_next: np.ndarray,
    n_classes: int,
    reg: float = 1.5,
    n_steps: int = 120,
    lr: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized softmax P(y=j | z) = softmax(b0[j] + b1[j] * z) cleanly in NumPy."""
    N = len(z_vals)
    b0 = np.zeros(n_classes, dtype=float)
    b1 = np.zeros(n_classes, dtype=float)
    if N < 5:
        return b0, b1

    # Initialize intercepts at empirical log-frequencies
    counts = np.bincount(y_next, minlength=n_classes).astype(float) + 0.5
    b0 = np.log(counts / counts.sum())
    b0 -= b0.mean()

    Y_onehot = np.zeros((N, n_classes), dtype=float)
    Y_onehot[np.arange(N), y_next] = 1.0

    for _ in range(n_steps):
        logits = b0[None, :] + z_vals[:, None] * b1[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        diff = (probs - Y_onehot) / N
        grad_b0 = diff.sum(axis=0) + (reg / N) * b0
        grad_b1 = (diff * z_vals[:, None]).sum(axis=0) + (reg / N) * b1
        b0 -= lr * grad_b0
        b1 -= lr * grad_b1
        b0 -= b0.mean()
        b1 -= b1.mean()

    return b0, b1


def evaluate_macro_matrix(intercepts: np.ndarray, slopes: np.ndarray, z: float) -> np.ndarray:
    """Evaluate K x K stochastic matrix at standardized macro stress level z."""
    logits = intercepts + z * slopes
    logits -= logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    P = exp_l / exp_l.sum(axis=1, keepdims=True)
    return P


def compute_macro_conditioned_transitions(
    ref_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    ref_name: str = "S&P 500",
    macro_name: str = "VIX",
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    z_levels: Sequence[float] = (-1.0, 0.0, 2.0),
) -> Dict[str, Any]:
    """Fit exogenous macro-conditioned transition probabilities P(S_{t+1} | S_t, z_t)."""
    merged, _, _ = align_datasets(
        {"ref": (ref_df, ref_name), "macro": (macro_df, macro_name)},
        start_date=start_date,
        end_date=end_date,
        min_overlap=40,
    )
    ref_aligned = pd.DataFrame({"observation_date": merged["observation_date"], "value": merged["ref"]})
    chain = build_chain_from_dataframe(ref_aligned, regime_mode=regime_mode, threshold=threshold)
    n_states = len(chain.states)
    idx_map = {s.name: i for i, s in enumerate(chain.states)}
    seq_idx = np.array([idx_map[s] for s in chain.state_sequence], dtype=int)

    macro_vals = merged["macro"].iloc[1:].to_numpy(dtype=float)
    m_mean = float(macro_vals.mean())
    m_std = max(float(macro_vals.std()), 1e-6)
    z_all = np.clip((macro_vals - m_mean) / m_std, -4.0, 4.0)

    intercepts = np.zeros((n_states, n_states), dtype=float)
    slopes = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        mask = seq_idx[:-1] == i
        z_i = z_all[:-1][mask]
        y_i = seq_idx[1:][mask]
        b0, b1 = _fit_row_multinomial_logistic(z_i, y_i, n_states)
        intercepts[i] = b0
        slopes[i] = b1

    scenarios: Dict[str, Any] = {}
    for z in z_levels:
        P_z = evaluate_macro_matrix(intercepts, slopes, float(z))
        key = f"z_{z:+.1f}"
        scenarios[key] = {
            "z": float(z),
            "macro_level": round(m_mean + float(z) * m_std, 2),
            "matrix": [[round(_safe_float(v), 5) for v in row] for row in P_z],
        }

    return {
        "ref_name": ref_name,
        "macro_name": macro_name,
        "macro_mean": round(m_mean, 2),
        "macro_std": round(m_std, 2),
        "current_macro": round(float(macro_vals[-1]), 2),
        "current_z": round(float(z_all[-1]), 2),
        "states": [{"name": s.name, "short_name": s.short_name, "color": s.color} for s in chain.states],
        "intercepts": [[round(_safe_float(v), 5) for v in row] for row in intercepts],
        "slopes": [[round(_safe_float(v), 5) for v in row] for row in slopes],
        "scenarios": scenarios,
    }
