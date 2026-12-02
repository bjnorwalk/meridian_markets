"""
drift_monitor.py
----------------

Phase 8 (v5.0) Live Model-Drift & Calibration Monitor:
- Out-of-sample multi-class Brier Score (vs uniform & stationary baselines)
- 10-bin Calibration Curve (predicted next-day transition probability vs realized frequency)
- Population Stability Index (PSI) comparing recent 63-day return & volatility
  distributions against historical training baseline
- Automatic drift health classification: HEALTHY / WATCH / RECALIBRATE
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from model import MarkovChain, compute_transition_matrix


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index between baseline `expected` and recent `actual` arrays."""
    if len(expected) < 20 or len(actual) < 10:
        return 0.0
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(expected, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate edges cleanly
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    e_cnt, _ = np.histogram(expected, bins=edges)
    a_cnt, _ = np.histogram(actual, bins=edges)
    e_pct = np.maximum(e_cnt / max(len(expected), 1), 1e-4)
    a_pct = np.maximum(a_cnt / max(len(actual), 1), 1e-4)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_drift_diagnostics(chain: MarkovChain, recent_window: int = 63) -> Dict[str, Any]:
    """Compute OOS Brier score, calibration curve, and return/volatility PSI drift."""
    T = len(chain.returns)
    K = len(chain.states)
    if T < 80:
        return {
            "status": "INSUFFICIENT_DATA",
            "brier_score": 0.0,
            "brier_skill_score": 0.0,
            "return_psi": 0.0,
            "vol_psi": 0.0,
            "calibration": [],
        }

    split = max(40, T - max(recent_window, int(T * 0.25)))
    P_train, _, _ = compute_transition_matrix(chain.state_sequence[:split], chain.state_names, chain.returns[:split])
    idx_map = {s.name: i for i, s in enumerate(chain.states)}
    oos_seq = [idx_map[s] for s in chain.state_sequence[split:]]

    # Compute predicted next-day probability vector for every OOS transition
    preds = np.empty((len(oos_seq) - 1, K), dtype=float)
    actuals = np.zeros((len(oos_seq) - 1, K), dtype=float)
    for t in range(len(oos_seq) - 1):
        preds[t] = P_train[oos_seq[t]]
        actuals[t, oos_seq[t + 1]] = 1.0

    brier = float(np.mean(np.sum((preds - actuals) ** 2, axis=1)))
    # Climatology / stationary baseline Brier score
    pi_emp = actuals.mean(axis=0)
    brier_ref = float(np.mean(np.sum((pi_emp[None, :] - actuals) ** 2, axis=1)))
    bss = 1.0 - (brier / max(brier_ref, 1e-6))

    # 8-bin probability calibration curve across flattened (pred, outcome) pairs
    flat_p = preds.ravel()
    flat_y = actuals.ravel()
    bins = np.linspace(0.0, 1.0, 9)
    cal_rows: List[Dict[str, Any]] = []
    for b in range(len(bins) - 1):
        lo, hi = float(bins[b]), float(bins[b + 1])
        mask = (flat_p >= lo) & (flat_p <= hi if b == len(bins) - 2 else flat_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            cal_rows.append(
                {
                    "bin_label": f"{int(lo * 100)}–{int(hi * 100)}%",
                    "pred_mean": round(_safe_float(flat_p[mask].mean()), 4),
                    "realized_freq": round(_safe_float(flat_y[mask].mean()), 4),
                    "count": cnt,
                }
            )

    # PSI on recent 63 trading days vs earlier training history
    recent_n = min(recent_window, max(20, T // 5))
    ret_psi = compute_psi(chain.returns[:-recent_n], chain.returns[-recent_n:])
    vol_psi = compute_psi(chain.rolling_vol[:-recent_n], chain.rolling_vol[-recent_n:])
    max_psi = max(ret_psi, vol_psi)

    if max_psi >= 0.35 or bss < -0.05:
        status = "RECALIBRATE"
    elif max_psi >= 0.18:
        status = "WATCH"
    else:
        status = "HEALTHY"

    return {
        "status": status,
        "oos_transitions": int(len(oos_seq) - 1),
        "recent_window": int(recent_n),
        "brier_score": round(_safe_float(brier), 4),
        "baseline_brier": round(_safe_float(brier_ref), 4),
        "brier_skill_score": round(_safe_float(bss), 4),
        "return_psi": round(_safe_float(ret_psi), 4),
        "vol_psi": round(_safe_float(vol_psi), 4),
        "calibration": cal_rows,
    }
