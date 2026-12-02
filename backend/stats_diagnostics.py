"""
stats_diagnostics.py
--------------------

Formal statistical diagnostics for Markov-chain & HMM regime models:
- Multinomial bootstrap 95% confidence intervals on every transition probability P_ij
- Chapman-Kolmogorov k-step goodness-of-fit tests (k in {2, 5, 10}) with exact
  pure-Python chi-square survival p-values (zero scipy dependency)
- Model comparison (Log-Likelihood, parameter count, AIC, BIC) across 1st-Order,
  2nd-Order, and Gaussian HMM models
- Rolling 252-day persistence & spectral mixing time evolution
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def chi2_survival(x: float, df: int) -> float:
    """Upper-tail survival probability P(Chi^2_df >= x) using regularized gamma Q(df/2, x/2)."""
    if df <= 0:
        return 1.0
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x

    # Regularized lower incomplete gamma P(a, z) via series when z < a + 1,
    # otherwise upper incomplete gamma Q(a, z) via Lentz continued fraction.
    log_gamma_a = math.lgamma(a)
    if z < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(250):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - log_gamma_a)
        return max(0.0, min(1.0, 1.0 - p_lower))
    else:
        b = z + 1.0 - a
        c = 1.0 / 1e-30
        d = 1.0 / max(b, 1e-30)
        h = d
        for i in range(1, 250):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < 1e-30:
                d = 1e-30
            c = b + an / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        q_upper = math.exp(-z + a * math.log(z) - log_gamma_a) * h
        return max(0.0, min(1.0, q_upper))


def bootstrap_transition_cis(
    P: np.ndarray,
    counts: np.ndarray,
    n_boot: int = 600,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute deterministic 95% multinomial bootstrap confidence intervals for each P_ij."""
    n = P.shape[0]
    rng = np.random.default_rng(seed)
    low = np.zeros((n, n), dtype=float)
    high = np.ones((n, n), dtype=float)
    half_width = np.zeros((n, n), dtype=float)

    row_totals = counts.sum(axis=1)
    for i in range(n):
        total = int(row_totals[i])
        row_p = np.clip(P[i], 0.0, 1.0)
        row_p = row_p / row_p.sum() if row_p.sum() > 0 else np.full(n, 1.0 / n)
        if total <= 0:
            low[i] = 0.0
            high[i] = 1.0
            half_width[i] = 0.5
            continue

        draws = rng.multinomial(total, row_p, size=n_boot) / float(total)
        q_low = np.percentile(draws, 2.5, axis=0)
        q_high = np.percentile(draws, 97.5, axis=0)
        # Ensure empirical estimate lies inside [low, high] cleanly
        q_low = np.clip(np.minimum(q_low, row_p), 0.0, 1.0)
        q_high = np.clip(np.maximum(q_high, row_p), 0.0, 1.0)
        low[i] = q_low
        high[i] = q_high
        half_width[i] = 0.5 * (q_high - q_low)

    return {
        "n_boot": int(n_boot),
        "low": [[round(_safe_float(v), 4) for v in row] for row in low],
        "high": [[round(_safe_float(v), 4) for v in row] for row in high],
        "half_width": [[round(_safe_float(v), 4) for v in row] for row in half_width],
        "avg_half_width": round(_safe_float(np.mean(half_width)), 4),
    }


def chapman_kolmogorov_tests(
    state_sequence: Sequence[str],
    state_names: Sequence[str],
    P: np.ndarray,
    horizons: Sequence[int] = (2, 5, 10),
) -> List[Dict[str, Any]]:
    """Compare theoretical P^k vs empirical k-step transitions for each horizon k."""
    n = len(state_names)
    idx_map = {name: i for i, name in enumerate(state_names)}
    T = len(state_sequence)
    results: List[Dict[str, Any]] = []

    for k in horizons:
        if T <= k + n:
            continue
        emp_counts = np.zeros((n, n), dtype=float)
        for t in range(T - k):
            i = idx_map[state_sequence[t]]
            j = idx_map[state_sequence[t + k]]
            emp_counts[i, j] += 1.0

        row_totals = emp_counts.sum(axis=1)
        P_emp = np.zeros((n, n), dtype=float)
        for i in range(n):
            P_emp[i] = emp_counts[i] / row_totals[i] if row_totals[i] > 0 else np.full(n, 1.0 / n)

        P_theo = np.linalg.matrix_power(P, k)
        diff = P_emp - P_theo
        l1_div = float(np.mean(0.5 * np.sum(np.abs(diff), axis=1)))
        frob = float(np.linalg.norm(diff, ord="fro"))

        # Pearson chi-square statistic against theoretical expected counts
        expected = row_totals[:, None] * P_theo
        mask = expected >= 1.0
        chi2_stat = float(np.sum(((emp_counts[mask] - expected[mask]) ** 2) / expected[mask])) if np.any(mask) else 0.0
        df = max(1, n * (n - 1))
        p_val = chi2_survival(chi2_stat, df)

        results.append(
            {
                "horizon": int(k),
                "l1_divergence": round(_safe_float(l1_div), 4),
                "frobenius": round(_safe_float(frob), 4),
                "chi2_stat": round(_safe_float(chi2_stat), 3),
                "df": int(df),
                "p_value": round(_safe_float(p_val), 4),
                "consistent_markov": bool(p_val >= 0.05),
            }
        )
    return results


def compute_model_comparison(
    state_sequence: Sequence[str],
    state_names: Sequence[str],
    P: np.ndarray,
    counts: np.ndarray,
    hmm_log_likelihood: Optional[float] = None,
    hmm_n_states: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Compute Log-Likelihood, free parameters, AIC, and BIC across Markov specifications."""
    n = len(state_names)
    T = max(len(state_sequence), 2)
    rows: List[Dict[str, Any]] = []

    # 1. 1st-Order Discrete Markov Chain
    safe_P = np.maximum(P, 1e-12)
    ll1 = float(np.sum(counts * np.log(safe_P)))
    k1 = n * (n - 1)
    n_obs1 = max(int(counts.sum()), 1)
    aic1 = 2.0 * k1 - 2.0 * ll1
    bic1 = k1 * math.log(n_obs1) - 2.0 * ll1
    rows.append(
        {
            "model": "1st-Order Markov",
            "params": int(k1),
            "log_likelihood": round(_safe_float(ll1), 2),
            "aic": round(_safe_float(aic1), 2),
            "bic": round(_safe_float(bic1), 2),
            "scope": "Discrete state sequence",
        }
    )

    # 2. 2nd-Order Discrete Markov Chain
    pair_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for t in range(2, len(state_sequence)):
        pair_counts[(state_sequence[t - 2], state_sequence[t - 1])][state_sequence[t]] += 1

    ll2 = 0.0
    n_obs2 = 0
    for counter in pair_counts.values():
        tot = sum(counter.values())
        n_obs2 += tot
        for c in counter.values():
            if c > 0:
                ll2 += c * math.log(c / tot)
    k2 = (n ** 2) * (n - 1)
    n_obs2 = max(n_obs2, 1)
    aic2 = 2.0 * k2 - 2.0 * ll2
    bic2 = k2 * math.log(n_obs2) - 2.0 * ll2
    rows.append(
        {
            "model": "2nd-Order Markov",
            "params": int(k2),
            "log_likelihood": round(_safe_float(ll2), 2),
            "aic": round(_safe_float(aic2), 2),
            "bic": round(_safe_float(bic2), 2),
            "scope": "Discrete state sequence",
        }
    )

    # 3. Gaussian HMM (if active)
    if hmm_log_likelihood is not None and hmm_n_states is not None:
        K = int(hmm_n_states)
        # Free params: (K-1) initial + K*(K-1) transitions + 2*K means + 2*K diag variances
        k_hmm = (K - 1) + K * (K - 1) + 4 * K
        aic_h = 2.0 * k_hmm - 2.0 * hmm_log_likelihood
        bic_h = k_hmm * math.log(T) - 2.0 * hmm_log_likelihood
        rows.append(
            {
                "model": f"Gaussian HMM ({K}-State)",
                "params": int(k_hmm),
                "log_likelihood": round(_safe_float(hmm_log_likelihood), 2),
                "aic": round(_safe_float(aic_h), 2),
                "bic": round(_safe_float(bic_h), 2),
                "scope": "Joint (return, log-vol) emissions",
            }
        )

    return rows


def compute_rolling_persistence(
    state_sequence: Sequence[str],
    dates: Sequence[Any],
    state_names: Sequence[str],
    window: int = 252,
    step: int = 10,
) -> Dict[str, Any]:
    """Track rolling average self-persistence and spectral gap across time."""
    T = len(state_sequence)
    n = len(state_names)
    eff_window = min(window, max(45, T // 3))
    if T < eff_window + 5:
        return {"window": eff_window, "dates": [], "avg_persistence": [], "spectral_gap": [], "per_state": {}}

    idx_map = {name: i for i, name in enumerate(state_names)}
    seq_idx = np.array([idx_map[s] for s in state_sequence], dtype=int)

    out_dates: List[str] = []
    avg_pers: List[float] = []
    spec_gaps: List[float] = []
    per_state: Dict[str, List[float]] = {name: [] for name in state_names}

    anchors = list(range(eff_window, T, max(1, step)))
    if anchors and anchors[-1] != T - 1:
        anchors.append(T - 1)

    for end in anchors:
        sub = seq_idx[end - eff_window : end]
        counts = np.zeros((n, n), dtype=float)
        np.add.at(counts, (sub[:-1], sub[1:]), 1.0)
        row_sums = counts.sum(axis=1)
        P_w = np.zeros((n, n), dtype=float)
        for i in range(n):
            P_w[i] = counts[i] / row_sums[i] if row_sums[i] > 0 else np.full(n, 1.0 / n)

        diag = np.diag(P_w)
        eig_mod = sorted((float(abs(v)) for v in np.linalg.eigvals(P_w)), reverse=True)
        gap = max(0.0, 1.0 - (eig_mod[1] if len(eig_mod) > 1 else 0.0))

        d_val = dates[end]
        out_dates.append(d_val.strftime("%Y-%m-%d") if hasattr(d_val, "strftime") else str(d_val))
        avg_pers.append(round(_safe_float(np.mean(diag)), 4))
        spec_gaps.append(round(_safe_float(gap), 4))
        for i, name in enumerate(state_names):
            per_state[name].append(round(_safe_float(diag[i]), 4))

    return {
        "window": int(eff_window),
        "dates": out_dates,
        "avg_persistence": avg_pers,
        "spectral_gap": spec_gaps,
        "per_state": per_state,
    }
