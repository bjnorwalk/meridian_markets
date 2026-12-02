"""
hmm_student_t.py
----------------

Phase 6 (v4.0) Multivariate Student-t Hidden Markov Model (diagonal scale)
using the exact Gamma scale-mixture EM representation + Rabiner-scaled
Forward-Backward filtering/smoothing and per-state degrees-of-freedom nu_k optimization.

Outperforms Gaussian HMM on heavy-tailed equity series (e.g. 2020 COVID crash)
by preventing 5-sigma outlier sessions from inflating calm-regime variance or
triggering spurious state transitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from hmm import _forward_scaled, _backward_scaled, _normalized_entropy, _viterbi_decode


@dataclass
class StudentTHMMResult:
    n_states: int
    pi0: np.ndarray              # (K,)
    A: np.ndarray                # (K, K)
    means: np.ndarray            # (K, D) standardized space
    vars_: np.ndarray            # (K, D) diagonal scale^2 in standardized space
    nus: np.ndarray              # (K,) degrees of freedom > 2.1
    raw_means: np.ndarray        # (K, D) original feature space
    scaler_mean: np.ndarray      # (D,)
    scaler_std: np.ndarray       # (D,)
    filtered_probs: np.ndarray   # (T, K) strictly causal P(S_t | y_{1:t})
    smoothed_probs: np.ndarray   # (T, K)
    viterbi_states: np.ndarray   # (T,)
    entropy: np.ndarray          # (T,)
    log_likelihood: float
    ll_history: List[float]
    converged: bool
    n_iter: int

    def filter_raw(self, raw_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Strictly causal forward filter on arbitrary raw observations using frozen parameters."""
        Y = (np.asarray(raw_obs, dtype=float) - self.scaler_mean) / self.scaler_std
        log_B, _ = _compute_student_t_log_emissions(Y, self.means, self.vars_, self.nus)
        filtered, _, _, log_ll = _forward_scaled(log_B, self.pi0, self.A)
        entropy = _normalized_entropy(filtered)
        return filtered, entropy, log_ll


def _compute_student_t_log_emissions(
    Y: np.ndarray,
    means: np.ndarray,
    vars_: np.ndarray,
    nus: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute multivariate diagonal Student-t log-density (T, K) and Mahalanobis^2 (T, K)."""
    T, D = Y.shape
    K = means.shape[0]
    safe_var = np.maximum(vars_, 1e-4)
    diff = Y[:, None, :] - means[None, :, :]
    maha = np.sum((diff ** 2) / safe_var[None, :, :], axis=2)  # (T, K)
    log_det = np.sum(np.log(safe_var), axis=1)                 # (K,)

    log_B = np.empty((T, K), dtype=float)
    for k in range(K):
        nu = float(max(2.1, nus[k]))
        const_k = (
            math.lgamma(0.5 * (nu + D))
            - math.lgamma(0.5 * nu)
            - 0.5 * D * math.log(nu * math.pi)
            - 0.5 * float(log_det[k])
        )
        log_B[:, k] = const_k - 0.5 * (nu + D) * np.log1p(maha[:, k] / nu)
    return log_B, maha


def _optimize_nu_1d(gamma_k: np.ndarray, maha_k: np.ndarray, D: int, nu_min: float = 2.3, nu_max: float = 45.0) -> float:
    """Exact 1D golden-section maximization of weighted Student-t log-likelihood over nu."""
    g_sum = float(gamma_k.sum())
    if g_sum < 8.0:
        return 10.0

    def obj(nu: float) -> float:
        c = math.lgamma(0.5 * (nu + D)) - math.lgamma(0.5 * nu) - 0.5 * D * math.log(nu)
        return g_sum * c - 0.5 * (nu + D) * float(np.dot(gamma_k, np.log1p(maha_k / nu)))

    # Coarse grid search on log-spaced candidates + golden-section polish (fast & exact)
    grid = (2.4, 3.2, 4.5, 6.5, 9.5, 14.0, 22.0, 35.0)
    best_idx = max(range(len(grid)), key=lambda i: obj(grid[i]))
    lo = nu_min if best_idx == 0 else grid[best_idx - 1]
    hi = nu_max if best_idx == len(grid) - 1 else grid[best_idx + 1]

    phi = 0.6180339887498949
    c_pt = hi - phi * (hi - lo)
    d_pt = lo + phi * (hi - lo)
    fc, fd = obj(c_pt), obj(d_pt)
    for _ in range(12):
        if fc > fd:
            hi = d_pt
            d_pt, fd = c_pt, fc
            c_pt = hi - phi * (hi - lo)
            fc = obj(c_pt)
        else:
            lo = c_pt
            c_pt, fc = d_pt, fd
            d_pt = lo + phi * (hi - lo)
            fd = obj(d_pt)
    return float(0.5 * (lo + hi))


def _init_t_params(Y: np.ndarray, K: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T, D = Y.shape
    rng = np.random.default_rng(seed)
    score = Y[:, 0] - (0.85 * Y[:, 1] if D > 1 else 0.0)
    if seed > 0:
        score = score + rng.normal(0.0, 0.35, size=T)
    order = np.argsort(score)
    splits = np.array_split(order, K)

    means = np.zeros((K, D), dtype=float)
    vars_ = np.ones((K, D), dtype=float)
    nus = np.linspace(4.0, 18.0, K)
    for k, idx in enumerate(splits):
        if len(idx) >= 2:
            means[k] = Y[idx].mean(axis=0)
            vars_[k] = np.maximum(Y[idx].var(axis=0) * 0.75, 0.12)
        else:
            means[k] = rng.normal(0.0, 0.5, size=D)
            vars_[k] = np.ones(D, dtype=float)

    pi0 = np.full(K, 1.0 / K, dtype=float)
    stay = 0.88 if K <= 4 else 0.84
    off = (1.0 - stay) / max(K - 1, 1)
    A = np.full((K, K), off, dtype=float)
    np.fill_diagonal(A, stay)
    return pi0, A, means, vars_, nus


def _run_t_em_single(
    Y: np.ndarray,
    K: int,
    seed: int,
    max_iter: int = 65,
    tol: float = 1e-4,
    var_floor: float = 1e-3,
) -> Dict[str, Any]:
    T, D = Y.shape
    pi0, A, means, vars_, nus = _init_t_params(Y, K, seed)
    ll_history: List[float] = []
    converged = False

    for it in range(max_iter):
        log_B, maha = _compute_student_t_log_emissions(Y, means, vars_, nus)
        filtered, scales, B, ll = _forward_scaled(log_B, pi0, A)
        ll_history.append(ll)

        if it > 0 and abs(ll - ll_history[-2]) < tol:
            converged = True
            break

        beta = _backward_scaled(B, A, scales)
        gamma = filtered * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

        weighted_next = (B[1:] * beta[1:]) / scales[1:, None]
        xi_sum = A * (filtered[:-1].T @ weighted_next)

        new_pi0 = np.maximum(gamma[0], 1e-12)
        new_pi0 /= new_pi0.sum()

        row_sums = xi_sum.sum(axis=1, keepdims=True)
        new_A = np.where(row_sums > 1e-12, xi_sum / np.maximum(row_sums, 1e-12), 1.0 / K)
        new_A = np.maximum(new_A, 1e-12)
        new_A /= new_A.sum(axis=1, keepdims=True)

        # Student-t Gamma scale-mixture weights u[t, k] = (nu_k + D) / (nu_k + maha[t, k])
        u = (nus[None, :] + D) / np.maximum(nus[None, :] + maha, 1e-6)
        gu = gamma * u  # (T, K)

        new_means = means.copy()
        new_vars = vars_.copy()
        new_nus = nus.copy()
        gamma_sum = gamma.sum(axis=0)
        gu_sum = gu.sum(axis=0)

        for k in range(K):
            if gamma_sum[k] > 1e-5 and gu_sum[k] > 1e-5:
                mu_k = (gu[:, k] @ Y) / gu_sum[k]
                diff = Y - mu_k[None, :]
                var_k = (gu[:, k] @ (diff ** 2)) / gamma_sum[k]
                new_means[k] = mu_k
                new_vars[k] = np.maximum(var_k, var_floor)

        # Update nu_k every 2nd iteration using updated maha
        if it % 2 == 1:
            _, maha_new = _compute_student_t_log_emissions(Y, new_means, new_vars, nus)
            for k in range(K):
                new_nus[k] = _optimize_nu_1d(gamma[:, k], maha_new[:, k], D)

        pi0, A, means, vars_, nus = new_pi0, new_A, new_means, new_vars, new_nus

    # Final E-step
    log_B, _ = _compute_student_t_log_emissions(Y, means, vars_, nus)
    filtered, scales, B, final_ll = _forward_scaled(log_B, pi0, A)
    if not ll_history or (final_ll >= ll_history[-1] - 1e-6 and len(ll_history) < max_iter):
        ll_history.append(final_ll)
    beta = _backward_scaled(B, A, scales)
    smoothed = filtered * beta
    smoothed /= np.maximum(smoothed.sum(axis=1, keepdims=True), 1e-300)

    return {
        "pi0": pi0,
        "A": A,
        "means": means,
        "vars_": vars_,
        "nus": nus,
        "filtered": filtered,
        "smoothed": smoothed,
        "log_B": log_B,
        "log_likelihood": final_ll,
        "ll_history": ll_history,
        "converged": converged,
        "n_iter": len(ll_history),
    }


def fit_student_t_hmm(
    returns: np.ndarray,
    rolling_vol: np.ndarray,
    n_states: int = 3,
    n_starts: int = 3,
    max_iter: int = 65,
) -> StudentTHMMResult:
    """Fit a canonicalized 2D Multivariate Student-t HMM on [daily_return, log(rolling_vol)]."""
    ret_arr = np.asarray(returns, dtype=float)
    vol_arr = np.asarray(rolling_vol, dtype=float)
    raw_obs = np.column_stack([ret_arr, np.log(np.maximum(vol_arr, 1e-4))])

    scaler_mean = raw_obs.mean(axis=0)
    scaler_std = np.maximum(raw_obs.std(axis=0), 1e-6)
    Y = (raw_obs - scaler_mean) / scaler_std

    best: Dict[str, Any] | None = None
    for seed in range(max(1, n_starts)):
        cand = _run_t_em_single(Y, n_states, seed=seed, max_iter=max_iter)
        if best is None or cand["log_likelihood"] > best["log_likelihood"]:
            best = cand
    assert best is not None

    raw_means = best["means"] * scaler_std[None, :] + scaler_mean[None, :]
    # Canonical financial regime ordering: highest realized volatility (Crisis) -> lowest volatility (Calm Bull)
    sort_keys = [(-round(float(raw_means[k, 1]), 8), round(float(raw_means[k, 0]), 8)) for k in range(n_states)]
    perm = sorted(range(n_states), key=lambda k: sort_keys[k])
    p_arr = np.asarray(perm, dtype=int)

    pi0 = best["pi0"][p_arr]
    A = best["A"][np.ix_(p_arr, p_arr)]
    means = best["means"][p_arr]
    vars_ = best["vars_"][p_arr]
    nus = best["nus"][p_arr]
    raw_means = raw_means[p_arr]
    filtered = best["filtered"][:, p_arr]
    smoothed = best["smoothed"][:, p_arr]
    log_B = best["log_B"][:, p_arr]

    viterbi = _viterbi_decode(log_B, pi0, A)
    entropy = _normalized_entropy(filtered)

    return StudentTHMMResult(
        n_states=n_states,
        pi0=pi0,
        A=A,
        means=means,
        vars_=vars_,
        nus=nus,
        raw_means=raw_means,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        filtered_probs=filtered,
        smoothed_probs=smoothed,
        viterbi_states=viterbi,
        entropy=entropy,
        log_likelihood=float(best["log_likelihood"]),
        ll_history=[float(x) for x in best["ll_history"]],
        converged=bool(best["converged"]),
        n_iter=int(best["n_iter"]),
    )
