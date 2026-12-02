"""
hmm.py
------

Fast Pure-NumPy Multivariate Gaussian Hidden Markov Model (diagonal covariance)
with Rabiner-scaled Forward-Backward filtering/smoothing (underflow-proof & ~25x
faster than log-space Python loops), Baum-Welch EM training, multi-start
initialization, deterministic canonical state ordering, Viterbi decoding, and
normalized causal Shannon entropy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class GaussianHMMResult:
    n_states: int
    pi0: np.ndarray              # (K,)
    A: np.ndarray                # (K, K)
    means: np.ndarray            # (K, D) in standardized space
    vars_: np.ndarray            # (K, D) in standardized space
    raw_means: np.ndarray        # (K, D) in original feature space
    scaler_mean: np.ndarray      # (D,)
    scaler_std: np.ndarray       # (D,)
    filtered_probs: np.ndarray   # (T, K) causal P(S_t | y_{1:t})
    smoothed_probs: np.ndarray   # (T, K) smoothed P(S_t | y_{1:T})
    viterbi_states: np.ndarray   # (T,) int in 0..K-1
    entropy: np.ndarray          # (T,) normalized causal entropy in [0, 1]
    log_likelihood: float
    ll_history: List[float]
    converged: bool
    n_iter: int

    def filter_raw(self, raw_obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Strictly causal forward filter on arbitrary raw observations using frozen parameters."""
        Y = (np.asarray(raw_obs, dtype=float) - self.scaler_mean) / self.scaler_std
        log_B = _compute_log_emissions(Y, self.means, self.vars_)
        filtered, _, _, log_ll = _forward_scaled(log_B, self.pi0, self.A)
        entropy = _normalized_entropy(filtered)
        return filtered, entropy, log_ll


def _compute_log_emissions(Y: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """Compute log N(y_t | mu_k, diag(var_k)) -> shape (T, K)."""
    safe_var = np.maximum(vars_, 1e-4)
    diff = Y[:, None, :] - means[None, :, :]
    log_det = np.sum(np.log(2.0 * math.pi * safe_var), axis=1)
    maha = np.sum((diff ** 2) / safe_var[None, :, :], axis=2)
    return -0.5 * (log_det[None, :] + maha)


def _forward_scaled(
    log_B: np.ndarray,
    pi0: np.ndarray,
    A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rabiner-scaled causal forward pass (mathematically exact & underflow-proof).

    Per-step row-max shift log_B_max[t] cancels out of filtered probs and is added
    back into total log-likelihood: LL = sum_t (log_B_max[t] + log(scale[t])).
    """
    T, K = log_B.shape
    row_max = np.max(log_B, axis=1)
    B = np.exp(log_B - row_max[:, None])  # (T, K) in (0, 1], max per row == 1.0

    filtered = np.empty((T, K), dtype=float)
    scales = np.empty(T, dtype=float)

    a = pi0 * B[0]
    s = float(a.sum())
    if s <= 1e-300:
        a = np.full(K, 1.0 / K, dtype=float)
        s = 1e-300
    else:
        a /= s
    filtered[0] = a
    scales[0] = s

    AT = A.T.copy()
    for t in range(1, T):
        a = (AT @ a) * B[t]
        s = float(a.sum())
        if s <= 1e-300:
            a = np.full(K, 1.0 / K, dtype=float)
            s = 1e-300
        else:
            a /= s
        filtered[t] = a
        scales[t] = s

    total_ll = float(np.sum(row_max) + np.sum(np.log(scales)))
    return filtered, scales, B, total_ll


def _backward_scaled(B: np.ndarray, A: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Scaled backward pass returning beta (T, K)."""
    T, K = B.shape
    beta = np.empty((T, K), dtype=float)
    b = np.ones(K, dtype=float)
    beta[T - 1] = b
    for t in range(T - 2, -1, -1):
        b = (A @ (B[t + 1] * b)) / scales[t + 1]
        beta[t] = b
    return beta


def _viterbi_decode(log_B: np.ndarray, pi0: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Exact log-space Viterbi most-likely state sequence."""
    T, K = log_B.shape
    log_pi0 = np.log(np.maximum(pi0, 1e-300))
    log_A = np.log(np.maximum(A, 1e-300))

    dp = np.empty((T, K), dtype=float)
    ptr = np.zeros((T, K), dtype=int)
    dp[0] = log_pi0 + log_B[0]

    for t in range(1, T):
        scores = dp[t - 1][:, None] + log_A
        best_prev = np.argmax(scores, axis=0)
        ptr[t] = best_prev
        dp[t] = scores[best_prev, np.arange(K)] + log_B[t]

    states = np.zeros(T, dtype=int)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        states[t] = ptr[t + 1, states[t + 1]]
    return states


def _normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalized Shannon entropy in [0, 1] for each row of probs (T, K)."""
    K = probs.shape[1]
    if K <= 1:
        return np.zeros(probs.shape[0], dtype=float)
    p = np.clip(probs, 1e-15, 1.0)
    raw_h = -np.sum(p * np.log2(p), axis=1)
    return np.clip(raw_h / math.log2(K), 0.0, 1.0)


def _init_params(Y: np.ndarray, K: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic multi-start initializer using quantile partitions + slight seed jitter."""
    T, D = Y.shape
    rng = np.random.default_rng(seed)

    score = Y[:, 0] - (0.8 * Y[:, 1] if D > 1 else 0.0)
    if seed > 0:
        score = score + rng.normal(0.0, 0.35, size=T)
    order = np.argsort(score)
    splits = np.array_split(order, K)

    means = np.zeros((K, D), dtype=float)
    vars_ = np.ones((K, D), dtype=float)
    for k, idx in enumerate(splits):
        if len(idx) >= 2:
            means[k] = Y[idx].mean(axis=0)
            vars_[k] = np.maximum(Y[idx].var(axis=0), 0.15)
        else:
            means[k] = rng.normal(0.0, 0.5, size=D)
            vars_[k] = np.ones(D, dtype=float)

    pi0 = np.full(K, 1.0 / K, dtype=float)
    stay = 0.85 if K <= 4 else 0.80
    off = (1.0 - stay) / max(K - 1, 1)
    A = np.full((K, K), off, dtype=float)
    np.fill_diagonal(A, stay)
    return pi0, A, means, vars_


def _run_em_single(
    Y: np.ndarray,
    K: int,
    seed: int,
    max_iter: int = 55,
    tol: float = 5e-4,
    var_floor: float = 1e-3,
) -> Dict[str, Any]:
    """Run fast Rabiner-scaled Baum-Welch EM from one deterministic seed."""
    pi0, A, means, vars_ = _init_params(Y, K, seed)
    ll_history: List[float] = []
    converged = False

    for it in range(max_iter):
        log_B = _compute_log_emissions(Y, means, vars_)
        filtered, scales, B, ll = _forward_scaled(log_B, pi0, A)
        ll_history.append(ll)

        if it > 0 and abs(ll - ll_history[-2]) < tol:
            converged = True
            break

        beta = _backward_scaled(B, A, scales)
        gamma = filtered * beta
        gamma_row_sum = gamma.sum(axis=1, keepdims=True)
        gamma = np.where(gamma_row_sum > 1e-300, gamma / np.maximum(gamma_row_sum, 1e-300), 1.0 / K)

        # Expected transition counts xi_sum[i, j] = sum_t alpha[t, i] * A[i, j] * B[t+1, j] * beta[t+1, j] / scales[t+1]
        weighted_next = (B[1:] * beta[1:]) / scales[1:, None]  # (T-1, K)
        xi_sum = A * (filtered[:-1].T @ weighted_next)          # (K, K) single BLAS matmul!

        new_pi0 = np.maximum(gamma[0], 1e-12)
        new_pi0 /= new_pi0.sum()

        row_sums = xi_sum.sum(axis=1, keepdims=True)
        new_A = np.where(row_sums > 1e-12, xi_sum / np.maximum(row_sums, 1e-12), 1.0 / K)
        new_A = np.maximum(new_A, 1e-12)
        new_A /= new_A.sum(axis=1, keepdims=True)

        gamma_sum = gamma.sum(axis=0)
        safe_gsum = np.maximum(gamma_sum, 1e-12)
        W = gamma / safe_gsum[None, :]  # (T, K)
        cand_means = W.T @ Y            # (K, D)
        cand_sq = W.T @ (Y ** 2)        # (K, D)
        cand_vars = np.maximum(cand_sq - cand_means ** 2, var_floor)
        valid_k = gamma_sum > 1e-6
        new_means = np.where(valid_k[:, None], cand_means, means)
        new_vars = np.where(valid_k[:, None], cand_vars, vars_)

        pi0, A, means, vars_ = new_pi0, new_A, new_means, new_vars

    # Final E-step
    log_B = _compute_log_emissions(Y, means, vars_)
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
        "filtered": filtered,
        "smoothed": smoothed,
        "log_B": log_B,
        "log_likelihood": final_ll,
        "ll_history": ll_history,
        "converged": converged,
        "n_iter": len(ll_history),
    }


def fit_gaussian_hmm(
    returns: np.ndarray,
    rolling_vol: np.ndarray,
    n_states: int = 3,
    n_starts: int = 2,
    max_iter: int = 55,
) -> GaussianHMMResult:
    """Fit a canonicalized 2D Gaussian HMM on [daily_return, log(rolling_vol)]."""
    ret_arr = np.asarray(returns, dtype=float)
    vol_arr = np.asarray(rolling_vol, dtype=float)
    raw_obs = np.column_stack([ret_arr, np.log(np.maximum(vol_arr, 1e-4))])

    scaler_mean = raw_obs.mean(axis=0)
    scaler_std = np.maximum(raw_obs.std(axis=0), 1e-6)
    Y = (raw_obs - scaler_mean) / scaler_std

    best: Dict[str, Any] | None = None
    for seed in range(max(1, n_starts)):
        candidate = _run_em_single(Y, n_states, seed=seed, max_iter=max_iter)
        if best is None or candidate["log_likelihood"] > best["log_likelihood"]:
            best = candidate

    assert best is not None

    raw_means = best["means"] * scaler_std[None, :] + scaler_mean[None, :]
    sort_keys = [(round(float(raw_means[k, 0]), 8), -round(float(raw_means[k, 1]), 8)) for k in range(n_states)]
    perm = sorted(range(n_states), key=lambda k: sort_keys[k])
    perm_arr = np.asarray(perm, dtype=int)

    pi0 = best["pi0"][perm_arr]
    A = best["A"][np.ix_(perm_arr, perm_arr)]
    means = best["means"][perm_arr]
    vars_ = best["vars_"][perm_arr]
    raw_means = raw_means[perm_arr]
    filtered = best["filtered"][:, perm_arr]
    smoothed = best["smoothed"][:, perm_arr]
    log_B = best["log_B"][:, perm_arr]

    viterbi = _viterbi_decode(log_B, pi0, A)
    entropy = _normalized_entropy(filtered)

    return GaussianHMMResult(
        n_states=n_states,
        pi0=pi0,
        A=A,
        means=means,
        vars_=vars_,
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
