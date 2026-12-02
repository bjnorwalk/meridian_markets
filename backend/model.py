"""
model.py
--------

Quantitative Markov-Chain regime modeling engine for financial time series.

Capabilities:
- Clean OHLC/index CSV ingestion (properly drops holiday/missing rows before returns)
- Multiple regime definitions:
    * returns_3    : 3-state daily return regimes (Bear, Sideways, Bull)
    * returns_5    : 5-state daily return regimes (Strong Bear -> Strong Bull)
    * volatility_4 : 4-state Volatility x Trend regimes (20D realized vol + trend)
- 1st-order transition matrix, raw counts, conditional transition returns,
  delta vs stationary distribution, stationary distribution (pi), spectral gap
  & mixing time, expected vs empirical sojourn/streak durations, and Mean
  First-Passage Time (MFPT) matrix
- 2nd-order Markov transition analysis (P(S_t | S_{t-2}, S_{t-1})) with
  divergence metrics against 1st-order assumptions
- Regime-conditioned Monte Carlo price & risk simulation (fan percentiles,
  sample paths, terminal return histogram, VaR 95%, CVaR 95%, median drawdown)
- Walk-forward out-of-sample regime-switching backtester comparing custom
  regime allocations or probability-weighted exposure against Buy & Hold
"""

from __future__ import annotations

import io
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from hmm import GaussianHMMResult, fit_gaussian_hmm
from hmm_student_t import StudentTHMMResult, fit_student_t_hmm
from stats_diagnostics import (
    bootstrap_transition_cis,
    chapman_kolmogorov_tests,
    compute_model_comparison,
    compute_rolling_persistence,
)


@dataclass(frozen=True)
class State:
    """Represent a market regime with display metadata."""

    name: str
    short_name: str
    description: str
    color: str
    order: int = 0


# Semantic institutional palette (emerald / coral / amber / steel / indigo)
REGIME_DEFINITIONS: Dict[str, List[State]] = {
    "returns_3": [
        State(
            name="Bear",
            short_name="BEAR",
            description="Downside session below the negative daily return threshold.",
            color="#f43f5e",
            order=0,
        ),
        State(
            name="Sideways",
            short_name="FLAT",
            description="Range-bound session within the ±threshold band.",
            color="#f59e0b",
            order=1,
        ),
        State(
            name="Bull",
            short_name="BULL",
            description="Upside session exceeding the positive daily return threshold.",
            color="#10b981",
            order=2,
        ),
    ],
    "returns_5": [
        State(
            name="Strong Bear",
            short_name="S-BEAR",
            description="Sharp downside move below -2x threshold.",
            color="#e11d48",
            order=0,
        ),
        State(
            name="Mild Bear",
            short_name="M-BEAR",
            description="Moderate decline between -2x and -1x threshold.",
            color="#fb7185",
            order=1,
        ),
        State(
            name="Sideways",
            short_name="FLAT",
            description="Low-drift consolidation inside ±1x threshold.",
            color="#f59e0b",
            order=2,
        ),
        State(
            name="Mild Bull",
            short_name="M-BULL",
            description="Steady advance between +1x and +2x threshold.",
            color="#34d399",
            order=3,
        ),
        State(
            name="Strong Bull",
            short_name="S-BULL",
            description="Impulse rally above +2x threshold.",
            color="#059669",
            order=4,
        ),
    ],
    "volatility_4": [
        State(
            name="High-Vol Bear",
            short_name="HV-BEAR",
            description="Elevated 20D realized volatility with negative 20D momentum.",
            color="#f43f5e",
            order=0,
        ),
        State(
            name="Low-Vol Bear",
            short_name="LV-BEAR",
            description="Contained volatility during a gradual pullback or grind lower.",
            color="#fb923c",
            order=1,
        ),
        State(
            name="High-Vol Bull",
            short_name="HV-BULL",
            description="Positive 20D momentum accompanied by elevated realized volatility.",
            color="#38bdf8",
            order=2,
        ),
        State(
            name="Low-Vol Bull",
            short_name="LV-BULL",
            description="Calm uptrend with below-median 20D realized volatility.",
            color="#10b981",
            order=3,
        ),
    ],
    "hmm_3": [
        State(
            name="HMM Crisis Bear",
            short_name="H-BEAR",
            description="Latent stress regime discovered via Gaussian HMM (weak/negative drift, elevated volatility).",
            color="#f43f5e",
            order=0,
        ),
        State(
            name="HMM Neutral Chop",
            short_name="H-CHOP",
            description="Latent transitional regime discovered via Gaussian HMM (moderate drift and volatility).",
            color="#f59e0b",
            order=1,
        ),
        State(
            name="HMM Calm Bull",
            short_name="H-BULL",
            description="Latent expansion regime discovered via Gaussian HMM (positive drift, compressed volatility).",
            color="#10b981",
            order=2,
        ),
    ],
    "hmm_4": [
        State(
            name="HMM Crisis",
            short_name="H-CRISIS",
            description="Latent left-tail stress regime discovered via 4-state Gaussian HMM.",
            color="#e11d48",
            order=0,
        ),
        State(
            name="HMM Pullback",
            short_name="H-BEAR",
            description="Latent corrective regime with negative/flat drift and elevated uncertainty.",
            color="#fb923c",
            order=1,
        ),
        State(
            name="HMM Active Bull",
            short_name="H-VBULL",
            description="Latent recovery/rally regime with positive drift and above-average volatility.",
            color="#38bdf8",
            order=2,
        ),
        State(
            name="HMM Calm Bull",
            short_name="H-CBULL",
            description="Latent steady expansion regime with positive drift and low realized volatility.",
            color="#10b981",
            order=3,
        ),
    ],
    "t_hmm_3": [
        State(
            name="t-HMM Crisis",
            short_name="T-BEAR",
            description="Heavy-tailed Student-t stress regime resistant to single-day outlier distortion.",
            color="#fb4b6e",
            order=0,
        ),
        State(
            name="t-HMM Transitional",
            short_name="T-CHOP",
            description="Heavy-tailed transitional regime with moderate volatility and mixed drift.",
            color="#e6b35c",
            order=1,
        ),
        State(
            name="t-HMM Calm Bull",
            short_name="T-BULL",
            description="Thin-tailed persistent expansion regime discovered via Student-t HMM.",
            color="#2dd4a0",
            order=2,
        ),
    ],
    "t_hmm_4": [
        State(
            name="t-HMM Tail Crisis",
            short_name="T-CRISIS",
            description="Deep left-tail crisis regime with low Student-t degrees of freedom.",
            color="#e11d48",
            order=0,
        ),
        State(
            name="t-HMM Pullback",
            short_name="T-BEAR",
            description="Moderate corrective regime discovered by 4-state Student-t HMM.",
            color="#fb923c",
            order=1,
        ),
        State(
            name="t-HMM Vol Bull",
            short_name="T-VBULL",
            description="Elevated-volatility recovery rally regime.",
            color="#b9d2f2",
            order=2,
        ),
        State(
            name="t-HMM Calm Bull",
            short_name="T-CBULL",
            description="Low-volatility persistent expansion state.",
            color="#2dd4a0",
            order=3,
        ),
    ],
}

DEFAULT_RECOMMENDATIONS: Dict[str, List[str]] = {
    "Bull": [
        "Tilt toward core equity beta and quality growth while monitoring trend persistence.",
        "Use trailing risk bands or periodic rebalancing to lock in gains as valuations expand.",
        "Watch for volatility expansion or transition into Sideways before adding leverage.",
    ],
    "Bear": [
        "Prioritize capital preservation via defensive sectors, Treasury duration, or higher cash buffers.",
        "Avoid panic liquidation; evaluate staged dollar-cost averaging if mean-reversion odds are elevated.",
        "Monitor 2nd-order streak probabilities—extended Bear streaks historically show sharper bounce volatility.",
    ],
    "Sideways": [
        "Maintain balanced core allocation across equities, fixed income, and income-producing assets.",
        "Favor quality dividend payers and mean-reversion entries over breakout chasing.",
        "Use consolidation phases to rebalance drift and prepare conditional positioning triggers.",
    ],
    "Strong Bear": [
        "Enforce strict risk budgets; elevate liquidity and defensive hedges against tail cascades.",
        "Expect clustered volatility—check 2nd-order transition odds before re-entering risk assets.",
        "Stage any opportunistic buying across multiple tranches rather than a single entry.",
    ],
    "Mild Bear": [
        "Trim high-beta exposure modestly while maintaining core long-term holdings.",
        "Rotate incrementally toward healthcare, utilities, and short-duration fixed income.",
        "Track whether pullbacks resolve into Sideways consolidation or escalate to Strong Bear.",
    ],
    "Mild Bull": [
        "Maintain target equity exposure; steady advances historically exhibit lower drawdown risk.",
        "Compound systematically and let winners run within defined position limits.",
        "Review sector leadership to avoid over-concentration during prolonged rallies.",
    ],
    "Strong Bull": [
        "Capture upside momentum but verify whether sharp surges follow Bear clusters (relief rallies).",
        "Rebalance overweight risk positions systematically back to strategic weights.",
        "Avoid chasing extended single-day impulses without confirming regime stability.",
    ],
    "Low-Vol Bull": [
        "Historically the highest risk-adjusted (Sharpe) environment for steady equity compounding.",
        "Maintain full strategic equity allocation; low realized vol supports systematic trend exposure.",
        "Keep tail-risk awareness active since calm regimes can transition abruptly into volatility spikes.",
    ],
    "High-Vol Bull": [
        "Positive trend paired with wide swings—size positions prudently to absorb intraday noise.",
        "Prefer staggered entries and wider rebalancing bands to reduce whipsaw turnover.",
        "Monitor whether realized volatility cools back toward Low-Vol Bull or rolls over.",
    ],
    "Low-Vol Bear": [
        "Orderly pullback environment—emphasize quality balance sheets and steady cash flows.",
        "Gradually accumulate defensive or core index exposure rather than reacting to headlines.",
        "Watch for volatility inflection points that could signal capitulation or trend reversal.",
    ],
    "High-Vol Bear": [
        "Crisis/stress regime with elevated left-tail risk and rapid regime clustering.",
        "Emphasize capital preservation, cash/T-bill buffers, and disciplined position sizing.",
        "Wait for volatility compression or verified stabilization before restoring full equity beta.",
    ],
    "HMM Crisis Bear": [
        "Latent HMM stress state: prioritize capital preservation, cash/Treasury ballast, and reduced beta.",
        "Track causal filtered probability and entropy—wait for conviction to decline before re-risking.",
        "Avoid oversized directional bets while realized volatility remains structurally elevated.",
    ],
    "HMM Neutral Chop": [
        "Latent transitional state: maintain balanced exposure and avoid chasing noisy swings.",
        "Monitor filtered probabilities for early drift toward Calm Bull or Crisis Bear.",
        "Favor quality factor tilts and disciplined rebalancing bands.",
    ],
    "HMM Calm Bull": [
        "Latent expansion regime: historically strong risk-adjusted compounding with subdued volatility.",
        "Maintain strategic equity allocation while keeping tail-risk guardrails active.",
        "Rebalance periodically rather than over-trading during persistent calm trends.",
    ],
    "HMM Crisis": [
        "Deep stress cluster detected by 4-state HMM: emphasize liquidity, hedges, and strict drawdown limits.",
        "Use staged tranches if deploying dry powder rather than trying to call the exact bottom.",
        "Watch filtered entropy spikes that frequently precede stabilization transitions.",
    ],
    "HMM Pullback": [
        "Moderate corrective cluster: trim speculative beta and tilt toward defensive quality.",
        "Keep cash optionality ready while tracking whether volatility expands into Crisis.",
        "Review cross-asset hedges (Treasuries/Gold) as regime correlations evolve.",
    ],
    "HMM Active Bull": [
        "Positive drift paired with higher realized volatility—size positions prudently.",
        "Use wider rebalance thresholds to minimize whipsaw turnover during sharp rallies.",
        "Track volatility compression toward Calm Bull for confirmation of durable expansion.",
    ],
    "t-HMM Crisis": [
        "Heavy-tailed Student-t crisis regime: enforce drawdown guardrails and liquidity ballast.",
        "Low degrees-of-freedom tail risk means single-session 4σ moves remain plausible—size exposures conservatively.",
        "Monitor BOCPD run-length resets and filtered entropy before restoring full equity beta.",
    ],
    "t-HMM Transitional": [
        "Transitional Student-t state: maintain balanced core allocation and watch HSMM exit hazard age.",
        "Avoid over-reacting to isolated noisy daily prints; Student-t filtering dampens single-day whipsaws.",
        "Keep cash/bond optionality ready as volatility resolves higher or lower.",
    ],
    "t-HMM Calm Bull": [
        "Persistent thin-tailed expansion regime: favorable risk-adjusted equity compounding.",
        "Maintain strategic risk budget while tracking HSMM aging hazard and VRP term structure.",
        "Rebalance drift periodically rather than over-trading calm trends.",
    ],
    "t-HMM Tail Crisis": [
        "Extreme left-tail stress state: prioritize capital preservation, Treasury/gold ballast, or conditional put hedges.",
        "Expect clustered tail moves; deploy dry powder only in staged tranches once entropy peaks.",
        "Verify BOCPD changepoint probability and vol compression before re-risking.",
    ],
    "t-HMM Pullback": [
        "Moderate Student-t corrective state: trim speculative beta and tilt toward quality/defensive factors.",
        "Track whether pullbacks remain contained or transition into Tail Crisis.",
        "Maintain disciplined rebalance bands to reduce microstructure drag.",
    ],
    "t-HMM Vol Bull": [
        "High-volatility upward recovery state: capture rebound drift with volatility-targeted sizing.",
        "Expect wide intraday swings—avoid tight mechanical stop-losses.",
        "Watch for volatility decay into Calm Bull for lower-risk compounding.",
    ],
}

DEFAULT_BACKTEST_WEIGHTS: Dict[str, Dict[str, float]] = {
    "returns_3": {"Bear": 0.25, "Sideways": 0.65, "Bull": 1.0},
    "returns_5": {
        "Strong Bear": 0.0,
        "Mild Bear": 0.35,
        "Sideways": 0.65,
        "Mild Bull": 0.90,
        "Strong Bull": 1.0,
    },
    "volatility_4": {
        "High-Vol Bear": 0.10,
        "Low-Vol Bear": 0.45,
        "High-Vol Bull": 0.75,
        "Low-Vol Bull": 1.0,
    },
    "hmm_3": {
        "HMM Crisis Bear": 0.10,
        "HMM Neutral Chop": 0.60,
        "HMM Calm Bull": 1.0,
    },
    "hmm_4": {
        "HMM Crisis": 0.0,
        "HMM Pullback": 0.40,
        "HMM Active Bull": 0.75,
        "HMM Calm Bull": 1.0,
    },
    "t_hmm_3": {
        "t-HMM Crisis": 0.10,
        "t-HMM Transitional": 0.60,
        "t-HMM Calm Bull": 1.0,
    },
    "t_hmm_4": {
        "t-HMM Tail Crisis": 0.0,
        "t-HMM Pullback": 0.40,
        "t-HMM Vol Bull": 0.75,
        "t-HMM Calm Bull": 1.0,
    },
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Convert numpy/python scalar to finite float for clean JSON output."""
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def parse_price_dataframe(df: pd.DataFrame, source_label: str = "Dataset") -> pd.DataFrame:
    """Normalize a raw DataFrame into clean sorted ['observation_date', 'value'] trading days.

    Crucially drops missing/holiday rows BEFORE any return calculations.
    """
    if df is None or df.shape[1] < 2:
        raise ValueError(f"{source_label} must contain at least two columns (date and price).")

    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    date_col = None
    for candidate in ("observation_date", "date", "timestamp", "time", "day"):
        if candidate in cols_lower:
            date_col = cols_lower[candidate]
            break
    if date_col is None:
        date_col = df.columns[0]

    value_col = None
    for candidate in ("adj close", "adj_close", "close", "sp500", "price", "value", "index", "nav"):
        if candidate in cols_lower and cols_lower[candidate] != date_col:
            value_col = cols_lower[candidate]
            break
    if value_col is None:
        for col in df.columns:
            if col != date_col:
                numeric_test = pd.to_numeric(df[col], errors="coerce")
                if numeric_test.notna().sum() >= 10:
                    value_col = col
                    break
    if value_col is None:
        raise ValueError(f"Could not find a numeric price column in {source_label}.")

    cleaned = pd.DataFrame(
        {
            "observation_date": pd.to_datetime(df[date_col], errors="coerce"),
            "value": pd.to_numeric(df[value_col], errors="coerce"),
        }
    )
    cleaned = cleaned.dropna(subset=["observation_date", "value"])
    cleaned = cleaned[cleaned["value"] > 0]
    cleaned = cleaned.drop_duplicates(subset=["observation_date"], keep="last")
    cleaned = cleaned.sort_values("observation_date").reset_index(drop=True)

    if len(cleaned) < 25:
        raise ValueError(
            f"{source_label} has only {len(cleaned)} valid trading days; at least 25 are required."
        )
    return cleaned


def load_price_csv(csv_path: str) -> pd.DataFrame:
    """Load and clean a price series CSV from disk."""
    raw = pd.read_csv(csv_path)
    return parse_price_dataframe(raw, source_label=csv_path)


def parse_price_csv_text(csv_text: str, source_label: str = "Uploaded CSV") -> pd.DataFrame:
    """Load and clean a price series CSV from raw text."""
    raw = pd.read_csv(io.StringIO(csv_text))
    return parse_price_dataframe(raw, source_label=source_label)


def classify_series(
    df: pd.DataFrame,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
) -> Tuple[List[State], List[str], np.ndarray, np.ndarray, pd.Series, np.ndarray, float, Optional[GaussianHMMResult]]:
    """Classify a cleaned price DataFrame into regimes.

    Returns
    -------
    states : List[State]
    state_sequence : List[str]
    returns : np.ndarray
    prices : np.ndarray (aligned with returns)
    dates : pd.Series (aligned with returns)
    rolling_vol : np.ndarray (annualized 20D rolling vol, aligned with returns)
    vol_median : float (median 20D annualized vol used in volatility_4 mode)
    hmm_result : Optional[GaussianHMMResult]
    """
    if regime_mode not in REGIME_DEFINITIONS:
        raise ValueError(f"Unsupported regime_mode '{regime_mode}'.")

    threshold = max(0.0005, min(0.05, float(threshold)))
    states = list(REGIME_DEFINITIONS[regime_mode])

    values = df["value"].to_numpy(dtype=float)
    returns_series = df["value"].pct_change()
    # Rolling 20-day annualized volatility & 20-day momentum
    roll_vol_series = returns_series.rolling(20, min_periods=5).std() * np.sqrt(252.0)
    roll_mom_series = df["value"].pct_change(20)

    # Drop first row where daily return is NaN
    valid_mask = returns_series.notna().to_numpy()
    returns = returns_series.to_numpy(dtype=float)[valid_mask]
    prices = values[valid_mask]
    dates = df["observation_date"].iloc[valid_mask].reset_index(drop=True)
    roll_vol = roll_vol_series.to_numpy(dtype=float)[valid_mask]
    roll_mom = roll_mom_series.to_numpy(dtype=float)[valid_mask]

    # Backfill initial rolling windows cleanly using strictly causal expanding std / first finite value
    finite_vol = roll_vol[np.isfinite(roll_vol)]
    vol_median = float(np.median(finite_vol)) if len(finite_vol) > 0 else 0.15
    first_valid_vol = float(finite_vol[0]) if len(finite_vol) > 0 else 0.15
    roll_vol = np.where(np.isfinite(roll_vol), roll_vol, first_valid_vol)
    roll_mom = np.where(np.isfinite(roll_mom), roll_mom, returns)

    hmm_result: Optional[GaussianHMMResult] = None
    state_sequence: List[str] = []
    if regime_mode == "returns_3":
        for r in returns:
            if r > threshold:
                state_sequence.append("Bull")
            elif r < -threshold:
                state_sequence.append("Bear")
            else:
                state_sequence.append("Sideways")
    elif regime_mode == "returns_5":
        outer = 2.0 * threshold
        for r in returns:
            if r <= -outer:
                state_sequence.append("Strong Bear")
            elif r < -threshold:
                state_sequence.append("Mild Bear")
            elif r <= threshold:
                state_sequence.append("Sideways")
            elif r < outer:
                state_sequence.append("Mild Bull")
            else:
                state_sequence.append("Strong Bull")
    elif regime_mode == "volatility_4":
        for v, m in zip(roll_vol, roll_mom):
            high_vol = v >= vol_median
            bullish = m >= 0.0
            if high_vol and not bullish:
                state_sequence.append("High-Vol Bear")
            elif not high_vol and not bullish:
                state_sequence.append("Low-Vol Bear")
            elif high_vol and bullish:
                state_sequence.append("High-Vol Bull")
            else:
                state_sequence.append("Low-Vol Bull")
    elif regime_mode in ("hmm_3", "hmm_4"):
        n_states = 3 if regime_mode == "hmm_3" else 4
        hmm_result = fit_gaussian_hmm(returns, roll_vol, n_states=n_states, n_starts=2, max_iter=55)
        state_sequence = [states[idx].name for idx in hmm_result.viterbi_states]
    elif regime_mode in ("t_hmm_3", "t_hmm_4"):
        n_states = 3 if regime_mode == "t_hmm_3" else 4
        hmm_result = fit_student_t_hmm(returns, roll_vol, n_states=n_states, n_starts=3, max_iter=65)
        state_sequence = [states[idx].name for idx in hmm_result.viterbi_states]

    return states, state_sequence, returns, prices, dates, roll_vol, vol_median, hmm_result


def compute_transition_matrix(
    state_sequence: Sequence[str],
    state_names: Sequence[str],
    returns: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build transition probability matrix P, raw counts C, and conditional next-day mean return matrix."""
    n = len(state_names)
    idx_map = {name: i for i, name in enumerate(state_names)}
    counts = np.zeros((n, n), dtype=int)
    ret_sums = np.zeros((n, n), dtype=float)

    for t in range(len(state_sequence) - 1):
        i = idx_map[state_sequence[t]]
        j = idx_map[state_sequence[t + 1]]
        counts[i, j] += 1
        if returns is not None and (t + 1) < len(returns):
            ret_sums[i, j] += float(returns[t + 1])

    probs = np.zeros((n, n), dtype=float)
    cond_returns = np.zeros((n, n), dtype=float)
    row_totals = counts.sum(axis=1)
    for i in range(n):
        if row_totals[i] > 0:
            probs[i] = counts[i] / row_totals[i]
            for j in range(n):
                if counts[i, j] > 0:
                    cond_returns[i, j] = ret_sums[i, j] / counts[i, j]
        else:
            probs[i] = np.full(n, 1.0 / n)
    return probs, counts, cond_returns


class MarkovChain:
    """Quantitative Markov chain with stochastic analytics, Monte Carlo, and backtesting."""

    def __init__(
        self,
        states: List[State],
        transition_matrix: np.ndarray,
        recommendations: Optional[Dict[str, List[str]]] = None,
        regime_mode: str = "returns_3",
    ) -> None:
        self.states = states
        self.state_names = [s.name for s in states]
        self.transition_matrix = np.asarray(transition_matrix, dtype=float)
        self.regime_mode = regime_mode
        self.recommendations = recommendations or {
            s.name: list(DEFAULT_RECOMMENDATIONS.get(s.name, [])) for s in states
        }

        num_states = len(self.states)
        if self.transition_matrix.shape != (num_states, num_states):
            raise ValueError(
                f"Transition matrix must be square with shape ({num_states}, {num_states})."
            )
        row_sums = self.transition_matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError("Each row of the transition matrix must sum to 1.")

        # Normalize minor floating drift
        self.transition_matrix = self.transition_matrix / self.transition_matrix.sum(axis=1, keepdims=True)

        # Optional data-driven fields populated by build_chain_from_dataframe
        self.threshold: float = 0.005
        self.vol_median: float = 0.15
        self.transition_counts: np.ndarray = np.zeros((num_states, num_states), dtype=int)
        self.cond_returns: np.ndarray = np.zeros((num_states, num_states), dtype=float)
        self.state_counts: Dict[str, int] = {s.name: 0 for s in states}
        self.state_sequence: List[str] = []
        self.returns: np.ndarray = np.array([], dtype=float)
        self.prices: np.ndarray = np.array([], dtype=float)
        self.return_dates: pd.Series = pd.Series(dtype="datetime64[ns]")
        self.rolling_vol: np.ndarray = np.array([], dtype=float)
        self.drawdown: np.ndarray = np.array([], dtype=float)
        self.metadata: Dict[str, Any] = {}
        self.stats: Dict[str, Any] = {}
        self.state_return_pools: Dict[str, np.ndarray] = {s.name: np.array([], dtype=float) for s in states}
        self.regime_stats: List[Dict[str, Any]] = []
        self.second_order: Dict[str, Any] = {}
        self.source_df: Optional[pd.DataFrame] = None
        self.rolling_mom: np.ndarray = np.array([], dtype=float)
        self.hmm_result: Optional[GaussianHMMResult] = None
        self.bootstrap_ci: Dict[str, Any] = {}
        self.chapman_kolmogorov: List[Dict[str, Any]] = []
        self.model_comparison: List[Dict[str, Any]] = []
        self.rolling_persistence: Dict[str, Any] = {}

    def state_index(self, state_name: str) -> int:
        target = state_name.strip().lower()
        for i, state in enumerate(self.states):
            if state.name.lower() == target or state.short_name.lower() == target:
                return i
        raise ValueError(f"Unknown state: {state_name}")

    def stationary_distribution(self) -> np.ndarray:
        """Compute the stationary distribution pi satisfying pi @ P = pi."""
        n = len(self.states)
        P = self.transition_matrix
        try:
            # Solve (P^T - I) pi = 0 with sum(pi) = 1 via least squares
            A = np.vstack([P.T - np.eye(n), np.ones((1, n))])
            b = np.zeros(n + 1)
            b[-1] = 1.0
            pi, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            pi = np.maximum(pi, 0.0)
            total = pi.sum()
            if total > 0 and np.allclose(pi @ P, pi, atol=1e-4):
                return pi / total
        except Exception:
            pass
        # Power iteration fallback
        pi = np.full(n, 1.0 / n)
        for _ in range(500):
            nxt = pi @ P
            if np.max(np.abs(nxt - pi)) < 1e-10:
                return nxt / nxt.sum()
            pi = nxt
        return pi / pi.sum()

    def spectral_metrics(self) -> Dict[str, Any]:
        """Compute eigenvalues, spectral gap, and mixing horizon."""
        eigvals = np.linalg.eigvals(self.transition_matrix)
        moduli = sorted((float(abs(v)) for v in eigvals), reverse=True)
        second_eig = moduli[1] if len(moduli) > 1 else 0.0
        spectral_gap = max(0.0, 1.0 - second_eig)

        pi = self.stationary_distribution()
        mixing_steps = 1
        cur = self.transition_matrix.copy()
        for step in range(1, 101):
            tv_dist = float(np.max(0.5 * np.sum(np.abs(cur - pi[None, :]), axis=1)))
            if tv_dist < 0.01:
                mixing_steps = step
                break
            cur = cur @ self.transition_matrix
            mixing_steps = step

        return {
            "second_eigenvalue": _safe_float(second_eig),
            "spectral_gap": _safe_float(spectral_gap),
            "mixing_steps_1pct": int(mixing_steps),
        }

    def mean_first_passage_times(self) -> List[List[Optional[float]]]:
        """Compute expected steps from state i to first reach state j (and recurrence time on diagonal)."""
        n = len(self.states)
        P = self.transition_matrix
        pi = self.stationary_distribution()
        W = np.tile(pi, (n, 1))
        try:
            Z = np.linalg.inv(np.eye(n) - P + W)
        except np.linalg.LinAlgError:
            Z = np.linalg.pinv(np.eye(n) - P + W)

        mfpt: List[List[Optional[float]]] = []
        for i in range(n):
            row: List[Optional[float]] = []
            for j in range(n):
                if pi[j] <= 1e-9:
                    row.append(None)
                elif i == j:
                    row.append(round(_safe_float(1.0 / pi[j]), 2))
                else:
                    val = (Z[j, j] - Z[i, j]) / pi[j]
                    row.append(round(max(1.0, _safe_float(val)), 2))
            mfpt.append(row)
        return mfpt

    def next_state_probs(self, state_name: str, steps: int = 1) -> List[Tuple[str, float]]:
        if steps < 1:
            raise ValueError("Steps must be a positive integer.")
        idx = self.state_index(state_name)
        mat_power = np.linalg.matrix_power(self.transition_matrix, steps)
        probs = mat_power[idx]
        result = [(self.states[j].name, float(probs[j])) for j in range(len(self.states))]
        return sorted(result, key=lambda x: x[1], reverse=True)

    def probability_trajectory(self, state_name: str, max_steps: int = 20) -> Dict[str, Any]:
        """Return step-by-step probability distributions for t+1 .. t+max_steps."""
        max_steps = max(1, min(120, int(max_steps)))
        idx = self.state_index(state_name)
        n = len(self.states)
        vec = np.zeros(n, dtype=float)
        vec[idx] = 1.0

        steps_axis = list(range(1, max_steps + 1))
        series: Dict[str, List[float]] = {s.name: [] for s in self.states}
        for _ in steps_axis:
            vec = vec @ self.transition_matrix
            for j, st in enumerate(self.states):
                series[st.name].append(round(_safe_float(vec[j]), 5))

        pi = self.stationary_distribution()
        return {
            "steps": steps_axis,
            "series": series,
            "stationary": {st.name: round(_safe_float(pi[j]), 5) for j, st in enumerate(self.states)},
        }

    def simulate(self, state_name: str, steps: int = 10, seed: Optional[int] = None) -> List[str]:
        idx = self.state_index(state_name)
        rng = np.random.default_rng(seed)
        path = [self.states[idx].name]
        current_idx = idx
        for _ in range(steps):
            probs = self.transition_matrix[current_idx]
            next_idx = int(rng.choice(len(self.states), p=probs))
            path.append(self.states[next_idx].name)
            current_idx = next_idx
        return path

    def get_recommendations(self, state_name: str) -> List[str]:
        idx = self.state_index(state_name)
        canonical = self.states[idx].name
        return list(self.recommendations.get(canonical, []))

    def run_monte_carlo(
        self,
        start_state: Optional[str] = None,
        horizon: int = 30,
        n_paths: int = 500,
        initial_price: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run Markov-conditioned Monte Carlo price simulation using empirical state returns."""
        horizon = max(5, min(126, int(horizon)))
        n_paths = max(50, min(2000, int(n_paths)))

        if start_state is None:
            start_state = self.metadata.get("current_state") or self.states[-1].name
        start_idx = self.state_index(start_state)

        if initial_price is None:
            initial_price = _safe_float(self.metadata.get("latest_close"), 100.0)
        initial_price = max(1e-4, float(initial_price))

        rng = np.random.default_rng(seed)
        n_states = len(self.states)
        cdf = np.cumsum(self.transition_matrix, axis=1)
        cdf[:, -1] = 1.0

        # Prepare per-state empirical return pools (fallback to synthetic normal if empty)
        pools: List[np.ndarray] = []
        fallback_all = self.returns if len(self.returns) > 0 else np.array([0.0004, -0.0004, 0.005, -0.005])
        for st in self.states:
            pool = self.state_return_pools.get(st.name, np.array([], dtype=float))
            if len(pool) == 0:
                pool = fallback_all
            pools.append(pool)

        price_paths = np.empty((n_paths, horizon + 1), dtype=float)
        price_paths[:, 0] = initial_price
        cur_states = np.full(n_paths, start_idx, dtype=int)

        for t in range(1, horizon + 1):
            u = rng.random(n_paths)
            # Vectorized categorical transition via CDF lookup
            row_cdfs = cdf[cur_states]
            nxt_states = (u[:, None] > row_cdfs).sum(axis=1)
            nxt_states = np.minimum(nxt_states, n_states - 1)

            step_rets = np.empty(n_paths, dtype=float)
            for s_idx in range(n_states):
                mask = nxt_states == s_idx
                count = int(mask.sum())
                if count > 0:
                    pool = pools[s_idx]
                    step_rets[mask] = pool[rng.integers(0, len(pool), size=count)]

            price_paths[:, t] = price_paths[:, t - 1] * (1.0 + step_rets)
            cur_states = nxt_states

        percentiles_keys = [5, 10, 25, 50, 75, 90, 95]
        pct_values = np.percentile(price_paths, percentiles_keys, axis=0)
        bands = {
            f"p{p}": [round(_safe_float(v), 2) for v in pct_values[i]]
            for i, p in enumerate(percentiles_keys)
        }

        terminal_prices = price_paths[:, -1]
        terminal_returns = (terminal_prices / initial_price) - 1.0

        # Path-level max drawdowns
        running_peaks = np.maximum.accumulate(price_paths, axis=1)
        path_drawdowns = (price_paths / running_peaks) - 1.0
        path_max_dd = path_drawdowns.min(axis=1)

        var_95 = float(np.percentile(terminal_returns, 5))
        tail_mask = terminal_returns <= var_95
        cvar_95 = float(terminal_returns[tail_mask].mean()) if np.any(tail_mask) else var_95

        # Build histogram of terminal returns (24 bins)
        counts_hist, bin_edges = np.histogram(terminal_returns * 100.0, bins=24)
        histogram = [
            {
                "low": round(_safe_float(bin_edges[i]), 2),
                "high": round(_safe_float(bin_edges[i + 1]), 2),
                "mid": round(_safe_float(0.5 * (bin_edges[i] + bin_edges[i + 1])), 2),
                "count": int(counts_hist[i]),
            }
            for i in range(len(counts_hist))
        ]

        # Select 12 representative sample paths for background texture
        sample_count = min(12, n_paths)
        sample_indices = np.linspace(0, n_paths - 1, sample_count, dtype=int)
        sample_paths = [
            [round(_safe_float(v), 2) for v in price_paths[i]] for i in sample_indices
        ]

        return {
            "start_state": self.states[start_idx].name,
            "horizon": horizon,
            "n_paths": n_paths,
            "initial_price": round(initial_price, 2),
            "days": list(range(0, horizon + 1)),
            "bands": bands,
            "sample_paths": sample_paths,
            "histogram": histogram,
            "summary": {
                "expected_price": round(_safe_float(terminal_prices.mean()), 2),
                "median_price": round(_safe_float(np.median(terminal_prices)), 2),
                "p10_price": round(_safe_float(np.percentile(terminal_prices, 10)), 2),
                "p90_price": round(_safe_float(np.percentile(terminal_prices, 90)), 2),
                "expected_return": round(_safe_float(terminal_returns.mean()), 5),
                "median_return": round(_safe_float(np.median(terminal_returns)), 5),
                "prob_positive": round(_safe_float(np.mean(terminal_returns > 0)), 4),
                "var_95": round(_safe_float(var_95), 5),
                "cvar_95": round(_safe_float(cvar_95), 5),
                "median_max_drawdown": round(_safe_float(np.median(path_max_dd)), 5),
            },
        }

    def run_backtest(
        self,
        strategy_type: str = "signal_map",
        state_weights: Optional[Dict[str, float]] = None,
        train_ratio: float = 0.6,
        cost_bps: float = 5.0,
        cash_rate: float = 0.04,
        refit_window: int = 63,
        split_idx_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a strict walk-forward out-of-sample Markov regime backtest vs Buy & Hold.

        - Transitions and state means are estimated ONLY on past observations (no look-ahead).
        - Exposure decided at close of day t applies to return of day t+1.
        """
        n_obs = len(self.returns)
        if n_obs < 60:
            raise ValueError("Need at least 60 trading days in the selected window to run a walk-forward backtest.")

        train_ratio = max(0.25, min(0.85, float(train_ratio)))
        cost_rate = max(0.0, min(100.0, float(cost_bps))) / 10000.0
        daily_cash = max(0.0, min(0.15, float(cash_rate))) / 252.0
        refit_window = max(20, min(252, int(refit_window)))

        if split_idx_override is not None:
            split_idx = max(30, min(n_obs - 5, int(split_idx_override)))
        else:
            split_idx = max(30, min(n_obs - 25, int(n_obs * train_ratio)))

        default_map = DEFAULT_BACKTEST_WEIGHTS.get(self.regime_mode, {})
        weights_map: Dict[str, float] = {}
        for st in self.states:
            if state_weights and st.name in state_weights:
                weights_map[st.name] = max(0.0, min(1.5, float(state_weights[st.name])))
            else:
                weights_map[st.name] = float(default_map.get(st.name, 0.5))

        idx_map = {s.name: i for i, s in enumerate(self.states)}
        n_states = len(self.states)
        weight_vec = np.array([weights_map[s.name] for s in self.states], dtype=float)
        is_hmm = self.regime_mode in ("hmm_3", "hmm_4", "t_hmm_3", "t_hmm_4")
        is_t_hmm = self.regime_mode in ("t_hmm_3", "t_hmm_4")
        is_vol4 = self.regime_mode == "volatility_4"
        raw_obs_all = (
            np.column_stack([self.returns, np.log(np.maximum(self.rolling_vol, 1e-4))])
            if is_hmm
            else None
        )

        # Strictly causal helper to fit expanding-window model on observations [0:cutoff) ONLY
        def fit_up_to(cutoff: int) -> Dict[str, Any]:
            ret_slice = self.returns[:cutoff]
            if is_hmm:
                assert raw_obs_all is not None
                if is_t_hmm:
                    hmm_fit = fit_student_t_hmm(
                        ret_slice,
                        self.rolling_vol[:cutoff],
                        n_states=n_states,
                        n_starts=2,
                        max_iter=40,
                    )
                else:
                    hmm_fit = fit_gaussian_hmm(
                        ret_slice,
                        self.rolling_vol[:cutoff],
                        n_states=n_states,
                        n_starts=2,
                        max_iter=45,
                    )
                mu_fit = np.zeros(n_states, dtype=float)
                for s_i in range(n_states):
                    mask_s = hmm_fit.viterbi_states == s_i
                    mu_fit[s_i] = float(ret_slice[mask_s].mean()) if np.any(mask_s) else 0.0
                return {"P": hmm_fit.A, "mu": mu_fit, "hmm": hmm_fit, "vol_med": 0.15}

            if is_vol4:
                vol_slice = self.rolling_vol[:cutoff]
                mom_slice = self.rolling_mom[:cutoff] if len(self.rolling_mom) >= cutoff else ret_slice
                vol_med_local = float(np.median(vol_slice))
                seq_slice: List[str] = []
                for v, m in zip(vol_slice, mom_slice):
                    if v >= vol_med_local and m < 0.0:
                        seq_slice.append("High-Vol Bear")
                    elif v < vol_med_local and m < 0.0:
                        seq_slice.append("Low-Vol Bear")
                    elif v >= vol_med_local and m >= 0.0:
                        seq_slice.append("High-Vol Bull")
                    else:
                        seq_slice.append("Low-Vol Bull")
            else:
                vol_med_local = 0.15
                seq_slice = self.state_sequence[:cutoff]

            P_fit, _, _ = compute_transition_matrix(seq_slice, self.state_names, ret_slice)
            mu_fit = np.zeros(n_states, dtype=float)
            for s_i, s_name in enumerate(self.state_names):
                vals = [ret_slice[k] for k in range(len(seq_slice)) if seq_slice[k] == s_name]
                mu_fit[s_i] = float(np.mean(vals)) if vals else 0.0
            return {"P": P_fit, "mu": mu_fit, "hmm": None, "vol_med": vol_med_local}

        model_cur = fit_up_to(split_idx)
        last_fit = split_idx
        hmm_filtered_block: Optional[np.ndarray] = None
        if is_hmm and raw_obs_all is not None:
            hmm_filtered_block, _, _ = model_cur["hmm"].filter_raw(raw_obs_all[: min(n_obs, split_idx + refit_window)])

        # Walk-forward OOS simulation
        strat_rets: List[float] = []
        bh_rets: List[float] = []
        exposures: List[float] = []
        dates_oos: List[str] = []
        prev_exp = 0.0
        total_turnover = 0.0
        rebalance_count = 0

        for t in range(split_idx, n_obs - 1):
            if (t - last_fit) >= refit_window:
                model_cur = fit_up_to(t)
                last_fit = t
                if is_hmm and raw_obs_all is not None:
                    hmm_filtered_block, _, _ = model_cur["hmm"].filter_raw(
                        raw_obs_all[: min(n_obs, t + refit_window)]
                    )

            P_cur = model_cur["P"]
            mu_cur = model_cur["mu"]

            if is_hmm and hmm_filtered_block is not None:
                # Causal filtered belief alpha_t = P(S_t | y_{1:t})
                alpha_t = hmm_filtered_block[t]
                if strategy_type == "prob_weighted":
                    next_probs = alpha_t @ P_cur
                    exp_next_ret = float(next_probs @ mu_cur)
                    scale = max(float(np.std(self.returns[: t + 1])) * 0.25, 0.0005)
                    target_exp = float(np.clip(0.5 + 0.5 * math.tanh(exp_next_ret / scale), 0.0, 1.0))
                else:
                    # Smooth probability-blended regime allocation
                    target_exp = float(alpha_t @ weight_vec)
            else:
                if is_vol4:
                    v_t = self.rolling_vol[t]
                    m_t = self.rolling_mom[t] if t < len(self.rolling_mom) else self.returns[t]
                    vm = model_cur["vol_med"]
                    if v_t >= vm and m_t < 0.0:
                        cur_state_name = "High-Vol Bear"
                    elif v_t < vm and m_t < 0.0:
                        cur_state_name = "Low-Vol Bear"
                    elif v_t >= vm and m_t >= 0.0:
                        cur_state_name = "High-Vol Bull"
                    else:
                        cur_state_name = "Low-Vol Bull"
                else:
                    cur_state_name = self.state_sequence[t]
                cur_i = idx_map[cur_state_name]

                if strategy_type == "prob_weighted":
                    exp_next_ret = float(P_cur[cur_i] @ mu_cur)
                    scale = max(float(np.std(self.returns[: t + 1])) * 0.25, 0.0005)
                    target_exp = float(np.clip(0.5 + 0.5 * math.tanh(exp_next_ret / scale), 0.0, 1.0))
                else:
                    target_exp = weights_map[cur_state_name]

            turnover = abs(target_exp - prev_exp)
            if turnover > 1e-4:
                rebalance_count += 1
            total_turnover += turnover

            nxt_ret = float(self.returns[t + 1])
            strat_r = target_exp * nxt_ret + (1.0 - target_exp) * daily_cash - turnover * cost_rate
            strat_rets.append(strat_r)
            bh_rets.append(nxt_ret)
            exposures.append(target_exp)
            dates_oos.append(self.return_dates.iloc[t + 1].strftime("%Y-%m-%d"))
            prev_exp = target_exp

        strat_arr = np.asarray(strat_rets, dtype=float)
        bh_arr = np.asarray(bh_rets, dtype=float)

        strat_eq = 10000.0 * np.cumprod(1.0 + strat_arr)
        bh_eq = 10000.0 * np.cumprod(1.0 + bh_arr)
        strat_dd = (strat_eq / np.maximum.accumulate(strat_eq)) - 1.0
        bh_dd = (bh_eq / np.maximum.accumulate(bh_eq)) - 1.0

        def compute_metrics(ret_arr: np.ndarray, eq_arr: np.ndarray, dd_arr: np.ndarray) -> Dict[str, float]:
            days = len(ret_arr)
            years = max(days / 252.0, 1e-6)
            total_ret = float(eq_arr[-1] / 10000.0 - 1.0)
            cagr = float((eq_arr[-1] / 10000.0) ** (1.0 / years) - 1.0) if eq_arr[-1] > 0 else -1.0
            ann_vol = float(ret_arr.std(ddof=1) * np.sqrt(252.0)) if days > 1 else 0.0
            excess = ret_arr - daily_cash
            sharpe = float((excess.mean() * 252.0) / ann_vol) if ann_vol > 1e-9 else 0.0
            downside = excess[excess < 0]
            downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0)) if len(downside) > 0 else 0.0
            sortino = float((excess.mean() * 252.0) / downside_vol) if downside_vol > 1e-9 else 0.0
            max_dd = float(dd_arr.min())
            calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
            win_rate = float(np.mean(ret_arr > 0))
            return {
                "final_value": round(_safe_float(eq_arr[-1]), 2),
                "total_return": round(_safe_float(total_ret), 5),
                "cagr": round(_safe_float(cagr), 5),
                "annualized_volatility": round(_safe_float(ann_vol), 5),
                "sharpe": round(_safe_float(sharpe), 3),
                "sortino": round(_safe_float(sortino), 3),
                "max_drawdown": round(_safe_float(max_dd), 5),
                "calmar": round(_safe_float(calmar), 3),
                "win_rate": round(_safe_float(win_rate), 4),
            }

        # Downsample very long curves slightly only if > 650 points? Actually 2500 pts is tiny in JSON (~60KB),
        # keep full precision up to 1000 points or stride evenly for crisp fast rendering.
        step = max(1, len(dates_oos) // 700)
        idx_slice = list(range(0, len(dates_oos), step))
        if idx_slice[-1] != len(dates_oos) - 1:
            idx_slice.append(len(dates_oos) - 1)

        return {
            "config": {
                "strategy_type": strategy_type,
                "state_weights": weights_map,
                "train_ratio": round(train_ratio, 3),
                "train_days": int(split_idx),
                "oos_days": int(len(dates_oos)),
                "oos_start": dates_oos[0],
                "oos_end": dates_oos[-1],
                "cost_bps": round(float(cost_bps), 2),
                "cash_rate": round(float(cash_rate), 4),
                "refit_window": int(refit_window),
            },
            "metrics": {
                "strategy": compute_metrics(strat_arr, strat_eq, strat_dd),
                "benchmark": compute_metrics(bh_arr, bh_eq, bh_dd),
                "avg_exposure": round(_safe_float(np.mean(exposures)), 4),
                "rebalances": int(rebalance_count),
                "annualized_turnover": round(_safe_float(total_turnover / max(len(dates_oos) / 252.0, 1e-6)), 2),
            },
            "series": {
                "dates": [dates_oos[i] for i in idx_slice],
                "strategy_equity": [round(_safe_float(strat_eq[i]), 2) for i in idx_slice],
                "benchmark_equity": [round(_safe_float(bh_eq[i]), 2) for i in idx_slice],
                "strategy_drawdown": [round(_safe_float(strat_dd[i] * 100.0), 3) for i in idx_slice],
                "benchmark_drawdown": [round(_safe_float(bh_dd[i] * 100.0), 3) for i in idx_slice],
                "exposure": [round(_safe_float(exposures[i] * 100.0), 1) for i in idx_slice],
            },
        }

    def to_dashboard_payload(self, dataset_id: str = "sp500", dataset_name: str = "S&P 500") -> Dict[str, Any]:
        """Serialize the complete quantitative dashboard snapshot."""
        pi = self.stationary_distribution()
        delta_matrix = self.transition_matrix - pi[None, :]
        spectral = self.spectral_metrics()
        mfpt = self.mean_first_passage_times()

        # Series payload (cleanly downsampled only if > 900 pts, preserving endpoints)
        n_pts = len(self.returns)
        stride = max(1, n_pts // 850) if n_pts > 0 else 1
        indices = list(range(0, n_pts, stride))
        if n_pts > 0 and indices[-1] != n_pts - 1:
            indices.append(n_pts - 1)

        idx_map = {s.name: i for i, s in enumerate(self.states)}
        history: Dict[str, Any] = {
            "dates": [self.return_dates.iloc[i].strftime("%Y-%m-%d") for i in indices] if n_pts > 0 else [],
            "prices": [round(_safe_float(self.prices[i]), 2) for i in indices] if n_pts > 0 else [],
            "returns_pct": [round(_safe_float(self.returns[i] * 100.0), 3) for i in indices] if n_pts > 0 else [],
            "drawdown_pct": [round(_safe_float(self.drawdown[i] * 100.0), 3) for i in indices] if n_pts > 0 else [],
            "rolling_vol_pct": [round(_safe_float(self.rolling_vol[i] * 100.0), 2) for i in indices] if n_pts > 0 else [],
            "state_indices": [idx_map[self.state_sequence[i]] for i in indices] if n_pts > 0 else [],
        }

        hmm_payload: Optional[Dict[str, Any]] = None
        if self.hmm_result is not None and n_pts > 0:
            history["filtered_probs"] = [
                [round(_safe_float(v), 4) for v in self.hmm_result.filtered_probs[i]] for i in indices
            ]
            history["smoothed_probs"] = [
                [round(_safe_float(v), 4) for v in self.hmm_result.smoothed_probs[i]] for i in indices
            ]
            history["entropy"] = [round(_safe_float(self.hmm_result.entropy[i]), 4) for i in indices]
            hmm_payload = {
                "active": True,
                "family": "student_t" if isinstance(self.hmm_result, StudentTHMMResult) else "gaussian",
                "converged": self.hmm_result.converged,
                "n_iter": self.hmm_result.n_iter,
                "log_likelihood": round(_safe_float(self.hmm_result.log_likelihood), 2),
                "current_entropy": round(_safe_float(self.hmm_result.entropy[-1]), 4),
                "current_filtered": [round(_safe_float(v), 4) for v in self.hmm_result.filtered_probs[-1]],
                "nus": (
                    [round(_safe_float(v), 2) for v in self.hmm_result.nus]
                    if isinstance(self.hmm_result, StudentTHMMResult)
                    else None
                ),
            }
        else:
            history["filtered_probs"] = None
            history["smoothed_probs"] = None
            history["entropy"] = None

        return {
            "dataset": {"id": dataset_id, "name": dataset_name},
            "regime_mode": self.regime_mode,
            "states": [
                {
                    "name": s.name,
                    "short_name": s.short_name,
                    "description": s.description,
                    "color": s.color,
                    "order": s.order,
                }
                for s in self.states
            ],
            "matrix": [[round(_safe_float(v), 5) for v in row] for row in self.transition_matrix],
            "counts": self.transition_counts.tolist(),
            "delta_matrix": [[round(_safe_float(v), 5) for v in row] for row in delta_matrix],
            "cond_returns": [[round(_safe_float(v * 100.0), 4) for v in row] for row in self.cond_returns],
            "bootstrap_ci": self.bootstrap_ci,
            "chapman_kolmogorov": self.chapman_kolmogorov,
            "model_comparison": self.model_comparison,
            "rolling_persistence": self.rolling_persistence,
            "hmm": hmm_payload,
            "stationary": [round(_safe_float(v), 5) for v in pi],
            "mfpt": mfpt,
            "spectral": spectral,
            "metadata": self.metadata,
            "stats": self.stats,
            "state_counts": self.state_counts,
            "regime_stats": self.regime_stats,
            "second_order": self.second_order,
            "default_backtest_weights": DEFAULT_BACKTEST_WEIGHTS.get(self.regime_mode, {}),
            "history": history,
        }


def _compute_streak_stats(state_sequence: Sequence[str], state_names: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, int], int]:
    """Compute empirical average streak length, max streak length per state, and current streak."""
    streaks: Dict[str, List[int]] = {name: [] for name in state_names}
    if not state_sequence:
        return ({n: 0.0 for n in state_names}, {n: 0 for n in state_names}, 0)

    cur = state_sequence[0]
    run_len = 1
    for s in state_sequence[1:]:
        if s == cur:
            run_len += 1
        else:
            streaks[cur].append(run_len)
            cur = s
            run_len = 1
    streaks[cur].append(run_len)
    current_streak = run_len

    avg_streaks = {n: (float(np.mean(streaks[n])) if streaks[n] else 0.0) for n in state_names}
    max_streaks = {n: (int(max(streaks[n])) if streaks[n] else 0) for n in state_names}
    return avg_streaks, max_streaks, current_streak


def _compute_second_order_analysis(
    state_sequence: Sequence[str],
    state_names: Sequence[str],
    first_order_P: np.ndarray,
) -> Dict[str, Any]:
    """Compute 2nd-order transitions P(S_t | S_{t-2}, S_{t-1}) and divergence vs 1st-order."""
    idx_map = {name: i for i, name in enumerate(state_names)}
    n = len(state_names)
    pair_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    for t in range(2, len(state_sequence)):
        pair = (state_sequence[t - 2], state_sequence[t - 1])
        pair_counts[pair][state_sequence[t]] += 1

    rows: List[Dict[str, Any]] = []
    for (s_prev2, s_prev1), nxt_counter in pair_counts.items():
        total = sum(nxt_counter.values())
        if total < 8:
            continue
        p2 = np.array([nxt_counter.get(name, 0) / total for name in state_names], dtype=float)
        p1 = first_order_P[idx_map[s_prev1]]
        tv_shift = float(0.5 * np.sum(np.abs(p2 - p1)))
        rows.append(
            {
                "prev2": s_prev2,
                "prev1": s_prev1,
                "pair_label": f"{s_prev2} → {s_prev1}",
                "sample_size": int(total),
                "probs": [round(_safe_float(v), 4) for v in p2],
                "first_order_probs": [round(_safe_float(v), 4) for v in p1],
                "deltas": [round(_safe_float(p2[k] - p1[k]), 4) for k in range(n)],
                "tv_divergence": round(_safe_float(tv_shift), 4),
            }
        )

    rows.sort(key=lambda r: r["tv_divergence"], reverse=True)
    current_pair = None
    if len(state_sequence) >= 2:
        cp = (state_sequence[-2], state_sequence[-1])
        matching = [r for r in rows if r["prev2"] == cp[0] and r["prev1"] == cp[1]]
        current_pair = matching[0] if matching else None

    avg_divergence = float(np.mean([r["tv_divergence"] for r in rows])) if rows else 0.0
    return {
        "rows": rows[:15],
        "current_pair": current_pair,
        "avg_tv_divergence": round(_safe_float(avg_divergence), 4),
    }


def build_chain_from_dataframe(
    df: pd.DataFrame,
    regime_mode: str = "returns_3",
    threshold: float = 0.005,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> MarkovChain:
    """Build a fully populated MarkovChain from a cleaned price DataFrame with optional date filter."""
    full_min_date = df["observation_date"].iloc[0].strftime("%Y-%m-%d")
    full_max_date = df["observation_date"].iloc[-1].strftime("%Y-%m-%d")

    sliced = df
    if start_date:
        sliced = sliced[sliced["observation_date"] >= pd.to_datetime(start_date)]
    if end_date:
        sliced = sliced[sliced["observation_date"] <= pd.to_datetime(end_date)]
    sliced = sliced.reset_index(drop=True)

    if len(sliced) < 25:
        raise ValueError(
            f"Selected date window has only {len(sliced)} trading days; please select at least 25 trading days."
        )

    states, state_sequence, returns, prices, dates, rolling_vol, vol_median, hmm_result = classify_series(
        sliced, regime_mode=regime_mode, threshold=threshold
    )
    state_names = [s.name for s in states]
    P_emp, counts, cond_returns = compute_transition_matrix(state_sequence, state_names, returns)
    # In HMM modes, use the learned EM transition matrix A; in discrete modes use empirical MLE P_emp
    P = hmm_result.A if hmm_result is not None else P_emp

    chain = MarkovChain(states, P, regime_mode=regime_mode)
    chain.source_df = sliced
    chain.threshold = float(threshold)
    chain.vol_median = vol_median
    chain.transition_counts = counts
    chain.cond_returns = cond_returns
    chain.state_sequence = state_sequence
    chain.returns = returns
    chain.prices = prices
    chain.return_dates = dates
    chain.rolling_vol = rolling_vol
    roll_mom_full = sliced["value"].pct_change(20).to_numpy(dtype=float)[1:]
    chain.rolling_mom = np.where(np.isfinite(roll_mom_full), roll_mom_full, returns)
    chain.hmm_result = hmm_result

    # Phase 1 statistical diagnostics
    chain.bootstrap_ci = bootstrap_transition_cis(P, counts, n_boot=600, seed=2026)
    chain.chapman_kolmogorov = chapman_kolmogorov_tests(state_sequence, state_names, P, horizons=(2, 5, 10))
    chain.model_comparison = compute_model_comparison(
        state_sequence,
        state_names,
        P_emp,
        counts,
        hmm_log_likelihood=hmm_result.log_likelihood if hmm_result is not None else None,
        hmm_n_states=hmm_result.n_states if hmm_result is not None else None,
    )
    chain.rolling_persistence = compute_rolling_persistence(
        state_sequence, dates.tolist(), state_names, window=252, step=10
    )

    running_peak = np.maximum.accumulate(prices)
    chain.drawdown = (prices / running_peak) - 1.0

    counts_by_state = Counter(state_sequence)
    chain.state_counts = {name: int(counts_by_state.get(name, 0)) for name in state_names}

    # Per-state empirical return pools & stats
    pi = chain.stationary_distribution()
    avg_streaks, max_streaks, current_streak = _compute_streak_stats(state_sequence, state_names)
    total_obs = len(state_sequence)

    regime_stats: List[Dict[str, Any]] = []
    for i, st in enumerate(states):
        mask = np.array([s == st.name for s in state_sequence], dtype=bool)
        pool = returns[mask]
        chain.state_return_pools[st.name] = pool
        p_ii = float(P[i, i])
        theo_sojourn = (1.0 / (1.0 - p_ii)) if p_ii < 0.9999 else 999.0
        mean_r = float(pool.mean()) if len(pool) > 0 else 0.0
        vol_r = float(pool.std(ddof=1)) if len(pool) > 1 else 0.0
        best_r = float(pool.max()) if len(pool) > 0 else 0.0
        worst_r = float(pool.min()) if len(pool) > 0 else 0.0
        regime_stats.append(
            {
                "name": st.name,
                "short_name": st.short_name,
                "color": st.color,
                "count": int(len(pool)),
                "empirical_share": round(_safe_float(len(pool) / total_obs), 5),
                "stationary_share": round(_safe_float(pi[i]), 5),
                "self_persistence": round(_safe_float(p_ii), 5),
                "theoretical_sojourn": round(_safe_float(theo_sojourn), 2),
                "empirical_avg_streak": round(_safe_float(avg_streaks[st.name]), 2),
                "max_streak": int(max_streaks[st.name]),
                "mean_daily_return": round(_safe_float(mean_r), 6),
                "daily_volatility": round(_safe_float(vol_r), 6),
                "best_day": round(_safe_float(best_r), 5),
                "worst_day": round(_safe_float(worst_r), 5),
            }
        )
    chain.regime_stats = regime_stats
    chain.second_order = _compute_second_order_analysis(state_sequence, state_names, P)

    # Portfolio / index-level summary stats
    mean_ret = float(returns.mean())
    vol_daily = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    ann_ret = mean_ret * 252.0
    ann_vol = vol_daily * np.sqrt(252.0)
    years = max(len(returns) / 252.0, 1e-6)
    total_return = float(prices[-1] / sliced["value"].iloc[0] - 1.0)
    cagr = float((prices[-1] / sliced["value"].iloc[0]) ** (1.0 / years) - 1.0)
    sharpe = (ann_ret / ann_vol) if ann_vol > 1e-9 else 0.0
    max_dd = float(chain.drawdown.min())
    best_idx = int(np.argmax(returns))
    worst_idx = int(np.argmin(returns))

    # Dominant transition (highest raw count)
    flat_max = int(np.argmax(counts))
    dom_i, dom_j = divmod(flat_max, len(states))

    chain.metadata = {
        "latest_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "start_date": dates.iloc[0].strftime("%Y-%m-%d"),
        "dataset_min_date": full_min_date,
        "dataset_max_date": full_max_date,
        "latest_close": round(_safe_float(prices[-1]), 2),
        "latest_return": round(_safe_float(returns[-1]), 6),
        "num_observations": int(total_obs),
        "threshold": round(float(threshold), 5),
        "vol_median": round(_safe_float(vol_median), 5),
        "current_state": state_sequence[-1],
        "current_streak": int(current_streak),
        "dominant_transition": {
            "from": state_names[dom_i],
            "to": state_names[dom_j],
            "count": int(counts[dom_i, dom_j]),
            "prob": round(_safe_float(P[dom_i, dom_j]), 4),
        },
        "state_counts": chain.state_counts,
    }

    chain.stats = {
        "total_return": round(_safe_float(total_return), 5),
        "cagr": round(_safe_float(cagr), 5),
        "mean_return": round(_safe_float(mean_ret), 6),
        "volatility": round(_safe_float(vol_daily), 6),
        "best_day": round(_safe_float(returns[best_idx]), 5),
        "best_day_date": dates.iloc[best_idx].strftime("%Y-%m-%d"),
        "worst_day": round(_safe_float(returns[worst_idx]), 5),
        "worst_day_date": dates.iloc[worst_idx].strftime("%Y-%m-%d"),
        "annualized_return": round(_safe_float(ann_ret), 5),
        "annualized_volatility": round(_safe_float(ann_vol), 5),
        "sharpe_ratio": round(_safe_float(sharpe), 3),
        "max_drawdown": round(_safe_float(max_dd), 5),
        "current_drawdown": round(_safe_float(chain.drawdown[-1]), 5),
        "current_vol_20d": round(_safe_float(rolling_vol[-1]), 5),
    }
    return chain


def create_chain_from_csv(
    csv_path: str,
    threshold: float = 0.005,
    regime_mode: str = "returns_3",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> MarkovChain:
    """Backward-compatible helper to create a MarkovChain directly from a CSV path."""
    df = load_price_csv(csv_path)
    return build_chain_from_dataframe(
        df,
        regime_mode=regime_mode,
        threshold=threshold,
        start_date=start_date,
        end_date=end_date,
    )


def create_default_chain() -> MarkovChain:
    """Create a synthetic fallback Markov chain when no CSV data is available."""
    states = list(REGIME_DEFINITIONS["returns_3"])
    transition_matrix = np.array(
        [
            [0.55, 0.20, 0.25],  # Bear
            [0.25, 0.35, 0.40],  # Sideways
            [0.20, 0.15, 0.65],  # Bull
        ],
        dtype=float,
    )
    chain = MarkovChain(states, transition_matrix, regime_mode="returns_3")
    chain.metadata = {
        "latest_date": None,
        "start_date": None,
        "dataset_min_date": None,
        "dataset_max_date": None,
        "latest_close": 5000.0,
        "latest_return": 0.0,
        "num_observations": 0,
        "threshold": 0.005,
        "vol_median": 0.15,
        "current_state": "Bull",
        "current_streak": 1,
        "dominant_transition": {"from": "Bull", "to": "Bull", "count": 0, "prob": 0.65},
        "state_counts": {s.name: 0 for s in states},
    }
    chain.stats = {
        "total_return": 0.0,
        "cagr": 0.0,
        "mean_return": 0.0,
        "volatility": 0.0,
        "best_day": 0.0,
        "best_day_date": None,
        "worst_day": 0.0,
        "worst_day_date": None,
        "annualized_return": 0.0,
        "annualized_volatility": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown": 0.0,
        "current_drawdown": 0.0,
        "current_vol_20d": 0.0,
    }
    return chain
