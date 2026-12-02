"""
investor_insights.py
--------------------

Phase 12 (v8.5) Plain-English Investor Analytics Engine:
- Portfolio Health Score (0-100) & Letter Grade (A+ .. D) with actionable checklist
- Historical Crash Test Simulator (COVID-19, 2022 Bear, Tech -25%, Stagflation, Flash Crash)
- Markov-Regime DCA / Wealth Goal Monte Carlo Planner (P10 / P50 / P90 + Goal Odds)
- Multi-Broker CSV Holdings Importer (Fidelity / Schwab / Robinhood / IBKR / Generic)
"""

from __future__ import annotations

import csv
import io
import math
import re
from typing import Any, Dict, List, Optional

import numpy as np

from model import MarkovChain


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _score_to_grade(score: float) -> str:
    if score >= 93:
        return "A+"
    if score >= 88:
        return "A"
    if score >= 82:
        return "A-"
    if score >= 76:
        return "B+"
    if score >= 70:
        return "B"
    if score >= 63:
        return "C+"
    if score >= 55:
        return "C"
    return "D"


def compute_portfolio_health(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Compute an intuitive 0-100 Portfolio Health Score + plain-English diagnostics."""
    summary = analysis.get("summary") or {}
    holdings = analysis.get("holdings") or []
    pf = analysis.get("portfolio") or {}

    eff_n = _safe_float(summary.get("effective_n"), 1.0)
    div_ratio = _safe_float(summary.get("diversification_ratio"), 1.0)
    max_dd = abs(_safe_float(summary.get("max_drawdown"), 0.25))
    cash_w = _safe_float(pf.get("cash_weight"), 0.0)
    ann_vol = _safe_float(summary.get("annualized_volatility"), 0.18)

    max_weight = max((_safe_float(h.get("weight")) for h in holdings), default=0.0)
    max_weight_name = next((h["name"] for h in holdings if _safe_float(h.get("weight")) == max_weight), "Cash")
    max_risk = max((_safe_float(h.get("risk_contribution")) for h in holdings), default=0.0)
    max_risk_name = next((h["name"] for h in holdings if _safe_float(h.get("risk_contribution")) == max_risk), "Cash")

    # 5 pillar sub-scores (each 0-20 -> total 0-100)
    div_score = min(20.0, max(2.0, (eff_n - 1.0) * 6.5 + (div_ratio - 1.0) * 14.0))
    conc_score = 20.0 if max_weight <= 0.35 else max(2.0, 20.0 - (max_weight - 0.35) * 40.0)
    risk_bal_score = 20.0 if max_risk <= 0.45 else max(2.0, 20.0 - (max_risk - 0.45) * 35.0)
    dd_score = 20.0 if max_dd <= 0.15 else max(2.0, 20.0 - (max_dd - 0.15) * 45.0)
    cash_score = 20.0 if 0.04 <= cash_w <= 0.25 else (14.0 if cash_w > 0.25 else max(6.0, 12.0 + cash_w * 150.0))

    total = round(float(np.clip(div_score + conc_score + risk_bal_score + dd_score + cash_score, 0.0, 100.0)), 1)
    grade = _score_to_grade(total)

    checks: List[Dict[str, Any]] = [
        {
            "title": "Diversification Spread",
            "status": "good" if div_score >= 14 else "warn" if div_score >= 9 else "alert",
            "detail": (
                f"Effective breadth is {eff_n:.1f} independent sleeves with {div_ratio:.2f}× volatility dampening."
                if div_score >= 14
                else f"Portfolio acts like only {eff_n:.1f} assets. Adding non-correlated bonds or gold lowers swings."
            ),
        },
        {
            "title": "Top Position Concentration",
            "status": "good" if max_weight <= 0.38 else "warn" if max_weight <= 0.55 else "alert",
            "detail": f"Largest holding is {max_weight_name} at {max_weight * 100:.1f}% of total value.",
        },
        {
            "title": "Risk Concentration Check",
            "status": "good" if max_risk <= 0.50 else "warn" if max_risk <= 0.70 else "alert",
            "detail": f"{max_risk_name} accounts for {max_risk * 100:.1f}% of your portfolio's total ups and downs.",
        },
        {
            "title": "Drawdown Resilience",
            "status": "good" if max_dd <= 0.18 else "warn" if max_dd <= 0.28 else "alert",
            "detail": f"Historical worst peak-to-trough drop was -{max_dd * 100:.1f}% (annualized swing {ann_vol * 100:.1f}%).",
        },
        {
            "title": "Cash Cushion",
            "status": "good" if 0.04 <= cash_w <= 0.25 else "warn",
            "detail": (
                f"Cash buffer is {cash_w * 100:.1f}% — healthy dry powder for dips without excessive cash drag."
                if 0.04 <= cash_w <= 0.25
                else f"Cash is {cash_w * 100:.1f}% ({'consider keeping 5-15% cushion' if cash_w < 0.04 else 'high cash reserve reduces long-term growth'})."
            ),
        },
    ]

    summary_line = (
        "Well-balanced portfolio with solid diversification and manageable downside."
        if total >= 80
        else "Solid foundation, with 1-2 concentration or volatility areas you can tighten."
        if total >= 65
        else "Concentrated risk profile — review the rebalance suggestions or add defensive ballast."
    )

    return {
        "score": total,
        "grade": grade,
        "summary": summary_line,
        "pillars": {
            "diversification": round(div_score, 1),
            "concentration": round(conc_score, 1),
            "risk_balance": round(risk_bal_score, 1),
            "drawdown": round(dd_score, 1),
            "cash_cushion": round(cash_score, 1),
        },
        "checks": checks,
    }


CRASH_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "covid_2020",
        "name": "2020 COVID-19 Shock",
        "window": "Feb–Mar 2020 (33 days)",
        "description": "Sudden global liquidity freeze; equities plunge ~34% while long Treasuries rally.",
        "shocks": {
            "US Equities": -0.34,
            "Growth Equities": -0.28,
            "Equities": -0.34,
            "Fixed Income": 0.12,
            "Commodities": -0.04,
            "Digital Assets": -0.45,
            "Alternatives": -0.18,
            "Cash": 0.002,
        },
    },
    {
        "id": "bear_2022",
        "name": "2022 Rate-Hike Bear",
        "window": "Jan–Oct 2022 (10 months)",
        "description": "Aggressive Fed hikes hit both stocks and long-duration bonds simultaneously.",
        "shocks": {
            "US Equities": -0.24,
            "Growth Equities": -0.33,
            "Equities": -0.26,
            "Fixed Income": -0.31,
            "Commodities": -0.02,
            "Digital Assets": -0.62,
            "Alternatives": -0.15,
            "Cash": 0.02,
        },
    },
    {
        "id": "tech_correction",
        "name": "Tech / AI -25% Selloff",
        "window": "60-day Growth Rotation",
        "description": "Sharp valuation reset in mega-cap growth & semiconductors; bonds and gold buffer losses.",
        "shocks": {
            "US Equities": -0.14,
            "Growth Equities": -0.25,
            "Equities": -0.18,
            "Fixed Income": 0.05,
            "Commodities": 0.04,
            "Digital Assets": -0.30,
            "Alternatives": -0.08,
            "Cash": 0.006,
        },
    },
    {
        "id": "stagflation",
        "name": "Inflation & Energy Spike",
        "window": "90-day Macro Squeeze",
        "description": "Sticky inflation hurts bonds and multiples while gold and commodities rally.",
        "shocks": {
            "US Equities": -0.12,
            "Growth Equities": -0.18,
            "Equities": -0.14,
            "Fixed Income": -0.14,
            "Commodities": 0.15,
            "Digital Assets": -0.15,
            "Alternatives": 0.02,
            "Cash": 0.01,
        },
    },
    {
        "id": "flash_crash",
        "name": "Single-Week Panic (-12%)",
        "window": "5-day Vol Spike",
        "description": "Rapid VIX spike above 40; flight-to-safety into Treasuries, gold, and cash.",
        "shocks": {
            "US Equities": -0.12,
            "Growth Equities": -0.15,
            "Equities": -0.13,
            "Fixed Income": 0.04,
            "Commodities": 0.03,
            "Digital Assets": -0.22,
            "Alternatives": -0.06,
            "Cash": 0.001,
        },
    },
]


def run_portfolio_crash_test(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate exact dollar & % impact on the user's current portfolio across 5 stress scenarios."""
    holdings = analysis.get("holdings") or []
    pf = analysis.get("portfolio") or {}
    total_nav = max(1.0, _safe_float(analysis.get("summary", {}).get("total_nav"), 100000.0))
    cash = _safe_float(pf.get("cash"), 0.0)

    results: List[Dict[str, Any]] = []
    for sc in CRASH_SCENARIOS:
        shocks = sc["shocks"]
        total_delta = cash * shocks.get("Cash", 0.0)
        bench_pct = shocks.get("US Equities", -0.20)
        worst_contributor = {"name": "None", "delta": 0.0}
        best_buffer = {"name": "Cash", "delta": total_delta}

        for h in holdings:
            cls = str(h.get("asset_class") or "Equities")
            base_shock = shocks.get(cls, shocks.get("Equities", -0.18))
            # Modulate equity shock slightly by individual asset volatility vs 18% market baseline
            asset_vol = _safe_float(h.get("ann_vol"), 0.18)
            if "Equit" in cls and asset_vol > 0.05:
                vol_mult = float(np.clip(asset_vol / 0.18, 0.70, 1.55))
                adj_shock = float(np.clip(base_shock * (0.65 + 0.35 * vol_mult), -0.85, 0.45))
            else:
                adj_shock = base_shock
            delta = _safe_float(h.get("market_value"), 0.0) * adj_shock
            total_delta += delta
            if delta < worst_contributor["delta"]:
                worst_contributor = {"name": h["name"], "delta": delta}
            if delta > best_buffer["delta"]:
                best_buffer = {"name": h["name"], "delta": delta}

        port_pct = total_delta / total_nav
        results.append(
            {
                "id": sc["id"],
                "name": sc["name"],
                "window": sc["window"],
                "description": sc["description"],
                "portfolio_pct": round(_safe_float(port_pct), 5),
                "portfolio_dollars": round(_safe_float(total_delta), 2),
                "post_shock_nav": round(max(0.0, total_nav + total_delta), 2),
                "benchmark_pct": round(_safe_float(bench_pct), 5),
                "cushion_vs_sp500": round(_safe_float(port_pct - bench_pct), 5),
                "worst_driver": worst_contributor["name"],
                "best_buffer": best_buffer["name"],
            }
        )

    return {"starting_nav": round(total_nav, 2), "scenarios": results}


def run_dca_goal_simulation(
    chain: MarkovChain,
    initial_capital: float = 100000.0,
    monthly_contribution: float = 500.0,
    years: int = 10,
    target_goal: Optional[float] = None,
    portfolio_cagr: Optional[float] = None,
    portfolio_vol: Optional[float] = None,
    n_paths: int = 500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Markov regime-switching multi-year DCA & wealth goal Monte Carlo simulator."""
    init_cap = max(0.0, _safe_float(initial_capital, 100000.0))
    monthly = max(0.0, _safe_float(monthly_contribution, 500.0))
    yrs = max(1, min(35, int(years)))
    n_months = yrs * 12
    n_p = max(100, min(1500, int(n_paths)))

    # Derive monthly transition matrix P^21 and per-regime monthly drift/vol
    P_day = np.asarray(chain.transition_matrix, dtype=float)
    K = P_day.shape[0]
    P_month = np.linalg.matrix_power(P_day, 21)
    P_month = np.maximum(P_month, 1e-12)
    P_month /= P_month.sum(axis=1, keepdims=True)
    cdf_month = np.cumsum(P_month, axis=1)
    cdf_month[:, -1] = 1.0

    # Calibrate monthly regime drift & volatility cleanly without exaggerating single-day return conditioning
    pi = np.asarray(chain.stationary_distribution(), dtype=float)
    default_ann_ret = float(np.clip(_safe_float(chain.stats.get("cagr"), 0.085), 0.02, 0.16))
    default_ann_vol = float(np.clip(_safe_float(chain.stats.get("annualized_volatility"), 0.16), 0.04, 0.45))

    ann_ret = float(np.clip(portfolio_cagr, -0.04, 0.18)) if (portfolio_cagr is not None and math.isfinite(portfolio_cagr)) else default_ann_ret
    ann_vol = float(np.clip(portfolio_vol, 0.03, 0.50)) if (portfolio_vol is not None and math.isfinite(portfolio_vol) and portfolio_vol > 0.01) else default_ann_vol

    # Log-normal monthly drift & vol with realistic regime modulation across ordered states (stress -> calm)
    base_sig_m_scalar = ann_vol / math.sqrt(12.0)
    # Use log-return monthly drift so geometric median compounds at ann_ret cleanly
    base_log_mu_m = math.log(1.0 + ann_ret) / 12.0
    state_pos = np.linspace(-1.0, 1.0, K) if K > 1 else np.array([0.0])
    # Stress regimes have higher vol (up to 1.35x) and mild negative drift tilt; calm regimes have lower vol (0.75x)
    raw_vol_mult = 1.05 - 0.30 * state_pos
    vol_norm = float(np.dot(pi, raw_vol_mult))
    base_sig_m = np.maximum(0.005, base_sig_m_scalar * (raw_vol_mult / max(vol_norm, 1e-6)))
    raw_mu_tilt = 0.25 * base_sig_m_scalar * state_pos
    tilt_center = float(np.dot(pi, raw_mu_tilt))
    base_mu_m = base_log_mu_m + (raw_mu_tilt - tilt_center)

    cur_name = str(chain.metadata.get("current_state") or chain.state_names[-1])
    start_idx = chain.state_names.index(cur_name) if cur_name in chain.state_names else K - 1

    rng = np.random.default_rng(int(seed))
    wealth = np.full(n_p, init_cap, dtype=float)
    cur_states = np.full(n_p, start_idx, dtype=int)

    years_axis: List[int] = [0]
    contributed_curve: List[float] = [round(init_cap, 2)]
    p10_curve: List[float] = [round(init_cap, 2)]
    p25_curve: List[float] = [round(init_cap, 2)]
    p50_curve: List[float] = [round(init_cap, 2)]
    p75_curve: List[float] = [round(init_cap, 2)]
    p90_curve: List[float] = [round(init_cap, 2)]

    for m in range(1, n_months + 1):
        u = rng.random(n_p)
        # Vectorized regime transition lookup
        row_cdfs = cdf_month[cur_states]
        cur_states = (u[:, None] > row_cdfs).sum(axis=1)
        cur_states = np.clip(cur_states, 0, K - 1)

        z = rng.standard_normal(n_p)
        log_r = np.clip(base_mu_m[cur_states] + base_sig_m[cur_states] * z, -0.45, 0.45)
        wealth = np.maximum(0.0, wealth * np.exp(log_r) + monthly)

        if m % 12 == 0:
            yr = m // 12
            years_axis.append(yr)
            contributed_curve.append(round(init_cap + monthly * m, 2))
            p10, p25, p50, p75, p90 = np.percentile(wealth, [10, 25, 50, 75, 90])
            p10_curve.append(round(float(p10), 2))
            p25_curve.append(round(float(p25), 2))
            p50_curve.append(round(float(p50), 2))
            p75_curve.append(round(float(p75), 2))
            p90_curve.append(round(float(p90), 2))

    total_contributed = round(init_cap + monthly * n_months, 2)
    median_final = p50_curve[-1]
    goal = _safe_float(target_goal, 0.0) if target_goal not in (None, "") else round(total_contributed * 1.75, -3)
    prob_goal = float(np.mean(wealth >= goal)) if goal > 0 else 1.0

    return {
        "inputs": {
            "initial_capital": round(init_cap, 2),
            "monthly_contribution": round(monthly, 2),
            "years": yrs,
            "target_goal": round(goal, 2),
            "n_paths": n_p,
        },
        "summary": {
            "total_contributed": total_contributed,
            "p10_terminal": p10_curve[-1],
            "median_terminal": median_final,
            "p90_terminal": p90_curve[-1],
            "median_growth_dollars": round(median_final - total_contributed, 2),
            "prob_hit_goal": round(prob_goal, 4),
            "prob_profit": round(float(np.mean(wealth > total_contributed)), 4),
        },
        "series": {
            "years": years_axis,
            "contributed": contributed_curve,
            "p10": p10_curve,
            "p25": p25_curve,
            "p50": p50_curve,
            "p75": p75_curve,
            "p90": p90_curve,
        },
    }


def _clean_num(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    s = re.sub(r"[$,%\s,]+", "", str(raw).strip())
    if not s:
        return None
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_brokerage_holdings_csv(csv_text: str) -> List[Dict[str, Any]]:
    """Parse Fidelity / Schwab / Robinhood / IBKR / generic holdings CSV text."""
    text = (csv_text or "").strip()
    if not text:
        raise ValueError("CSV text is empty.")

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Could not detect CSV header columns.")

    cols = {c.strip().lower(): c for c in reader.fieldnames if c}

    def pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            for low, orig in cols.items():
                if cand == low or cand in low:
                    return orig
        return None

    sym_col = pick(["symbol", "ticker", "asset", "security"])
    qty_col = pick(["shares", "quantity", "qty", "units", "position"])
    cost_col = pick(["avg_cost", "average cost", "avg cost", "cost basis per share", "cost_per_share", "unit cost", "price"])
    total_cost_col = pick(["cost basis total", "total cost", "cost_basis", "cost basis"])

    if not sym_col or not qty_col:
        raise ValueError("CSV must contain Symbol/Ticker and Shares/Quantity columns.")

    parsed: List[Dict[str, Any]] = []
    for row in reader:
        raw_sym = str(row.get(sym_col) or "").strip().upper()
        raw_sym = re.sub(r"[^A-Z0-9._^-]+", "", raw_sym)
        if not raw_sym or raw_sym in ("CASH", "SPAXX", "FDRXX", "USD", "TOTAL", "ACCOUNT"):
            continue
        shares = _clean_num(row.get(qty_col))
        if shares is None or shares <= 0:
            continue
        avg_cost = _clean_num(row.get(cost_col)) if cost_col else None
        if (avg_cost is None or avg_cost <= 0) and total_cost_col:
            tot_c = _clean_num(row.get(total_cost_col))
            if tot_c is not None and tot_c > 0:
                avg_cost = tot_c / shares
        parsed.append(
            {
                "symbol": raw_sym,
                "shares": round(float(shares), 4),
                "avg_cost": round(float(avg_cost), 4) if avg_cost and avg_cost > 0 else None,
            }
        )

    if not parsed:
        raise ValueError("No valid holdings rows found in CSV.")
    return parsed
