"""
reports.py
----------

Phase 4 Publication-Grade Quantitative Research Tear Sheet Generator (Markdown).
Produces a structured, human- and machine-readable quantitative research memo
containing KPIs, Regime Diagnostics, Transition Matrix, Statistical Diagnostics,
Monte Carlo Risk Metrics, and Walk-Forward Backtest Scorecard.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, Optional


def _pct(val: Any, digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "--"
    p = float(val) * 100.0
    sign = "+" if signed and p > 0 else ""
    return f"{sign}{p:.{digits}f}%"


def _num(val: Any, digits: int = 2) -> str:
    if val is None:
        return "--"
    return f"{float(val):,.{digits}f}"


def generate_markdown_tear_sheet(
    dashboard: Dict[str, Any],
    forecast: Optional[Dict[str, Any]] = None,
    monte_carlo: Optional[Dict[str, Any]] = None,
    backtest: Optional[Dict[str, Any]] = None,
) -> str:
    """Compile a full quantitative research memo in GitHub-Flavored Markdown."""
    ds = dashboard.get("dataset", {})
    meta = dashboard.get("metadata", {})
    stats = dashboard.get("stats", {})
    spectral = dashboard.get("spectral", {})
    states = dashboard.get("states", [])
    matrix = dashboard.get("matrix", [])
    regime_stats = dashboard.get("regime_stats", [])
    ck_rows = dashboard.get("chapman_kolmogorov", [])
    generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"# REGIME Quantitative Research Memo — {ds.get('name', 'Market Series')}",
        "",
        f"> **Generated:** {generated} | **Regime Model:** `{dashboard.get('regime_mode', 'returns_3')}` | "
        f"**Window:** `{meta.get('start_date', '--')}` → `{meta.get('latest_date', '--')}` "
        f"({meta.get('num_observations', 0):,} clean trading days)",
        "",
        "## 1. Executive KPI Summary",
        "",
        "| Metric | Value | Context |",
        "| :--- | ---: | :--- |",
        f"| **Latest Close** | {_num(meta.get('latest_close'))} | Last session: {_pct(meta.get('latest_return'), 2, True)} ({meta.get('latest_date', '--')}) |",
        f"| **Current Regime** | **{meta.get('current_state', '--')}** | Current streak: {meta.get('current_streak', 0)}d |",
        f"| **CAGR / Ann. Vol** | {_pct(stats.get('cagr'), 2, True)} / {_pct(stats.get('annualized_volatility'), 2)} | Sharpe: {_num(stats.get('sharpe_ratio'))} · Max DD: {_pct(stats.get('max_drawdown'), 2)} |",
        f"| **Spectral Mixing** | {spectral.get('mixing_steps_1pct', '--')} days | Spectral Gap: {_num(spectral.get('spectral_gap'), 3)} |",
        "",
        "## 2. Regime Empirical Diagnostics & Sojourn Analysis",
        "",
        "| Regime | Days | Empirical % | Steady-State π | P(Stay) | Theo. Streak | Actual Avg | Max Streak | Mean Daily | Daily Vol |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in regime_stats:
        lines.append(
            f"| {r['name']} | {r['count']:,} | {_pct(r['empirical_share'], 1)} | {_pct(r['stationary_share'], 1)} | "
            f"{_pct(r['self_persistence'], 1)} | {r['theoretical_sojourn']:.2f}d | {r['empirical_avg_streak']:.2f}d | "
            f"{r['max_streak']}d | {_pct(r['mean_daily_return'], 2, True)} | {_pct(r['daily_volatility'], 2)} |"
        )

    lines.extend(["", "## 3. Transition Matrix", ""])
    header = "| From \\ To | " + " | ".join(s["short_name"] for s in states) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in states) + " |"
    lines.extend([header, sep])
    for i, s in enumerate(states):
        row_cells = " | ".join(_pct(matrix[i][j], 1) for j in range(len(states)))
        lines.append(f"| **{s['name']}** | {row_cells} |")

    if ck_rows:
        lines.extend(["", "## 4. Chapman–Kolmogorov Markov Goodness-of-Fit", ""])
        lines.append("| Horizon | L1 Divergence | Chi-Square | p-Value | Verdict |")
        lines.append("| :--- | ---: | ---: | ---: | :--- |")
        for r in ck_rows:
            verdict = "Consistent" if r.get("consistent_markov") else "Memory Shift"
            lines.append(
                f"| k = {r['horizon']}d | {r['l1_divergence'] * 100:.2f}pp | {r['chi2_stat']:.2f} | "
                f"{r['p_value']:.4f} | {verdict} |"
            )

    if monte_carlo and monte_carlo.get("summary"):
        s = monte_carlo["summary"]
        lines.extend(
            [
                "",
                f"## 5. Monte Carlo Risk Profile ({monte_carlo.get('n_paths', 500):,} Paths · {monte_carlo.get('horizon', 30)}d Horizon)",
                "",
                "| Risk Metric | Estimate |",
                "| :--- | ---: |",
                f"| Starting Regime / Price | {monte_carlo.get('start_state', '--')} @ {_num(monte_carlo.get('initial_price'))} |",
                f"| Median Terminal Price | {_num(s.get('median_price'))} ({_pct(s.get('median_return'), 2, True)}) |",
                f"| 80% Confidence Band (P10 – P90) | {_num(s.get('p10_price'))} – {_num(s.get('p90_price'))} |",
                f"| Probability of Profit | {_pct(s.get('prob_positive'), 1)} |",
                f"| 95% VaR / CVaR (Expected Shortfall) | {_pct(s.get('var_95'), 2)} / {_pct(s.get('cvar_95'), 2)} |",
                f"| Median Intra-Horizon Max Drawdown | {_pct(s.get('median_max_drawdown'), 2)} |",
            ]
        )

    if backtest and backtest.get("metrics"):
        cfg = backtest.get("config", {})
        strat = backtest["metrics"].get("strategy", {})
        bench = backtest["metrics"].get("benchmark", {})
        lines.extend(
            [
                "",
                f"## 6. Walk-Forward Backtest Scorecard ({cfg.get('oos_start', '--')} → {cfg.get('oos_end', '--')})",
                "",
                "| Metric | Markov Strategy | Buy & Hold | Delta |",
                "| :--- | ---: | ---: | ---: |",
                f"| Ending Portfolio ($10k) | ${_num(strat.get('final_value'), 0)} | ${_num(bench.get('final_value'), 0)} | ${strat.get('final_value', 0) - bench.get('final_value', 0):+,.0f} |",
                f"| Total Return | {_pct(strat.get('total_return'), 2, True)} | {_pct(bench.get('total_return'), 2, True)} | {_pct((strat.get('total_return', 0) - bench.get('total_return', 0)), 2, True)} |",
                f"| CAGR | {_pct(strat.get('cagr'), 2, True)} | {_pct(bench.get('cagr'), 2, True)} | {_pct((strat.get('cagr', 0) - bench.get('cagr', 0)), 2, True)} |",
                f"| Annualized Volatility | {_pct(strat.get('annualized_volatility'), 2)} | {_pct(bench.get('annualized_volatility'), 2)} | {_pct((strat.get('annualized_volatility', 0) - bench.get('annualized_volatility', 0)), 2, True)} |",
                f"| Sharpe Ratio | {_num(strat.get('sharpe'))} | {_num(bench.get('sharpe'))} | {strat.get('sharpe', 0) - bench.get('sharpe', 0):+.2f} |",
                f"| Max Drawdown | {_pct(strat.get('max_drawdown'), 2)} | {_pct(bench.get('max_drawdown'), 2)} | {_pct((strat.get('max_drawdown', 0) - bench.get('max_drawdown', 0)), 2, True)} |",
            ]
        )

    if forecast and forecast.get("recommendations"):
        lines.extend(["", "## 7. Contextual Regime Research Posture", ""])
        for rec in forecast["recommendations"]:
            lines.append(f"- {rec}")

    lines.extend(
        [
            "",
            "---",
            "*Educational and quantitative research simulation only; does not constitute financial advice.*",
            "",
        ]
    )
    return "\n".join(lines)
