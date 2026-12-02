"""
execution_sim.py
----------------

Phase 8 (v5.0) Execution-Realistic Microstructure & Tax-Lot Simulator:
- Regime-dependent bid-ask spread expansion (widens in Bear/Crisis regimes)
- Square-root market impact model: impact_bps = kappa * sigma_daily * sqrt(Q / ADV)
- Dividend reinvestment yield toggle
- Exact FIFO / HIFO Tax-Lot Ledger tracking shares, cost basis, short-term vs
  long-term capital gains, wash-sale flags, and reconciliation identity:
    ending_equity == initial_capital + realized_pnl + unrealized_pnl + dividends + cash_interest - fees - taxes
  exact to $0.01 (Gate G-12).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from model import DEFAULT_BACKTEST_WEIGHTS, MarkovChain
from portfolio_backtest import _compute_perf_metrics


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


@dataclass
class TaxLot:
    buy_day: int
    shares: float
    cost_price: float  # net execution price per share


def run_microstructure_backtest(
    chain: MarkovChain,
    initial_capital: float = 100000.0,
    adv_dollars: float = 50_000_000.0,
    base_spread_bps: float = 2.0,
    stress_spread_mult: float = 3.0,
    impact_kappa: float = 0.25,
    use_market_impact: bool = True,
    dividend_yield: float = 0.015,
    cash_rate: float = 0.04,
    tax_lot_method: str = "fifo",
    short_term_tax_rate: float = 0.30,
    long_term_tax_rate: float = 0.15,
    apply_taxes: bool = True,
    state_weights: Optional[Dict[str, float]] = None,
    train_ratio: float = 0.6,
) -> Dict[str, Any]:
    """Run an execution-realistic single-asset backtest with exact share/tax-lot accounting."""
    n_obs = len(chain.returns)
    if n_obs < 60:
        raise ValueError("Need at least 60 trading days for microstructure simulation.")

    initial_capital = max(1000.0, float(initial_capital))
    adv_dollars = max(100_000.0, float(adv_dollars))
    split_idx = max(30, min(n_obs - 25, int(n_obs * max(0.25, min(0.85, float(train_ratio))))))

    default_map = DEFAULT_BACKTEST_WEIGHTS.get(chain.regime_mode, {})
    weights_map = {
        s.name: max(0.0, min(1.0, float((state_weights or {}).get(s.name, default_map.get(s.name, 0.5)))))
        for s in chain.states
    }
    stress_state_name = chain.states[0].name  # Canonical lowest/crisis regime

    daily_div = max(0.0, float(dividend_yield)) / 252.0
    daily_cash = max(0.0, float(cash_rate)) / 252.0
    method = tax_lot_method.strip().lower()
    if method not in ("fifo", "hifo"):
        method = "fifo"

    cash = initial_capital
    lots: List[TaxLot] = []
    total_fees = 0.0
    total_impact_cost = 0.0
    total_taxes = 0.0
    total_dividends = 0.0
    total_interest = 0.0
    realized_st_gain = 0.0
    realized_lt_gain = 0.0
    trades = 0
    wash_sale_count = 0
    last_loss_day = -999

    eq_series: List[float] = []
    bh_series: List[float] = []
    dates_oos: List[str] = []
    bh_val = initial_capital

    for t in range(split_idx, n_obs - 1):
        price = float(chain.prices[t])
        next_price = float(chain.prices[t + 1])
        cur_state = chain.state_sequence[t]
        target_w = weights_map[cur_state]

        # Current portfolio valuation at close of day t before rebalance
        total_shares = sum(lot.shares for lot in lots)
        pos_val = total_shares * price
        equity_now = cash + pos_val

        desired_val = equity_now * target_w
        trade_dollars = desired_val - pos_val

        if abs(trade_dollars) > max(25.0, equity_now * 0.005):
            trades += 1
            is_stress = cur_state == stress_state_name
            half_spread = (base_spread_bps * (stress_spread_mult if is_stress else 1.0)) / 10000.0 * 0.5
            daily_sigma = max(float(chain.rolling_vol[t]) / math.sqrt(252.0), 0.004)
            impact = (
                impact_kappa * daily_sigma * math.sqrt(abs(trade_dollars) / adv_dollars)
                if use_market_impact
                else 0.0
            )
            slippage_rate = half_spread + impact

            if trade_dollars > 0:
                # Buy shares at price * (1 + slippage)
                exec_price = price * (1.0 + slippage_rate)
                # Ensure we don't spend more cash than available
                max_spend = min(trade_dollars, cash)
                if max_spend > 1.0:
                    qty = max_spend / exec_price
                    cash -= qty * exec_price
                    fee_drag = qty * price * half_spread
                    imp_drag = qty * price * impact
                    total_fees += fee_drag
                    total_impact_cost += imp_drag
                    lots.append(TaxLot(buy_day=t, shares=qty, cost_price=exec_price))
                    if (t - last_loss_day) <= 30:
                        wash_sale_count += 1
            else:
                # Sell shares at price * (1 - slippage) using FIFO or HIFO lots
                exec_price = price * (1.0 - slippage_rate)
                qty_to_sell = min(total_shares, abs(trade_dollars) / max(exec_price, 1e-6))
                if qty_to_sell > 1e-8:
                    if method == "hifo":
                        lots.sort(key=lambda l: l.cost_price, reverse=True)
                    else:
                        lots.sort(key=lambda l: l.buy_day)

                    sold_total = 0.0
                    new_lots: List[TaxLot] = []
                    for lot in lots:
                        if qty_to_sell <= 1e-10:
                            new_lots.append(lot)
                            continue
                        take = min(lot.shares, qty_to_sell)
                        gain = take * (exec_price - lot.cost_price)
                        held_days = t - lot.buy_day
                        if held_days >= 252:
                            realized_lt_gain += gain
                            if apply_taxes and gain > 0:
                                tax = gain * long_term_tax_rate
                                cash -= tax
                                total_taxes += tax
                        else:
                            realized_st_gain += gain
                            if apply_taxes and gain > 0:
                                tax = gain * short_term_tax_rate
                                cash -= tax
                                total_taxes += tax
                        if gain < 0:
                            last_loss_day = t

                        cash += take * exec_price
                        sold_total += take
                        qty_to_sell -= take
                        rem = lot.shares - take
                        if rem > 1e-10:
                            new_lots.append(TaxLot(buy_day=lot.buy_day, shares=rem, cost_price=lot.cost_price))
                    lots = new_lots
                    total_fees += sold_total * price * half_spread
                    total_impact_cost += sold_total * price * impact

        # Accrue overnight dividend on held equity + T-bill interest on cash into day t+1
        held_shares = sum(lot.shares for lot in lots)
        div_inc = held_shares * price * daily_div
        int_inc = max(0.0, cash) * daily_cash
        cash += div_inc + int_inc
        total_dividends += div_inc
        total_interest += int_inc

        # Mark-to-market at close of day t+1
        end_eq = cash + held_shares * next_price
        bh_val *= 1.0 + float(chain.returns[t + 1]) + daily_div
        eq_series.append(end_eq)
        bh_series.append(bh_val)
        dates_oos.append(chain.return_dates.iloc[t + 1].strftime("%Y-%m-%d"))

    # Exact Ledger Reconciliation Check (Gate G-12: must balance to $0.01)
    final_price = float(chain.prices[n_obs - 1])
    final_shares = sum(lot.shares for lot in lots)
    final_market_value = final_shares * final_price
    cost_basis_remaining = sum(lot.shares * lot.cost_price for lot in lots)
    unrealized_pnl = final_market_value - cost_basis_remaining
    realized_pnl = realized_st_gain + realized_lt_gain
    ending_equity = cash + final_market_value
    # Note: execution slippage is already embedded inside lot.cost_price & sell exec_price,
    # so exact accounting identity is:
    # ending_equity == initial_capital + realized_pnl + unrealized_pnl + dividends + interest - taxes
    reconstructed = initial_capital + realized_pnl + unrealized_pnl + total_dividends + total_interest - total_taxes
    ledger_residual = abs(ending_equity - reconstructed)

    eq_arr = np.asarray(eq_series, dtype=float)
    bh_arr = np.asarray(bh_series, dtype=float)
    strat_rets = np.diff(np.concatenate([[initial_capital], eq_arr])) / np.concatenate([[initial_capital], eq_arr[:-1]])
    bh_rets = np.diff(np.concatenate([[initial_capital], bh_arr])) / np.concatenate([[initial_capital], bh_arr[:-1]])
    _, _, strat_m = _compute_perf_metrics(strat_rets, daily_cash)
    _, _, bh_m = _compute_perf_metrics(bh_rets, daily_cash)
    strat_m["final_value"] = round(ending_equity, 2)
    bh_m["final_value"] = round(float(bh_arr[-1]), 2)

    step = max(1, len(dates_oos) // 450)
    sl = list(range(0, len(dates_oos), step))
    if sl[-1] != len(dates_oos) - 1:
        sl.append(len(dates_oos) - 1)

    return {
        "config": {
            "initial_capital": round(initial_capital, 2),
            "adv_dollars": round(adv_dollars, 2),
            "base_spread_bps": base_spread_bps,
            "stress_spread_mult": stress_spread_mult,
            "use_market_impact": use_market_impact,
            "tax_lot_method": method.upper(),
            "apply_taxes": apply_taxes,
            "oos_start": dates_oos[0],
            "oos_end": dates_oos[-1],
        },
        "ledger": {
            "ending_equity": round(ending_equity, 2),
            "cash": round(cash, 2),
            "market_value": round(final_market_value, 2),
            "cost_basis": round(cost_basis_remaining, 2),
            "realized_pnl": round(realized_pnl, 2),
            "realized_st_gain": round(realized_st_gain, 2),
            "realized_lt_gain": round(realized_lt_gain, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "dividends": round(total_dividends, 2),
            "cash_interest": round(total_interest, 2),
            "spread_drag": round(total_fees, 2),
            "impact_drag": round(total_impact_cost, 2),
            "taxes_paid": round(total_taxes, 2),
            "trades": int(trades),
            "wash_sale_flags": int(wash_sale_count),
            "reconciled_residual": round(ledger_residual, 6),
            "ledger_balanced": bool(ledger_residual <= 0.01),
        },
        "metrics": {"strategy": strat_m, "benchmark": bh_m},
        "series": {
            "dates": [dates_oos[i] for i in sl],
            "strategy_equity": [round(_safe_float(eq_arr[i]), 2) for i in sl],
            "benchmark_equity": [round(_safe_float(bh_arr[i]), 2) for i in sl],
        },
    }
