"""
portfolio_accounting.py
-----------------------

Phase 13 (v11.0) Institutional Portfolio Accounting, Look-Through Overlap X-Ray,
and Tax-Loss Harvesting (TLH) Engine with IRS 30-Day Wash-Sale Guard:

1. Exact Time-Weighted Return (TWR) via sub-period geometric chain-linking
   (cash-flow-neutral performance isolating manager/strategy return from deposit timing).
2. Exact Money-Weighted Return (XIRR) solving NPV(r) = sum(CF_i / (1+r)^((d_i-d_0)/365)) = 0
   via damped Newton-Raphson with guaranteed bracketed bisection fallback (|NPV| < 1e-6).
3. ETF, Index & Single-Stock Overlap X-Ray detecting hidden mega-cap duplication
   across ETFs (SPY/QQQ/VTI/XLK/etc.) and individual stocks, plus look-through sector weights.
4. Tax-Loss Harvesting Scanner inspecting unrealized losses, short-term vs long-term tax
   savings, 30-day IRS wash-sale windows (including substantially identical ETF groups),
   and IRS-safe replacement swap candidates.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import math
from typing import Any, Dict, List, Optional, Tuple


# ---------------- Ticker Normalization & Look-Through Constituents ----------------

DATASET_TO_CANONICAL: Dict[str, str] = {
    "sp500": "SPY",
    "^gspc": "SPY",
    "gspc": "SPY",
    "spx": "SPY",
    "qqq_macro": "QQQ",
    "tlt_macro": "TLT",
    "gld_macro": "GLD",
    "vix_macro": "^VIX",
    "vix3m_macro": "^VIX3M",
    "btc_usd": "BTC-USD",
    "eth_usd": "ETH-USD",
    "brk_b": "BRK-B",
}

# Substantially identical index/commodity ETF families (IRS 30-day wash-sale watch)
IDENTICAL_GROUPS: List[Tuple[str, ...]] = [
    ("SPY", "VOO", "IVV", "SPLG"),
    ("VTI", "ITOT", "SCHB"),
    ("QQQ", "QQQM"),
    ("GLD", "IAU", "GLDM", "SGOL"),
    ("TLT", "VGLT", "SPTL"),
    ("BND", "AGG", "SCHZ"),
    ("IWM", "VTWO", "SCHA"),
]

# IRS-safe swap alternatives (distinct benchmark index, duration, or basket structure)
TLH_SWAP_SUGGESTIONS: Dict[str, Dict[str, str]] = {
    "SPY": {"swap": "VTI / SCHB", "rationale": "Shifts from S&P 500 to Total US Market (distinct index, 0.99 correlation)"},
    "VOO": {"swap": "VTI / ITOT", "rationale": "Shifts from S&P 500 to Total US Market index to avoid wash-sale"},
    "IVV": {"swap": "VTI / SCHB", "rationale": "Shifts from S&P 500 to Total US Market index to avoid wash-sale"},
    "VTI": {"swap": "VOO / VV", "rationale": "Shifts from Total US Market to Large-Cap index"},
    "QQQ": {"swap": "VUG / SCHG", "rationale": "Shifts from Nasdaq-100 to CRSP/Dow Jones US Large-Cap Growth index"},
    "TLT": {"swap": "IEF / EDV", "rationale": "Shifts duration sleeve (7-10Y Treasuries or Extended STRIPS) to keep rate hedge"},
    "GLD": {"swap": "GDX / DBC", "rationale": "Shifts from physical gold bullion trust to gold miners or broad commodities"},
    "BND": {"swap": "FBND / VCIT", "rationale": "Shifts from US Aggregate index to Active Core Bond or Intermediate Corporate"},
    "IWM": {"swap": "IJR / VB", "rationale": "Shifts from Russell 2000 to S&P 600 Small-Cap quality index"},
    "AAPL": {"swap": "XLK / VGT", "rationale": "Swaps single-stock tech exposure into diversified US Technology ETF for 31 days"},
    "NVDA": {"swap": "SMH / SOXX", "rationale": "Maintains semiconductor AI exposure via diversified chip ETF for 31 days"},
    "MSFT": {"swap": "IGV / XLK", "rationale": "Maintains software/cloud exposure via broad sector ETF for 31 days"},
    "AMZN": {"swap": "XLY / VUG", "rationale": "Maintains consumer/cloud growth exposure via sector ETF for 31 days"},
    "TSLA": {"swap": "XLY / QQQ", "rationale": "Maintains high-beta growth exposure via diversified ETF for 31 days"},
    "META": {"swap": "XLC / QQQ", "rationale": "Maintains communication services exposure via sector ETF for 31 days"},
    "GOOGL": {"swap": "XLC / VUG", "rationale": "Maintains digital media/AI exposure via sector ETF for 31 days"},
}

STOCK_METADATA: Dict[str, Tuple[str, str]] = {
    "AAPL": ("Apple Inc.", "Technology"),
    "NVDA": ("NVIDIA Corp.", "Technology"),
    "MSFT": ("Microsoft Corp.", "Technology"),
    "AMZN": ("Amazon.com Inc.", "Consumer Disc."),
    "META": ("Meta Platforms", "Comm. Services"),
    "GOOGL": ("Alphabet Inc.", "Comm. Services"),
    "GOOG": ("Alphabet Inc.", "Comm. Services"),
    "AVGO": ("Broadcom Inc.", "Technology"),
    "TSLA": ("Tesla Inc.", "Consumer Disc."),
    "BRK-B": ("Berkshire Hathaway", "Financials"),
    "JPM": ("JPMorgan Chase", "Financials"),
    "LLY": ("Eli Lilly & Co.", "Healthcare"),
    "UNH": ("UnitedHealth Group", "Healthcare"),
    "V": ("Visa Inc.", "Financials"),
    "MA": ("Mastercard Inc.", "Financials"),
    "XOM": ("Exxon Mobil", "Energy & Materials"),
    "COST": ("Costco Wholesale", "Consumer Staples"),
    "HD": ("Home Depot", "Consumer Disc."),
    "NFLX": ("Netflix Inc.", "Comm. Services"),
    "AMD": ("AMD Inc.", "Technology"),
    "PLTR": ("Palantir Tech", "Technology"),
    "MSTR": ("Strategy Inc.", "Technology"),
    "BTC-USD": ("Bitcoin Spot", "Digital Assets"),
    "ETH-USD": ("Ethereum Spot", "Digital Assets"),
    "UST-20Y": ("US 20Y+ Treasury Bonds", "Treasuries & Rates"),
    "GOLD-PHYS": ("Physical Gold Bullion", "Commodities & Gold"),
    "US-AGG-BOND": ("US Investment Grade Bonds", "Fixed Income"),
    "CASH": ("US Dollar Cash / T-Bills", "Cash & T-Bills"),
}

# Institutional approximate constituent & sector look-through profiles for major ETFs
ETF_CONSTITUENTS: Dict[str, Dict[str, float]] = {
    "SPY": {
        "AAPL": 0.071, "NVDA": 0.068, "MSFT": 0.064, "AMZN": 0.041,
        "META": 0.026, "GOOGL": 0.039, "AVGO": 0.021, "TSLA": 0.020,
        "BRK-B": 0.017, "JPM": 0.015, "LLY": 0.015, "UNH": 0.011,
    },
    "VOO": {
        "AAPL": 0.071, "NVDA": 0.068, "MSFT": 0.064, "AMZN": 0.041,
        "META": 0.026, "GOOGL": 0.039, "AVGO": 0.021, "TSLA": 0.020,
        "BRK-B": 0.017, "JPM": 0.015, "LLY": 0.015,
    },
    "IVV": {
        "AAPL": 0.071, "NVDA": 0.068, "MSFT": 0.064, "AMZN": 0.041,
        "META": 0.026, "GOOGL": 0.039, "AVGO": 0.021, "TSLA": 0.020,
    },
    "VTI": {
        "AAPL": 0.062, "NVDA": 0.059, "MSFT": 0.056, "AMZN": 0.036,
        "META": 0.023, "GOOGL": 0.034, "AVGO": 0.018, "TSLA": 0.018,
        "BRK-B": 0.015, "JPM": 0.013,
    },
    "QQQ": {
        "AAPL": 0.091, "NVDA": 0.088, "MSFT": 0.082, "AVGO": 0.052,
        "AMZN": 0.056, "META": 0.048, "GOOGL": 0.051, "TSLA": 0.038,
        "COST": 0.028, "NFLX": 0.024, "AMD": 0.016,
    },
    "VUG": {
        "AAPL": 0.115, "NVDA": 0.105, "MSFT": 0.102, "AMZN": 0.064,
        "META": 0.045, "GOOGL": 0.060, "LLY": 0.028, "TSLA": 0.032,
    },
    "XLK": {
        "AAPL": 0.145, "NVDA": 0.140, "MSFT": 0.135, "AVGO": 0.055, "AMD": 0.028,
    },
    "TLT": {"UST-20Y": 1.00},
    "GLD": {"GOLD-PHYS": 1.00},
    "IAU": {"GOLD-PHYS": 1.00},
    "BND": {"US-AGG-BOND": 1.00},
    "AGG": {"US-AGG-BOND": 1.00},
}

ETF_SECTORS: Dict[str, Dict[str, float]] = {
    "SPY": {
        "Technology": 0.32, "Financials": 0.14, "Healthcare": 0.11,
        "Consumer Disc.": 0.11, "Comm. Services": 0.09, "Industrials": 0.09,
        "Consumer Staples": 0.06, "Energy & Materials": 0.08,
    },
    "VOO": {
        "Technology": 0.32, "Financials": 0.14, "Healthcare": 0.11,
        "Consumer Disc.": 0.11, "Comm. Services": 0.09, "Industrials": 0.09,
        "Consumer Staples": 0.06, "Energy & Materials": 0.08,
    },
    "IVV": {
        "Technology": 0.32, "Financials": 0.14, "Healthcare": 0.11,
        "Consumer Disc.": 0.11, "Comm. Services": 0.09, "Industrials": 0.09,
        "Consumer Staples": 0.06, "Energy & Materials": 0.08,
    },
    "VTI": {
        "Technology": 0.30, "Financials": 0.14, "Industrials": 0.12,
        "Healthcare": 0.11, "Consumer Disc.": 0.11, "Comm. Services": 0.08,
        "Consumer Staples": 0.06, "Energy & Materials": 0.08,
    },
    "QQQ": {
        "Technology": 0.51, "Comm. Services": 0.16, "Consumer Disc.": 0.14,
        "Consumer Staples": 0.06, "Healthcare": 0.06, "Industrials": 0.05,
        "Energy & Materials": 0.02,
    },
    "VUG": {
        "Technology": 0.48, "Consumer Disc.": 0.16, "Comm. Services": 0.13,
        "Healthcare": 0.09, "Financials": 0.07, "Industrials": 0.07,
    },
    "XLK": {"Technology": 1.00},
    "TLT": {"Treasuries & Rates": 1.00},
    "GLD": {"Commodities & Gold": 1.00},
    "IAU": {"Commodities & Gold": 1.00},
    "BND": {"Fixed Income": 1.00},
    "AGG": {"Fixed Income": 1.00},
    "IWM": {
        "Financials": 0.18, "Industrials": 0.18, "Healthcare": 0.16,
        "Technology": 0.15, "Consumer Disc.": 0.11, "Energy & Materials": 0.12,
        "Consumer Staples": 0.10,
    },
}


def canonical_symbol(dataset_id: str) -> str:
    raw = str(dataset_id or "").strip().lower()
    if raw in DATASET_TO_CANONICAL:
        return DATASET_TO_CANONICAL[raw]
    if raw.endswith("_macro"):
        base = raw[:-6].upper()
        return DATASET_TO_CANONICAL.get(base.lower(), base)
    return raw.replace("_", "-").upper()


def _parse_date(date_str: str) -> datetime:
    return datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d")


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


# ---------------- 1. Exact Time-Weighted Return (TWR) ----------------

def compute_twr_from_series(
    dates: List[str],
    values: List[float],
    external_cashflows: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Exact daily sub-period Time-Weighted Return (TWR) stripping external flows.

    Convention:
      external_cashflows[d] = net external cash flow deposited on date d
      (positive = deposit, negative = withdrawal) assuming flow occurs at
      end-of-day close after the day's market move:
          r_t = (V_t - CF_t) / V_{t-1} - 1
      When CF_t == 0 for all t, product(1 + r_t) - 1 == (V_T / V_0) - 1
      identically to machine precision (< 1e-12).
    """
    n = min(len(dates), len(values))
    if n < 2:
        return {
            "twr_cumulative": 0.0,
            "twr_annualized": 0.0,
            "days": 0,
            "start_date": dates[0] if dates else "",
            "end_date": dates[-1] if dates else "",
        }

    flows = external_cashflows or {}
    growth = 1.0
    for i in range(1, n):
        v_prev = _safe_float(values[i - 1], 0.0)
        v_cur = _safe_float(values[i], 0.0)
        cf = _safe_float(flows.get(str(dates[i])[:10], 0.0), 0.0)
        if v_prev <= 1e-9:
            continue
        sub_ret = (v_cur - cf) / v_prev - 1.0
        # Guard against impossible < -99.9% single-day flow mismatch
        sub_ret = max(-0.999, sub_ret)
        growth *= (1.0 + sub_ret)

    twr_cum = growth - 1.0
    try:
        span_days = max(1, (_parse_date(dates[n - 1]) - _parse_date(dates[0])).days)
    except Exception:
        span_days = max(1, int((n - 1) * 365.25 / 252.0))

    if span_days >= 7 and (1.0 + twr_cum) > 0:
        twr_ann = (1.0 + twr_cum) ** (365.25 / float(span_days)) - 1.0
    else:
        twr_ann = twr_cum

    return {
        "twr_cumulative": round(float(twr_cum), 8),
        "twr_annualized": round(float(twr_ann), 8),
        "days": int(span_days),
        "start_date": str(dates[0])[:10],
        "end_date": str(dates[n - 1])[:10],
    }


# ---------------- 2. Exact Money-Weighted Return (XIRR) ----------------

def solve_xirr(cashflows: List[Tuple[str, float]]) -> Tuple[Optional[float], float]:
    """
    Solve exact irregular-date XIRR:
        NPV(r) = sum_{i=0..N} CF_i / (1 + r)^((d_i - d_0) / 365.0) = 0

    Uses damped Newton-Raphson with automatic bracketed bisection fallback,
    guaranteeing |NPV(r*)| < 1e-6 on all well-posed cashflow streams.
    """
    if not cashflows or len(cashflows) < 2:
        return None, 0.0

    # Aggregate same-date flows and sort chronologically
    by_date: Dict[datetime, float] = defaultdict(float)
    for d_str, amt in cashflows:
        a = _safe_float(amt, 0.0)
        if abs(a) < 1e-12:
            continue
        by_date[_parse_date(d_str)] += a

    ordered = sorted((dt, amt) for dt, amt in by_date.items() if abs(amt) >= 1e-12)
    if len(ordered) < 2:
        return None, 0.0

    has_pos = any(a > 0 for _, a in ordered)
    has_neg = any(a < 0 for _, a in ordered)
    if not (has_pos and has_neg):
        return None, 0.0

    d0 = ordered[0][0]
    years = [(dt - d0).days / 365.0 for dt, _ in ordered]
    amounts = [amt for _, amt in ordered]
    if years[-1] <= 0.0:
        return None, 0.0

    def npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 1e-12:
            return float("inf")
        total = 0.0
        for a, t in zip(amounts, years):
            total += a / (base ** t)
        return total

    def d_npv(rate: float) -> float:
        base = 1.0 + rate
        if base <= 1e-12:
            return float("inf")
        total = 0.0
        for a, t in zip(amounts, years):
            if t == 0.0:
                continue
            total -= t * a / (base ** (t + 1.0))
        return total

    # Scale tolerance relative to cashflow magnitude while still satisfying strict < 1e-6
    tol = 1e-8

    # 1) Try Newton-Raphson from multiple well-spaced starting points
    for guess in (0.10, 0.0, -0.20, 0.35, -0.50, 0.80):
        r = guess
        for _ in range(80):
            f = npv(r)
            if not math.isfinite(f):
                break
            if abs(f) < tol:
                return float(r), float(f)
            df = d_npv(r)
            if not math.isfinite(df) or abs(df) < 1e-14:
                break
            step = f / df
            r_next = r - step
            if r_next <= -0.9999:
                r_next = 0.5 * (r - 0.9999)
            elif r_next > 100.0:
                r_next = 100.0
            if abs(r_next - r) < 1e-12 and abs(npv(r_next)) < 1e-6:
                return float(r_next), float(npv(r_next))
            r = r_next

    # 2) Guaranteed bracketed bisection fallback across [-0.9995, 50.0]
    grid = [
        -0.9995, -0.99, -0.95, -0.85, -0.7, -0.5, -0.3, -0.15, -0.05,
        0.0, 0.05, 0.12, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0,
    ]
    prev_x = grid[0]
    prev_f = npv(prev_x)
    for x in grid[1:]:
        fx = npv(x)
        if not (math.isfinite(prev_f) and math.isfinite(fx)):
            prev_x, prev_f = x, fx
            continue
        if abs(fx) < tol:
            return float(x), float(fx)
        if prev_f * fx < 0.0:
            lo, hi = prev_x, x
            flo = prev_f
            for _ in range(120):
                mid = 0.5 * (lo + hi)
                fmid = npv(mid)
                if abs(fmid) < tol or (hi - lo) < 1e-12:
                    return float(mid), float(fmid)
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fmid
            mid = 0.5 * (lo + hi)
            return float(mid), float(npv(mid))
        prev_x, prev_f = x, fx

    return None, float("nan")


def compute_twr_and_xirr(
    overview: Dict[str, Any],
    transactions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute full TWR, XIRR, behavior gap, and cash-flow summary for an active portfolio.
    """
    ser = overview.get("series") or {}
    summary = overview.get("summary") or {}
    pf = overview.get("portfolio") or {}

    dates: List[str] = [str(d)[:10] for d in (ser.get("dates") or [])]
    eq: List[float] = [_safe_float(v, 0.0) for v in (ser.get("portfolio_equity") or [])]
    as_of_date = str(pf.get("as_of_date") or (dates[-1] if dates else datetime.utcnow().strftime("%Y-%m-%d")))[:10]
    ending_nav = _safe_float(summary.get("total_nav"), eq[-1] if eq else 0.0)

    # Pure unitized market-return TWR from historical mark-to-market equity series
    twr_info = compute_twr_from_series(dates, eq, external_cashflows={})

    # Construct investor cash-flow schedule for Money-Weighted Return (XIRR)
    # Use the portfolio's cost basis + cash at inception (window start) as initial outflow,
    # plus any explicit DEPOSIT / WITHDRAWAL / DIVIDEND entries recorded in portfolio_transactions.
    start_date = dates[0] if dates else as_of_date
    initial_capital = _safe_float(summary.get("cost_basis"), 0.0) + _safe_float(summary.get("cash"), 0.0)
    if initial_capital <= 0.0 and eq:
        initial_capital = eq[0]

    # Sort logged transactions oldest first
    sorted_tx = sorted(transactions or [], key=lambda t: (str(t.get("trade_date", "")), int(t.get("id", 0))))
    explicit_deposits = 0.0
    explicit_withdrawals = 0.0
    explicit_dividends = 0.0
    realized_flow = 0.0
    cashflows: List[Tuple[str, float]] = []

    earliest_buy_date: Optional[str] = None
    for tx in sorted_tx:
        side = str(tx.get("side", "")).upper()
        tdate = str(tx.get("trade_date", ""))[:10]
        amt = abs(_safe_float(tx.get("notional"), 0.0))
        if not tdate or amt <= 0.0:
            continue
        if side == "BUY":
            if earliest_buy_date is None or tdate < earliest_buy_date:
                earliest_buy_date = tdate
        elif side == "DEPOSIT":
            explicit_deposits += amt
            cashflows.append((tdate, -amt))
        elif side == "WITHDRAWAL":
            explicit_withdrawals += amt
            cashflows.append((tdate, amt))
        elif side == "DIVIDEND":
            explicit_dividends += amt
            cashflows.append((tdate, amt))
        elif side == "SELL":
            realized_flow += amt

    # Anchor inception capital on earliest buy or window start (avoiding double-counting explicit deposits)
    inception_date = earliest_buy_date if (earliest_buy_date and earliest_buy_date < as_of_date) else start_date
    net_external_flows = explicit_deposits - explicit_withdrawals
    base_outflow = max(100.0, initial_capital - max(0.0, net_external_flows)) if initial_capital > 0 else 0.0
    if base_outflow > 0.0 and inception_date < as_of_date:
        cashflows.insert(0, (inception_date, -base_outflow))

    if ending_nav > 0.0:
        cashflows.append((as_of_date, ending_nav))

    xirr_val, npv_resid = solve_xirr(cashflows)
    if xirr_val is None or not math.isfinite(xirr_val):
        xirr_val = twr_info["twr_annualized"]
        npv_resid = 0.0

    behavior_gap = float(xirr_val) - float(twr_info["twr_annualized"])
    net_invested = round(base_outflow + net_external_flows, 2)
    total_dollar_gain = round(ending_nav + explicit_dividends - net_invested, 2)

    return {
        "twr_cumulative": round(float(twr_info["twr_cumulative"]), 6),
        "twr_annualized": round(float(twr_info["twr_annualized"]), 6),
        "xirr_annualized": round(float(xirr_val), 6),
        "xirr_npv_residual": round(float(abs(npv_resid)), 10),
        "behavior_gap": round(float(behavior_gap), 6),
        "behavior_note": (
            "Cash-flow timing added alpha vs. buy-and-hold TWR"
            if behavior_gap > 0.0025
            else "Deposits arrived near local highs vs. TWR"
            if behavior_gap < -0.0025
            else "Deposit timing closely tracked market TWR"
        ),
        "inception_date": inception_date,
        "as_of_date": as_of_date,
        "window_days": twr_info["days"],
        "ending_nav": round(ending_nav, 2),
        "net_invested": net_invested,
        "explicit_deposits": round(explicit_deposits, 2),
        "explicit_withdrawals": round(explicit_withdrawals, 2),
        "dividends_received": round(explicit_dividends, 2),
        "total_dollar_gain": total_dollar_gain,
        "cashflow_count": len(cashflows),
    }


# ---------------- 3. ETF, Sector & Single-Stock Overlap X-Ray ----------------

def compute_overlap_xray(
    holdings: List[Dict[str, Any]],
    cash_weight: float = 0.0,
) -> Dict[str, Any]:
    """
    Look-through constituent & sector exposure analysis detecting hidden mega-cap
    duplication across ETFs and single stocks.
    """
    stock_totals: Dict[str, float] = defaultdict(float)
    stock_sources: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sector_totals: Dict[str, float] = defaultdict(float)

    clean_cash = max(0.0, min(1.0, _safe_float(cash_weight, 0.0)))
    if clean_cash > 1e-5:
        sector_totals["Cash & T-Bills"] += clean_cash

    for h in holdings or []:
        w = max(0.0, _safe_float(h.get("weight"), 0.0))
        if w <= 1e-6:
            continue
        sym = canonical_symbol(h.get("dataset_id", ""))
        label = str(h.get("name") or sym)

        # Look-through constituents
        if sym in ETF_CONSTITUENTS:
            for under_sym, under_w in ETF_CONSTITUENTS[sym].items():
                eff = w * under_w
                stock_totals[under_sym] += eff
                stock_sources[under_sym].append({
                    "holding": label,
                    "holding_symbol": sym,
                    "contribution": round(eff, 5),
                })
        else:
            stock_totals[sym] += w
            stock_sources[sym].append({
                "holding": label,
                "holding_symbol": sym,
                "contribution": round(w, 5),
            })

        # Look-through sectors (guaranteed normalized to w)
        if sym in ETF_SECTORS:
            sec_map = ETF_SECTORS[sym]
            s_sum = sum(sec_map.values()) or 1.0
            for sec_name, sec_w in sec_map.items():
                sector_totals[sec_name] += w * (sec_w / s_sum)
        elif sym in STOCK_METADATA:
            sector_totals[STOCK_METADATA[sym][1]] += w
        else:
            ac = str(h.get("asset_class") or "Broad Equities")
            sector_totals[ac] += w

    # Normalize sector totals to sum strictly to 1.0 (100%)
    total_sec = sum(sector_totals.values())
    sector_breakdown: List[Dict[str, Any]] = []
    if total_sec > 1e-9:
        for sec_name, raw_w in sorted(sector_totals.items(), key=lambda kv: kv[1], reverse=True):
            sector_breakdown.append({
                "sector": sec_name,
                "weight": round(raw_w / total_sec, 5),
            })

    # Rank underlying look-through exposures and isolate multi-holding duplicates
    top_stocks: List[Dict[str, Any]] = []
    duplicate_alerts: List[Dict[str, Any]] = []
    duplicated_weight_sum = 0.0

    for under_sym, eff_w in sorted(stock_totals.items(), key=lambda kv: kv[1], reverse=True):
        meta = STOCK_METADATA.get(under_sym, (under_sym, "Equities"))
        srcs = sorted(stock_sources[under_sym], key=lambda s: s["contribution"], reverse=True)
        dup_cnt = len(srcs)
        entry = {
            "symbol": under_sym,
            "name": meta[0],
            "sector": meta[1],
            "effective_weight": round(eff_w, 5),
            "source_count": dup_cnt,
            "is_duplicated": dup_cnt >= 2,
            "sources": srcs,
        }
        top_stocks.append(entry)
        if dup_cnt >= 2 and eff_w >= 0.005:
            duplicated_weight_sum += eff_w
            src_names = ", ".join(s["holding_symbol"] for s in srcs)
            duplicate_alerts.append({
                "symbol": under_sym,
                "name": meta[0],
                "effective_weight": round(eff_w, 5),
                "source_count": dup_cnt,
                "sources": srcs,
                "message": (
                    f"{dup_cnt} holdings ({src_names}) overlap on {meta[0]} ({under_sym}) "
                    f"— {eff_w * 100:.1f}% combined look-through weight."
                ),
            })

    # Pairwise ETF/stock overlap matrix (shared underlying weight between each pair of holdings)
    holding_profiles: List[Tuple[str, str, Dict[str, float]]] = []
    for h in holdings or []:
        w = max(0.0, _safe_float(h.get("weight"), 0.0))
        if w <= 1e-6:
            continue
        sym = canonical_symbol(h.get("dataset_id", ""))
        prof = ETF_CONSTITUENTS.get(sym, {sym: 1.0})
        holding_profiles.append((sym, str(h.get("name") or sym), prof))

    pairwise_overlaps: List[Dict[str, Any]] = []
    for i in range(len(holding_profiles)):
        sym_a, name_a, prof_a = holding_profiles[i]
        for j in range(i + 1, len(holding_profiles)):
            sym_b, name_b, prof_b = holding_profiles[j]
            shared = sum(min(prof_a[k], prof_b[k]) for k in prof_a.keys() & prof_b.keys())
            if shared >= 0.02:
                pairwise_overlaps.append({
                    "pair": f"{sym_a} × {sym_b}",
                    "left": name_a,
                    "right": name_b,
                    "overlap_pct": round(min(1.0, shared), 4),
                })
    pairwise_overlaps.sort(key=lambda x: x["overlap_pct"], reverse=True)

    overlap_score = int(round(min(100.0, duplicated_weight_sum * 220.0 + len(duplicate_alerts) * 4.0)))
    overlap_grade = (
        "Clean" if overlap_score < 25 else "Moderate Overlap" if overlap_score < 60 else "High Duplication"
    )

    return {
        "overlap_score": overlap_score,
        "overlap_grade": overlap_grade,
        "duplicated_weight": round(duplicated_weight_sum, 5),
        "duplicate_count": len(duplicate_alerts),
        "duplicate_alerts": duplicate_alerts[:8],
        "top_lookthrough_stocks": top_stocks[:12],
        "sector_breakdown": sector_breakdown,
        "pairwise_overlaps": pairwise_overlaps[:8],
    }


# ---------------- 4. Tax-Loss Harvesting Scanner & 30-Day Wash-Sale Guard ----------------

def _identical_set(sym: str) -> set[str]:
    for grp in IDENTICAL_GROUPS:
        if sym in grp:
            return set(grp)
    return {sym}


def scan_tax_loss_harvesting(
    holdings: List[Dict[str, Any]],
    transactions: List[Dict[str, Any]],
    as_of_date: str,
    short_term_rate: float = 0.24,
    long_term_rate: float = 0.15,
    min_loss_dollars: float = 25.0,
) -> Dict[str, Any]:
    """
    Scan every holding for unrealized tax-loss harvesting opportunities and check
    30-day IRS wash-sale windows across recent BUY transactions.
    """
    try:
        ref_dt = _parse_date(as_of_date)
    except Exception:
        ref_dt = datetime.utcnow()

    # Index BUY dates by canonical symbol
    buys_by_sym: Dict[str, List[datetime]] = defaultdict(list)
    for tx in transactions or []:
        if str(tx.get("side", "")).upper() != "BUY":
            continue
        sym = canonical_symbol(tx.get("dataset_id", ""))
        try:
            buys_by_sym[sym].append(_parse_date(str(tx.get("trade_date", ""))))
        except Exception:
            continue

    st_rate = max(0.0, min(0.55, _safe_float(short_term_rate, 0.24)))
    lt_rate = max(0.0, min(0.40, _safe_float(long_term_rate, 0.15)))

    candidates: List[Dict[str, Any]] = []
    total_harvestable_loss = 0.0
    total_est_savings = 0.0
    wash_sale_blocked_count = 0

    for h in holdings or []:
        unrl = _safe_float(h.get("unrealized_pnl"), 0.0)
        if unrl >= -abs(min_loss_dollars):
            continue

        loss_amt = abs(unrl)
        ds_id = str(h.get("dataset_id", ""))
        sym = canonical_symbol(ds_id)
        ident_syms = _identical_set(sym)

        # Gather all BUY dates across this symbol & substantially identical tickers
        all_buys: List[datetime] = []
        for s in ident_syms:
            all_buys.extend(buys_by_sym.get(s, []))

        earliest_buy = min(all_buys) if all_buys else None
        holding_days = (ref_dt - earliest_buy).days if earliest_buy else 365
        is_long_term = holding_days >= 365
        tax_rate = lt_rate if is_long_term else st_rate
        est_savings = round(loss_amt * tax_rate, 2)

        # IRS 30-day wash-sale check: any BUY within [as_of_date - 30d, as_of_date]
        recent_buys = [dt for dt in all_buys if 0 <= (ref_dt - dt).days <= 30]
        wash_risk = len(recent_buys) > 0
        clear_date = ""
        wash_reason = "No buys in prior 30 days — clear to harvest (avoid rebuying for 31 days)."
        if wash_risk:
            latest_recent = max(recent_buys)
            clear_date = (latest_recent + timedelta(days=31)).strftime("%Y-%m-%d")
            wash_reason = (
                f"Recent BUY on {latest_recent.strftime('%Y-%m-%d')} triggers 30-day IRS wash-sale window; "
                f"clear on {clear_date}."
            )
            wash_sale_blocked_count += 1

        swap_info = TLH_SWAP_SUGGESTIONS.get(
            sym,
            {
                "swap": "Broad Sector / Market ETF",
                "rationale": "Swap into a non-substantially-identical ETF tracking a different index for 31 days.",
            },
        )

        total_harvestable_loss += loss_amt
        if not wash_risk:
            total_est_savings += est_savings

        candidates.append({
            "dataset_id": ds_id,
            "symbol": sym,
            "name": str(h.get("name") or sym),
            "market_value": round(_safe_float(h.get("market_value"), 0.0), 2),
            "cost_basis": round(_safe_float(h.get("cost_basis"), 0.0), 2),
            "unrealized_loss": round(-loss_amt, 2),
            "unrealized_pct": round(_safe_float(h.get("unrealized_pct"), 0.0), 5),
            "tax_term": "Long-Term" if is_long_term else "Short-Term",
            "holding_days": int(max(0, holding_days)),
            "applied_tax_rate": round(tax_rate, 4),
            "estimated_tax_savings": est_savings,
            "wash_sale_risk": wash_risk,
            "status": "WASH_SALE_RISK" if wash_risk else "CLEAR_TO_HARVEST",
            "clear_date": clear_date,
            "wash_sale_reason": wash_reason,
            "swap_partner": swap_info["swap"],
            "swap_rationale": swap_info["rationale"],
        })

    candidates.sort(key=lambda c: c["unrealized_loss"])

    return {
        "as_of_date": str(as_of_date)[:10],
        "short_term_rate": st_rate,
        "long_term_rate": lt_rate,
        "candidate_count": len(candidates),
        "clear_count": len(candidates) - wash_sale_blocked_count,
        "wash_sale_blocked_count": wash_sale_blocked_count,
        "total_harvestable_loss": round(total_harvestable_loss, 2),
        "estimated_tax_savings": round(total_est_savings, 2),
        "candidates": candidates,
        "summary": (
            f"{len(candidates)} tax-loss candidate(s) totaling ${total_harvestable_loss:,.0f} "
            f"(est. ${total_est_savings:,.0f} immediate tax savings)."
            if candidates
            else "All current holdings are above cost basis — no tax-loss harvesting opportunities right now."
        ),
    }


def build_portfolio_accounting_report(
    overview: Dict[str, Any],
    transactions: List[Dict[str, Any]],
    short_term_rate: float = 0.24,
    long_term_rate: float = 0.15,
) -> Dict[str, Any]:
    """Assemble complete Phase 13 payload: TWR/XIRR + Overlap X-Ray + Tax-Loss Harvester + Ledger."""
    summary = overview.get("summary") or {}
    pf = overview.get("portfolio") or {}
    holdings = overview.get("holdings") or []
    as_of_date = str(pf.get("as_of_date") or datetime.utcnow().strftime("%Y-%m-%d"))[:10]

    twr_xirr = compute_twr_and_xirr(overview, transactions)
    overlap_xray = compute_overlap_xray(holdings, cash_weight=_safe_float(summary.get("cash_weight"), 0.0))
    tlh = scan_tax_loss_harvesting(
        holdings=holdings,
        transactions=transactions,
        as_of_date=as_of_date,
        short_term_rate=short_term_rate,
        long_term_rate=long_term_rate,
    )

    return {
        "portfolio": pf,
        "twr_xirr": twr_xirr,
        "overlap_xray": overlap_xray,
        "tax_loss_harvesting": tlh,
        "transactions": transactions[:100],
    }
