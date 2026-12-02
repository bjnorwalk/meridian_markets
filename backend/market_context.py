"""
market_context.py
-----------------

Phase 11 (v8.0) Live Market Pulse Tape, Persistent Watchlist,
52-Week Context, Risk Tier Classification & Live News Headlines.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
import sqlite3
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_feeds import _default_http_get, resolve_yahoo_symbol, sanitize_symbol


WATCHLIST_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_watchlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    symbol TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    UNIQUE(workspace_id, symbol)
);
"""

DEFAULT_WATCHLIST: List[Tuple[str, str]] = [
    ("SP500", "S&P 500"),
    ("QQQ", "Nasdaq-100"),
    ("NVDA", "NVIDIA"),
    ("AAPL", "Apple"),
    ("TLT", "20Y Treasury"),
    ("GLD", "Gold"),
    ("BTC-USD", "Bitcoin"),
    ("^VIX", "VIX Vol"),
]

# Maps watchlist symbols to built-in offline companion IDs when not yet live-fetched
COMPANION_FALLBACK_MAP: Dict[str, str] = {
    "SP500": "sp500",
    "^GSPC": "sp500",
    "SPY": "sp500",
    "QQQ": "qqq_macro",
    "TLT": "tlt_macro",
    "GLD": "gld_macro",
    "^VIX": "vix_macro",
    "VIX": "vix_macro",
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def classify_risk_tier(ann_vol: float) -> Dict[str, str]:
    """Translate annualized volatility into a beginner-friendly risk tier."""
    v = _safe_float(ann_vol, 0.15)
    if v < 0.14:
        return {"tier": "Calm", "color": "#2dd4a0", "summary": "Low day-to-day swings compared to stocks."}
    if v < 0.24:
        return {"tier": "Moderate", "color": "#38bdf8", "summary": "Typical broad-market price movement."}
    if v < 0.40:
        return {"tier": "High", "color": "#e8a849", "summary": "Noticeable swings — size positions carefully."}
    return {"tier": "Extreme", "color": "#f43f5e", "summary": "Sharp rapid moves; high drawdowns are common."}


def translate_market_weather(
    current_regime: str,
    state_names: List[str],
    vol_20d: float,
    next_10d_bull_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """Translate technical Markov/HMM state into plain-English Market Weather."""
    idx = state_names.index(current_regime) if current_regime in state_names else max(0, len(state_names) - 1)
    n = max(1, len(state_names))
    rel = idx / max(n - 1, 1) if n > 1 else 0.5
    v = _safe_float(vol_20d, 0.15)

    if rel >= 0.66 and v < 0.22:
        weather = "Clear Skies"
        tone = "positive"
        color = "#2dd4a0"
        headline = "Markets are in a calm upward trend."
        guidance = "Historically favorable environment for staying invested and steady monthly contributions."
    elif rel <= 0.34 or v >= 0.28:
        weather = "Storm Watch"
        tone = "caution"
        color = "#f43f5e"
        headline = "Elevated volatility or downward pressure detected."
        guidance = "Prioritize diversification across bonds, gold, or cash reserves and avoid panic-selling."
    else:
        weather = "Partly Cloudy"
        tone = "neutral"
        color = "#e8a849"
        headline = "Sideways or mixed momentum — markets are searching for direction."
        guidance = "Stick to balanced target weights and rebalance only if holdings drift meaningfully."

    outlook_note = (
        f"Model estimates roughly {round(next_10d_bull_prob * 100)}% odds of positive conditions over the next 2 weeks."
        if next_10d_bull_prob is not None
        else f"Recent 20-day annualized volatility is {v * 100:.1f}%."
    )
    return {
        "weather": weather,
        "tone": tone,
        "color": color,
        "technical_regime": current_regime,
        "headline": headline,
        "guidance": guidance,
        "outlook_note": outlook_note,
        "positive_prob": round(_safe_float(next_10d_bull_prob, 0.5), 4) if next_10d_bull_prob is not None else None,
        "vol_20d": round(v, 5),
    }


class MarketContextManager:
    """Manages per-user SQLite watchlists, sparkline quotes, 52W ranges, and news headlines."""

    def __init__(
        self,
        db_path: str,
        http_getter: Optional[Callable[[str, float], str]] = None,
    ) -> None:
        self.db_path = db_path
        self.http_getter = http_getter or _default_http_get
        self._lock = threading.RLock()
        self._news_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._quote_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(WATCHLIST_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_default_watchlist(self, workspace_id: str = "default") -> None:
        with self._lock:
            with self._connect() as conn:
                cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM user_watchlists WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()["c"]
                if cnt == 0:
                    now = time.time()
                    for idx, (sym, lbl) in enumerate(DEFAULT_WATCHLIST):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO user_watchlists (workspace_id, symbol, label, sort_order, created_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (workspace_id, sym, lbl, idx, now),
                        )

    def list_watchlist_raw(self, workspace_id: str = "default") -> List[Dict[str, Any]]:
        self.ensure_default_watchlist(workspace_id)
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM user_watchlists WHERE workspace_id = ? ORDER BY sort_order ASC, id ASC",
                    (workspace_id,),
                ).fetchall()
                return [dict(r) for r in rows]

    def add_symbol(self, symbol: str, label: str = "", workspace_id: str = "default") -> List[Dict[str, Any]]:
        self.ensure_default_watchlist(workspace_id)
        sym = sanitize_symbol(symbol)
        lbl = (label or sym).strip()[:40]
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                max_ord = conn.execute(
                    "SELECT COALESCE(MAX(sort_order), 0) AS m FROM user_watchlists WHERE workspace_id = ?",
                    (workspace_id,),
                ).fetchone()["m"]
                conn.execute(
                    """
                    INSERT INTO user_watchlists (workspace_id, symbol, label, sort_order, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(workspace_id, symbol) DO UPDATE SET label = excluded.label
                    """,
                    (workspace_id, sym, lbl, int(max_ord) + 1, now),
                )
        return self.list_watchlist_raw(workspace_id)

    def remove_symbol(self, symbol: str, workspace_id: str = "default") -> List[Dict[str, Any]]:
        sym = sanitize_symbol(symbol)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM user_watchlists WHERE workspace_id = ? AND symbol = ?",
                    (workspace_id, sym),
                )
        return self.list_watchlist_raw(workspace_id)

    def _quote_from_df(self, symbol: str, label: str, df: pd.DataFrame, dataset_id: str) -> Dict[str, Any]:
        vals = df["value"].to_numpy(dtype=float)
        last_px = float(vals[-1])
        prev_px = float(vals[-2]) if len(vals) >= 2 else last_px
        day_pct = (last_px / prev_px - 1.0) if prev_px > 1e-9 else 0.0
        tail = vals[-22:] if len(vals) >= 22 else vals
        rets = np.diff(tail) / np.maximum(tail[:-1], 1e-9) if len(tail) > 2 else np.zeros(1)
        vol_20d = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.15
        y_tail = vals[-252:] if len(vals) >= 252 else vals
        high_52w = float(np.max(y_tail))
        low_52w = float(np.min(y_tail))
        pos_52w = (last_px - low_52w) / max(high_52w - low_52w, 1e-9)
        risk = classify_risk_tier(vol_20d)
        spark = [round(_safe_float(v), 2) for v in tail[-20:]]
        return {
            "symbol": symbol,
            "label": label or symbol,
            "dataset_id": dataset_id,
            "price": round(_safe_float(last_px), 2),
            "day_change_pct": round(_safe_float(day_pct), 5),
            "vol_20d": round(_safe_float(vol_20d), 5),
            "risk_tier": risk["tier"],
            "risk_color": risk["color"],
            "high_52w": round(_safe_float(high_52w), 2),
            "low_52w": round(_safe_float(low_52w), 2),
            "range_52w_pos": round(float(np.clip(pos_52w, 0.0, 1.0)), 4),
            "sparkline": spark,
            "source": "local",
        }

    def _fetch_fast_yahoo_quote(self, symbol: str, label: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        cached = self._quote_cache.get(symbol)
        if cached and (now - cached[0]) < 300:
            return cached[1]
        try:
            y_sym = resolve_yahoo_symbol(symbol)
            q_sym = urllib.parse.quote(y_sym, safe="")
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}?range=1mo&interval=1d"
            raw = self.http_getter(url, 3.5)
            data = json.loads(raw)
            res = (data.get("chart") or {}).get("result", [None])[0]
            if not res:
                return None
            meta = res.get("meta") or {}
            closes = [
                float(x)
                for x in ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close", [])
                if x is not None and math.isfinite(float(x)) and float(x) > 0
            ]
            if not closes:
                return None
            last_px = float(meta.get("regularMarketPrice") or closes[-1])
            # CRITICAL: chartPreviousClose is the close 1 MONTH ago on range=1mo!
            # Use prior trading session close (closes[-2]) for true 1-day change %.
            if len(closes) >= 2:
                prev_px = float(closes[-2]) if abs(last_px - closes[-1]) / max(closes[-1], 1e-9) < 0.001 else float(closes[-1])
            else:
                prev_px = float(meta.get("previousClose") or last_px)
            day_pct = (last_px / prev_px - 1.0) if prev_px > 1e-9 else 0.0
            rets = np.diff(closes) / np.maximum(np.asarray(closes[:-1]), 1e-9) if len(closes) > 2 else np.zeros(1)
            vol_20d = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.18
            high_52w = float(meta.get("fiftyTwoWeekHigh") or max(closes))
            low_52w = float(meta.get("fiftyTwoWeekLow") or min(closes))
            pos_52w = (last_px - low_52w) / max(high_52w - low_52w, 1e-9)
            risk = classify_risk_tier(vol_20d)
            out = {
                "symbol": symbol,
                "label": label or str(meta.get("shortName") or symbol),
                "dataset_id": "",
                "price": round(_safe_float(last_px), 2),
                "day_change_pct": round(_safe_float(day_pct), 5),
                "vol_20d": round(_safe_float(vol_20d), 5),
                "risk_tier": risk["tier"],
                "risk_color": risk["color"],
                "high_52w": round(_safe_float(high_52w), 2),
                "low_52w": round(_safe_float(low_52w), 2),
                "range_52w_pos": round(float(np.clip(pos_52w, 0.0, 1.0)), 4),
                "sparkline": [round(_safe_float(v), 2) for v in closes[-20:]],
                "source": "yahoo",
            }
            self._quote_cache[symbol] = (now, out)
            return out
        except Exception:
            return None

    def get_watchlist_quotes(
        self,
        available_datasets: Dict[str, Tuple[pd.DataFrame, str]],
        workspace_id: str = "default",
        allow_network: bool = True,
    ) -> List[Dict[str, Any]]:
        rows = self.list_watchlist_raw(workspace_id)
        items: List[Dict[str, Any]] = []
        for row in rows:
            sym = str(row["symbol"]).upper()
            lbl = str(row["label"] or sym)
            slug = sym.lower().replace("^", "").replace("-", "_")
            candidates = []
            if slug in available_datasets:
                candidates.append(slug)
            if sym in COMPANION_FALLBACK_MAP and COMPANION_FALLBACK_MAP[sym] in available_datasets:
                cid = COMPANION_FALLBACK_MAP[sym]
                if cid not in candidates:
                    candidates.append(cid)

            ds_id = None
            if candidates:
                # Always pick the freshest dataset (highest latest observation_date)
                ds_id = max(candidates, key=lambda k: available_datasets[k][0]["observation_date"].iloc[-1])

            if ds_id is not None:
                df, ds_name = available_datasets[ds_id]
                items.append(self._quote_from_df(sym, lbl or ds_name, df, ds_id))
            else:
                live = self._fetch_fast_yahoo_quote(sym, lbl) if allow_network else None
                if live is not None:
                    items.append(live)
                else:
                    items.append(
                        {
                            "symbol": sym,
                            "label": lbl,
                            "dataset_id": "",
                            "price": 0.0,
                            "day_change_pct": 0.0,
                            "vol_20d": 0.0,
                            "risk_tier": "Moderate",
                            "risk_color": "#38bdf8",
                            "high_52w": 0.0,
                            "low_52w": 0.0,
                            "range_52w_pos": 0.5,
                            "sparkline": [],
                            "source": "unloaded",
                        }
                    )
        return items

    def get_ticker_context(
        self,
        symbol: str,
        df: Optional[pd.DataFrame] = None,
        display_name: str = "",
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """Return 52W range, risk tier, plain-English profile & live Yahoo news headlines."""
        sym = sanitize_symbol(symbol)
        y_sym = resolve_yahoo_symbol(sym)
        now = time.time()

        # Local quantitative context from loaded DataFrame
        base: Dict[str, Any] = {
            "symbol": sym,
            "yahoo_symbol": y_sym,
            "name": display_name or sym,
            "price": 0.0,
            "day_change_pct": 0.0,
            "high_52w": 0.0,
            "low_52w": 0.0,
            "range_52w_pos": 0.5,
            "vol_20d": 0.15,
            "risk_tier": "Moderate",
            "risk_color": "#38bdf8",
            "risk_summary": "Typical broad-market price movement.",
            "exchange": "",
            "instrument_type": "ASSET",
            "news": [],
        }
        if df is not None and len(df) >= 2:
            q = self._quote_from_df(sym, display_name or sym, df, "")
            risk = classify_risk_tier(q["vol_20d"])
            base.update(
                {
                    "price": q["price"],
                    "day_change_pct": q["day_change_pct"],
                    "high_52w": q["high_52w"],
                    "low_52w": q["low_52w"],
                    "range_52w_pos": q["range_52w_pos"],
                    "vol_20d": q["vol_20d"],
                    "risk_tier": risk["tier"],
                    "risk_color": risk["color"],
                    "risk_summary": risk["summary"],
                }
            )

        if not allow_network:
            return base

        cached = self._news_cache.get(y_sym)
        if cached and (now - cached[0]) < 600:
            net_data = cached[1]
        else:
            net_data = {"news": [], "exchange": "", "instrument_type": ""}
            try:
                enc = urllib.parse.quote(y_sym)
                url = f"https://query2.finance.yahoo.com/v1/finance/search?q={enc}&quotesCount=3&newsCount=6"
                raw = self.http_getter(url, 3.5)
                payload = json.loads(raw)
                quotes = payload.get("quotes") or []
                if quotes:
                    q0 = quotes[0]
                    net_data["exchange"] = str(q0.get("exchDisp") or q0.get("exchange") or "")
                    net_data["instrument_type"] = str(q0.get("quoteType") or "ASSET")
                news_out = []
                for item in (payload.get("news") or [])[:6]:
                    ts = item.get("providerPublishTime")
                    pub_date = (
                        datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
                        if ts
                        else ""
                    )
                    news_out.append(
                        {
                            "title": str(item.get("title") or "").strip(),
                            "publisher": str(item.get("publisher") or "Market News").strip(),
                            "link": str(item.get("link") or "").strip(),
                            "published_at": pub_date,
                        }
                    )
                net_data["news"] = [n for n in news_out if n["title"]]
                self._news_cache[y_sym] = (now, net_data)
            except Exception:
                pass

        base["exchange"] = net_data.get("exchange") or base["exchange"]
        base["instrument_type"] = net_data.get("instrument_type") or base["instrument_type"]
        base["news"] = net_data.get("news") or []
        return base
