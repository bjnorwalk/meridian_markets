"""
realtime_providers.py
---------------------

v12.5 Real-Time Data & Provider Expansion Engine:
- Shared thread-safe TTL quote/intelligence/macro cache (deduplicates multi-tab & SSE traffic)
- Real-Time Live Quote Waterfall:
    * US Equities/ETFs: Alpaca v2 Batch Snapshots -> Finnhub /quote -> Yahoo Chart -> Local DB
    * Crypto (BTC-USD, ETH-USD, SOL-USD): Coinbase Exchange Spot API (free, 24/7) -> Yahoo -> Local
    * Indices (^GSPC, ^VIX, ^VIX3M): Yahoo Chart Intraday Spot -> Local
- Finnhub Market Intelligence:
    * Company Profile (/stock/profile2)
    * Key Fundamentals & Valuation Metrics (/stock/metric?metric=all)
    * Upcoming Earnings Calendar (/calendar/earnings)
    * Real Company News (/company-news)
- FRED Macro Regime Pack Auto-Hydration:
    * T10Y2Y (10Y-2Y Yield Curve Spread)
    * BAMLH0A0HYM2 (US High-Yield Credit OAS)
    * DGS10 (10-Year US Treasury Yield)
    * DTWEXBGS (Broad Trade-Weighted US Dollar Index)
    * Composite Macro Stress Score (0-100) + Plain-English Macro Backdrop
- Real Corporate Dividend & Split Auto-Sync into Phase 13 Portfolio Transaction Ledger
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import math
import os
import re
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_feeds import (
    FRED_KNOWN_SERIES,
    MarketDataFeedManager,
    _alpaca_credentials,
    _default_http_get,
    _is_us_equity_symbol,
    fetch_alpaca_snapshots,
    fetch_yahoo_corporate_actions,
    resolve_yahoo_symbol,
    sanitize_symbol,
)


FRED_MACRO_PACK: List[Dict[str, str]] = [
    {
        "series_id": "T10Y2Y",
        "key": "yield_curve_10y2y",
        "label": "10Y-2Y Curve",
        "full_name": "10Y-2Y Treasury Spread",
        "unit": "%",
    },
    {
        "series_id": "BAMLH0A0HYM2",
        "key": "hy_credit_oas",
        "label": "HY Credit OAS",
        "full_name": "US High-Yield Credit Spread",
        "unit": "%",
    },
    {
        "series_id": "DGS10",
        "key": "treasury_10y",
        "label": "10Y Treasury",
        "full_name": "10-Year US Treasury Yield",
        "unit": "%",
    },
    {
        "series_id": "DTWEXBGS",
        "key": "usd_broad",
        "label": "USD Broad",
        "full_name": "Trade-Weighted US Dollar Index",
        "unit": "idx",
    },
]

DATASET_TO_SYMBOL_MAP: Dict[str, str] = {
    "sp500": "SPY",
    "qqq_macro": "QQQ",
    "tlt_macro": "TLT",
    "gld_macro": "GLD",
    "vix_macro": "^VIX",
    "vix3m_macro": "^VIX3M",
}


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _finnhub_api_key() -> str:
    return (os.environ.get("FINNHUB_API_KEY") or "").strip()


def _is_crypto_symbol(sym: str) -> bool:
    s = (sym or "").strip().upper()
    return s.endswith("-USD") and len(s) >= 5


def _offline_mode() -> bool:
    return str(os.environ.get("REGIME_OFFLINE_MODE", "")).lower() in ("1", "true", "yes")


class SharedQuoteCache:
    """Thread-safe shared TTL cache with optional pluggable persistent KV backend."""

    def __init__(self, persistent_store: Optional[Any] = None) -> None:
        self._lock = threading.RLock()
        self._store: Dict[str, Tuple[float, Any]] = {}
        self._persistent_store = persistent_store
        self.hits = 0
        self.misses = 0

    def attach_persistent_store(self, store: Any) -> None:
        with self._lock:
            self._persistent_store = store

    def get(self, key: str, ttl_seconds: float) -> Optional[Any]:
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is not None:
                ts, val = entry
                if (now - ts) <= ttl_seconds:
                    self.hits += 1
                    return val
            if self._persistent_store is not None:
                try:
                    pval = self._persistent_store.get_cached_value(key, ttl_seconds)
                    if pval is not None:
                        self._store[key] = (now, pval)
                        self.hits += 1
                        return pval
                except Exception:
                    pass
            self.misses += 1
            return None

    def set(self, key: str, value: Any, ttl_seconds: float = 300.0) -> None:
        now = time.time()
        with self._lock:
            self._store[key] = (now, value)
            if len(self._store) > 512:
                # Evict oldest 64 entries to keep memory bounded
                oldest = sorted(self._store.items(), key=lambda kv: kv[1][0])[:64]
                for k, _ in oldest:
                    self._store.pop(k, None)
            if self._persistent_store is not None:
                try:
                    self._persistent_store.set_cached_value(key, value, ttl_seconds)
                except Exception:
                    pass

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
                "persistent_backed": self._persistent_store is not None,
            }


class RealtimeMarketHub:
    """Unified multi-provider real-time quote, Finnhub intelligence, FRED macro & dividend sync hub."""

    def __init__(
        self,
        feeds: MarketDataFeedManager,
        http_getter: Optional[Callable[[str, float], str]] = None,
        cache: Optional[SharedQuoteCache] = None,
    ) -> None:
        self.feeds = feeds
        self.http_getter = http_getter or _default_http_get
        self.cache = cache or SharedQuoteCache()

    # ------------------------------------------------------------------
    # 1. Live Multi-Provider Quote Waterfall (Alpaca -> Finnhub -> Coinbase -> Yahoo -> Local)
    # ------------------------------------------------------------------
    def _fetch_finnhub_quote(self, sym: str) -> Optional[Dict[str, Any]]:
        api_key = _finnhub_api_key()
        if not api_key or not _is_us_equity_symbol(sym):
            return None
        q_sym = urllib.parse.quote(sym, safe="")
        url = f"https://finnhub.io/api/v1/quote?symbol={q_sym}&token={urllib.parse.quote(api_key, safe='')}"
        try:
            raw = self.http_getter(url, 6.0)
            data = json.loads(raw)
        except Exception:
            return None
        px = _safe_float(data.get("c"), None)
        if px is None or px <= 0:
            return None
        prev_c = _safe_float(data.get("pc"), px) or px
        chg = _safe_float(data.get("d"), px - prev_c) or 0.0
        dp = _safe_float(data.get("dp"), None)
        chg_pct = (dp / 100.0) if dp is not None else ((px / prev_c - 1.0) if prev_c > 1e-9 else 0.0)
        return {
            "symbol": sym,
            "price": round(px, 4),
            "prev_close": round(prev_c, 4),
            "change": round(chg, 4),
            "day_change_pct": round(chg_pct, 6),
            "high": round(_safe_float(data.get("h"), px) or px, 4),
            "low": round(_safe_float(data.get("l"), px) or px, 4),
            "source": "finnhub",
            "is_live": True,
            "as_of_ts": time.time(),
        }

    def _fetch_coinbase_spot(self, sym: str, prev_close_hint: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not _is_crypto_symbol(sym):
            return None
        pair = sym.upper()
        url = f"https://api.coinbase.com/v2/prices/{urllib.parse.quote(pair, safe='-')}/spot"
        try:
            raw = self.http_getter(url, 6.0)
            data = json.loads(raw)
            amt = _safe_float(((data.get("data") or {}).get("amount")), None)
        except Exception:
            return None
        if amt is None or amt <= 0:
            return None
        prev_c = prev_close_hint if (prev_close_hint and prev_close_hint > 0) else amt
        chg = amt - prev_c
        chg_pct = (amt / prev_c - 1.0) if prev_c > 1e-9 else 0.0
        return {
            "symbol": sym,
            "price": round(amt, 4),
            "prev_close": round(prev_c, 4),
            "change": round(chg, 4),
            "day_change_pct": round(chg_pct, 6),
            "high": round(max(amt, prev_c), 4),
            "low": round(min(amt, prev_c), 4),
            "source": "coinbase",
            "is_live": True,
            "as_of_ts": time.time(),
        }

    def _fetch_yahoo_spot(self, sym: str) -> Optional[Dict[str, Any]]:
        y_sym = resolve_yahoo_symbol(sym)
        q_sym = urllib.parse.quote(y_sym, safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}?range=5d&interval=1d"
        raw = ""
        for u in (url, url.replace("query1.finance.yahoo.com", "query2.finance.yahoo.com")):
            try:
                raw = self.http_getter(u, 6.0)
                break
            except Exception:
                continue
        if not raw:
            return None
        try:
            payload = json.loads(raw)
            res = ((payload.get("chart") or {}).get("result") or [None])[0] or {}
            meta = res.get("meta") or {}
            closes = [c for c in (((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []) if c is not None]
        except Exception:
            return None
        px = _safe_float(meta.get("regularMarketPrice"), None)
        if (px is None or px <= 0) and closes:
            px = _safe_float(closes[-1], None)
        if px is None or px <= 0:
            return None
        prev_c = _safe_float(meta.get("previousClose"), None)
        if prev_c is None or prev_c <= 0:
            prev_c = _safe_float(closes[-2], None) if len(closes) >= 2 else _safe_float(meta.get("chartPreviousClose"), px)
        if prev_c is None or prev_c <= 0:
            prev_c = px
        chg = px - prev_c
        chg_pct = (px / prev_c - 1.0) if prev_c > 1e-9 else 0.0
        return {
            "symbol": sym,
            "price": round(px, 4),
            "prev_close": round(prev_c, 4),
            "change": round(chg, 4),
            "day_change_pct": round(chg_pct, 6),
            "high": round(_safe_float(meta.get("regularMarketDayHigh"), px) or px, 4),
            "low": round(_safe_float(meta.get("regularMarketDayLow"), px) or px, 4),
            "source": "yahoo",
            "is_live": True,
            "as_of_ts": time.time(),
        }

    def _local_quote(self, sym: str, df: pd.DataFrame) -> Dict[str, Any]:
        vals = df["value"].to_numpy(dtype=float)
        px = float(vals[-1])
        prev_c = float(vals[-2]) if len(vals) >= 2 else px
        chg = px - prev_c
        chg_pct = (px / prev_c - 1.0) if prev_c > 1e-9 else 0.0
        return {
            "symbol": sym,
            "price": round(px, 4),
            "prev_close": round(prev_c, 4),
            "change": round(chg, 4),
            "day_change_pct": round(chg_pct, 6),
            "high": round(max(px, prev_c), 4),
            "low": round(min(px, prev_c), 4),
            "source": "local",
            "is_live": False,
            "as_of_ts": time.time(),
        }

    def get_live_quotes(
        self,
        symbols: List[str],
        local_lookup: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
        allow_network: bool = True,
        force_refresh: bool = False,
        ttl_seconds: float = 15.0,
    ) -> Dict[str, Any]:
        """Return real-time batch quotes with shared TTL deduplication and strict finite outputs."""
        clean_syms: List[str] = []
        seen = set()
        for s in symbols[:24]:
            try:
                cs = sanitize_symbol(s)
            except Exception:
                continue
            if cs not in seen:
                seen.add(cs)
                clean_syms.append(cs)

        if not clean_syms:
            return {"quotes": [], "providers_used": [], "cache_stats": self.cache.stats(), "as_of_ts": time.time()}

        results: Dict[str, Dict[str, Any]] = {}
        uncached: List[str] = []

        for sym in clean_syms:
            ckey = f"quote:{sym}"
            if not force_refresh:
                cached = self.cache.get(ckey, ttl_seconds)
                if cached is not None:
                    results[sym] = dict(cached)
                    continue
            uncached.append(sym)

        net_ok = allow_network and not _offline_mode()

        if uncached and net_ok:
            # 1) Batch Alpaca Snapshots for all US equities/ETFs in 1 single API call
            us_equities = [s for s in uncached if _is_us_equity_symbol(s)]
            if us_equities and _alpaca_credentials():
                getter = self.http_getter if self.http_getter is not _default_http_get else None
                snaps = fetch_alpaca_snapshots(us_equities, http_getter=getter)
                for sym, q in snaps.items():
                    results[sym] = q
                    self.cache.set(f"quote:{sym}", q, ttl_seconds=60.0)

            # 2) Resolve remaining symbols concurrently (Finnhub -> Coinbase -> Yahoo)
            remaining = [s for s in uncached if s not in results]

            def _resolve_one(sym: str) -> Optional[Tuple[str, Dict[str, Any]]]:
                q: Optional[Dict[str, Any]] = None
                if _is_crypto_symbol(sym):
                    prev_hint: Optional[float] = None
                    if local_lookup:
                        ldf = local_lookup(sym)
                        if ldf is not None and len(ldf) >= 2:
                            prev_hint = _safe_float(ldf["value"].iloc[-2], None)
                    q = self._fetch_coinbase_spot(sym, prev_close_hint=prev_hint)
                    if q is None:
                        q = self._fetch_yahoo_spot(sym)
                elif _is_us_equity_symbol(sym):
                    q = self._fetch_finnhub_quote(sym)
                    if q is None:
                        q = self._fetch_yahoo_spot(sym)
                else:
                    q = self._fetch_yahoo_spot(sym)
                return (sym, q) if q is not None else None

            if remaining:
                with ThreadPoolExecutor(max_workers=min(6, len(remaining))) as pool:
                    for item in pool.map(_resolve_one, remaining):
                        if item is not None:
                            sym, q = item
                            results[sym] = q
                            self.cache.set(f"quote:{sym}", q, ttl_seconds=60.0)

        # 3) Local dataset fallback for any still-missing symbol
        ordered: List[Dict[str, Any]] = []
        providers = set()
        for sym in clean_syms:
            q = results.get(sym)
            if q is None and local_lookup is not None:
                ldf = local_lookup(sym)
                if ldf is not None and len(ldf) >= 1:
                    q = self._local_quote(sym, ldf)
            if q is not None:
                providers.add(q["source"])
                ordered.append(q)

        return {
            "quotes": ordered,
            "providers_used": sorted(providers),
            "cache_stats": self.cache.stats(),
            "as_of_ts": time.time(),
        }

    # ------------------------------------------------------------------
    # 2. Finnhub Company Fundamentals, Upcoming Earnings & News
    # ------------------------------------------------------------------
    def _finnhub_get_json(self, path_and_query: str, timeout: float = 7.0) -> Optional[Any]:
        api_key = _finnhub_api_key()
        if not api_key:
            return None
        sep = "&" if "?" in path_and_query else "?"
        url = f"https://finnhub.io/api/v1{path_and_query}{sep}token={urllib.parse.quote(api_key, safe='')}"
        try:
            raw = self.http_getter(url, timeout)
            return json.loads(raw)
        except Exception:
            return None

    def get_symbol_intelligence(
        self,
        symbol: str,
        local_df: Optional[pd.DataFrame] = None,
        allow_network: bool = True,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetch cached Finnhub fundamentals, upcoming earnings, profile & news with safe fallback."""
        raw_sym = sanitize_symbol(symbol)
        # Map benchmark proxies to liquid ETF ticker for Finnhub intelligence
        fh_sym = "SPY" if raw_sym in ("SP500", "^GSPC") else raw_sym
        ckey = f"intel:{fh_sym}"
        if not force_refresh:
            cached = self.cache.get(ckey, ttl_seconds=600.0)
            if cached is not None:
                return dict(cached)

        net_ok = allow_network and not _offline_mode() and bool(_finnhub_api_key()) and _is_us_equity_symbol(fh_sym)

        profile: Dict[str, Any] = {}
        metrics: Dict[str, Any] = {}
        upcoming_earnings: Optional[Dict[str, Any]] = None
        news: List[Dict[str, Any]] = []
        provider = "local"

        if net_ok:
            today = datetime.now(timezone.utc).date()
            from_news = (today - timedelta(days=14)).strftime("%Y-%m-%d")
            to_news = today.strftime("%Y-%m-%d")
            to_earn = (today + timedelta(days=120)).strftime("%Y-%m-%d")
            q_sym = urllib.parse.quote(fh_sym, safe="")

            def _get_profile() -> Any:
                return self._finnhub_get_json(f"/stock/profile2?symbol={q_sym}")

            def _get_metric() -> Any:
                return self._finnhub_get_json(f"/stock/metric?symbol={q_sym}&metric=all")

            def _get_earnings() -> Any:
                return self._finnhub_get_json(f"/calendar/earnings?from={to_news}&to={to_earn}&symbol={q_sym}")

            def _get_news() -> Any:
                return self._finnhub_get_json(f"/company-news?symbol={q_sym}&from={from_news}&to={to_news}")

            with ThreadPoolExecutor(max_workers=4) as pool:
                f_prof = pool.submit(_get_profile)
                f_met = pool.submit(_get_metric)
                f_earn = pool.submit(_get_earnings)
                f_news = pool.submit(_get_news)
                p_raw = f_prof.result()
                m_raw = f_met.result()
                e_raw = f_earn.result()
                n_raw = f_news.result()

            if isinstance(p_raw, dict) and p_raw.get("name"):
                provider = "finnhub"
                mcap = _safe_float(p_raw.get("marketCapitalization"), None)
                profile = {
                    "name": str(p_raw.get("name") or fh_sym),
                    "ticker": str(p_raw.get("ticker") or fh_sym),
                    "exchange": str(p_raw.get("exchange") or ""),
                    "industry": str(p_raw.get("finnhubIndustry") or ""),
                    "country": str(p_raw.get("country") or "US"),
                    "market_cap_usd_m": round(mcap, 2) if mcap is not None else None,
                    "weburl": str(p_raw.get("weburl") or ""),
                    "ipo": str(p_raw.get("ipo") or ""),
                }

            if isinstance(m_raw, dict) and isinstance(m_raw.get("metric"), dict):
                provider = "finnhub"
                m = m_raw["metric"]
                pe = _safe_float(m.get("peTTM"), None) or _safe_float(m.get("peNormalizedAnnual"), None)
                beta = _safe_float(m.get("beta"), None)
                div_y = _safe_float(m.get("dividendYieldIndicatedAnnual"), None)
                eps = _safe_float(m.get("epsTTM"), None)
                rev_g = _safe_float(m.get("revenueGrowthTTMYoy"), None)
                roe = _safe_float(m.get("roeTTM"), None)
                hi52 = _safe_float(m.get("52WeekHigh"), None)
                lo52 = _safe_float(m.get("52WeekLow"), None)
                metrics = {
                    "pe_ttm": round(pe, 2) if pe is not None else None,
                    "beta": round(beta, 2) if beta is not None else None,
                    "dividend_yield_pct": round(div_y, 2) if div_y is not None else None,
                    "eps_ttm": round(eps, 2) if eps is not None else None,
                    "revenue_growth_yoy_pct": round(rev_g, 2) if rev_g is not None else None,
                    "roe_ttm_pct": round(roe, 2) if roe is not None else None,
                    "high_52w": round(hi52, 2) if hi52 is not None else None,
                    "low_52w": round(lo52, 2) if lo52 is not None else None,
                }

            if isinstance(e_raw, dict) and isinstance(e_raw.get("earningsCalendar"), list):
                cals = [c for c in e_raw["earningsCalendar"] if isinstance(c, dict) and c.get("date")]
                cals.sort(key=lambda c: str(c.get("date")))
                if cals:
                    nxt = cals[0]
                    eps_est = _safe_float(nxt.get("epsEstimate"), None)
                    rev_est = _safe_float(nxt.get("revenueEstimate"), None)
                    hour_map = {"bmo": "Before Open", "amc": "After Close", "dmh": "During Market"}
                    upcoming_earnings = {
                        "date": str(nxt.get("date"))[:10],
                        "quarter": nxt.get("quarter"),
                        "year": nxt.get("year"),
                        "eps_estimate": round(eps_est, 3) if eps_est is not None else None,
                        "revenue_estimate": round(rev_est, 0) if rev_est is not None else None,
                        "session": hour_map.get(str(nxt.get("hour") or "").lower(), "TBD"),
                    }

            if isinstance(n_raw, list):
                for art in n_raw[:8]:
                    if not isinstance(art, dict) or not art.get("headline"):
                        continue
                    dt_epoch = _safe_float(art.get("datetime"), 0.0) or 0.0
                    pub_str = (
                        datetime.fromtimestamp(dt_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                        if dt_epoch > 0
                        else ""
                    )
                    news.append({
                        "title": str(art.get("headline"))[:180],
                        "source": str(art.get("source") or "Finnhub"),
                        "publisher": str(art.get("source") or "Finnhub"),
                        "url": str(art.get("url") or ""),
                        "link": str(art.get("url") or ""),
                        "published": pub_str,
                        "published_at": pub_str,
                        "summary": str(art.get("summary") or "")[:240],
                    })

        # Fill 52W high/low from local_df if Finnhub didn't supply them
        if local_df is not None and len(local_df) >= 5:
            vals = local_df["value"].to_numpy(dtype=float)
            tail_y = vals[-252:] if len(vals) >= 252 else vals
            metrics.setdefault("high_52w", round(float(np.max(tail_y)), 2))
            metrics.setdefault("low_52w", round(float(np.min(tail_y)), 2))

        payload = {
            "symbol": raw_sym,
            "finnhub_symbol": fh_sym,
            "provider": provider,
            "finnhub_connected": bool(_finnhub_api_key()),
            "profile": profile,
            "metrics": metrics,
            "upcoming_earnings": upcoming_earnings,
            "news": news,
            "as_of_ts": time.time(),
        }
        self.cache.set(ckey, payload, ttl_seconds=600.0)
        return payload

    # ------------------------------------------------------------------
    # 3. FRED Macro Regime Pack Auto-Hydration
    # ------------------------------------------------------------------
    def _fetch_fred_json_recent(self, series_id: str, api_key: str) -> Optional[List[Tuple[str, float]]]:
        """Fetch latest ~60 observations directly from official FRED JSON API (preserves negative spreads)."""
        url = (
            f"https://api.stlouisfed.org/fred/series/observations"
            f"?series_id={urllib.parse.quote(series_id, safe='')}"
            f"&api_key={urllib.parse.quote(api_key, safe='')}"
            f"&file_type=json&sort_order=desc&limit=60"
        )
        try:
            raw = self.http_getter(url, 6.0)
            data = json.loads(raw)
        except Exception:
            return None
        rows: List[Tuple[str, float]] = []
        for obs in data.get("observations") or []:
            val_str = str(obs.get("value") or "").strip()
            if not val_str or val_str == ".":
                continue
            fval = _safe_float(val_str, None)
            if fval is None:
                continue
            rows.append((str(obs.get("date"))[:10], fval))
        rows.sort(key=lambda r: r[0])
        return rows if len(rows) >= 5 else None

    def _fetch_yahoo_series_recent(self, symbol: str) -> Optional[List[Tuple[str, float]]]:
        """Fetch last 3 months of daily closes from Yahoo Chart API for fast macro fallback."""
        q_sym = urllib.parse.quote(symbol, safe="")
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}?range=3mo&interval=1d"
        raw = ""
        for u in (url, url.replace("query1.finance.yahoo.com", "query2.finance.yahoo.com")):
            try:
                raw = self.http_getter(u, 6.0)
                break
            except Exception:
                continue
        if not raw:
            return None
        try:
            payload = json.loads(raw)
            res = ((payload.get("chart") or {}).get("result") or [None])[0] or {}
            stamps = res.get("timestamp") or []
            closes = (((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or [])
        except Exception:
            return None
        rows: List[Tuple[str, float]] = []
        for ts, px in zip(stamps, closes):
            fval = _safe_float(px, None)
            if fval is None:
                continue
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            rows.append((dt, fval))
        rows.sort(key=lambda r: r[0])
        return rows if len(rows) >= 5 else None

    @staticmethod
    def _build_indicator_dict(
        spec: Dict[str, str],
        rows: List[Tuple[str, float]],
        source_label: str,
    ) -> Dict[str, Any]:
        vals = [r[1] for r in rows]
        latest = float(vals[-1])
        prev_1d = float(vals[-2]) if len(vals) >= 2 else latest
        prev_20d = float(vals[-21]) if len(vals) >= 21 else float(vals[0])
        return {
            "series_id": spec["series_id"],
            "key": spec["key"],
            "label": spec["label"],
            "full_name": spec["full_name"],
            "unit": spec["unit"],
            "latest": round(latest, 3),
            "delta_1d": round(latest - prev_1d, 3),
            "delta_20d": round(latest - prev_20d, 3),
            "as_of_date": rows[-1][0],
            "sparkline": [round(float(v), 3) for v in vals[-24:]],
            "source": source_label,
            "from_cache": False,
        }

    def get_fred_macro_snapshot(
        self,
        force_refresh: bool = False,
        allow_network: bool = True,
    ) -> Dict[str, Any]:
        """Hydrate & analyze the 4-indicator Macro Regime Pack (FRED JSON primary -> Yahoo Macro fallback)."""
        ckey = "macro:fred_pack"
        if not force_refresh:
            cached = self.cache.get(ckey, ttl_seconds=1800.0)
            if cached is not None:
                return dict(cached)

        fred_key = (os.environ.get("FRED_API_KEY") or "").strip()
        fred_key_active = bool(fred_key)
        net_ok = allow_network and not _offline_mode()

        indicators: List[Dict[str, Any]] = []

        if net_ok and fred_key_active:
            def _fetch_fred_ind(spec: Dict[str, str]) -> Optional[Dict[str, Any]]:
                rows = self._fetch_fred_json_recent(spec["series_id"], fred_key)
                if not rows:
                    return None
                return self._build_indicator_dict(spec, rows, "fred_json")

            with ThreadPoolExecutor(max_workers=4) as pool:
                for item in pool.map(_fetch_fred_ind, FRED_MACRO_PACK):
                    if item is not None:
                        indicators.append(item)

        # Fast Yahoo Finance live macro fallback when FRED_API_KEY is unset or unavailable
        if net_ok and not indicators:
            y_targets = {"tnx": "^TNX", "irx": "^IRX", "dxy": "DX-Y.NYB", "vix": "^VIX", "vix3m": "^VIX3M"}
            y_data: Dict[str, List[Tuple[str, float]]] = {}
            with ThreadPoolExecutor(max_workers=5) as pool:
                futs = {k: pool.submit(self._fetch_yahoo_series_recent, sym) for k, sym in y_targets.items()}
                for k, fut in futs.items():
                    r = fut.result()
                    if r:
                        y_data[k] = r

            if "tnx" in y_data and "irx" in y_data:
                irx_map = dict(y_data["irx"])
                spread_rows = [(dt, round(v - irx_map[dt], 4)) for dt, v in y_data["tnx"] if dt in irx_map]
                if len(spread_rows) >= 5:
                    indicators.append(
                        self._build_indicator_dict(
                            {
                                "series_id": "10Y-3M",
                                "key": "yield_curve_10y2y",
                                "label": "10Y-3M Curve",
                                "full_name": "10Y Treasury minus 3M T-Bill Spread",
                                "unit": "%",
                            },
                            spread_rows,
                            "yahoo_macro",
                        )
                    )
            if "tnx" in y_data:
                indicators.append(
                    self._build_indicator_dict(
                        {
                            "series_id": "^TNX",
                            "key": "treasury_10y",
                            "label": "10Y Treasury",
                            "full_name": "10-Year US Treasury Yield (^TNX)",
                            "unit": "%",
                        },
                        y_data["tnx"],
                        "yahoo_macro",
                    )
                )
            if "dxy" in y_data:
                indicators.append(
                    self._build_indicator_dict(
                        {
                            "series_id": "DXY",
                            "key": "usd_broad",
                            "label": "US Dollar (DXY)",
                            "full_name": "US Dollar Index (DX-Y.NYB)",
                            "unit": "idx",
                        },
                        y_data["dxy"],
                        "yahoo_macro",
                    )
                )
            if "vix" in y_data and "vix3m" in y_data:
                v3_map = dict(y_data["vix3m"])
                term_rows = [(dt, round(v3_map[dt] - v, 4)) for dt, v in y_data["vix"] if dt in v3_map]
                if len(term_rows) >= 5:
                    ind = self._build_indicator_dict(
                        {
                            "series_id": "VIX3M-VIX",
                            "key": "vol_term_spread",
                            "label": "VIX Term Slope",
                            "full_name": "3M VIX minus Spot VIX Term Structure",
                            "unit": "pts",
                        },
                        term_rows,
                        "yahoo_macro",
                    )
                    ind["status"] = "Contango" if ind["latest"] > 0 else "Backwardation"
                    ind["tone"] = "positive" if ind["latest"] > 0 else "negative"
                    indicators.append(ind)

        by_key = {ind["key"]: ind for ind in indicators}

        # Classify individual macro pillars + composite stress score (0 = calm, 100 = crisis)
        stress = 28.0
        signals: List[str] = []

        yc = by_key.get("yield_curve_10y2y")
        if yc is not None:
            v = yc["latest"]
            if v < 0.0:
                yc["status"] = "Inverted"
                yc["tone"] = "negative"
                stress += 28.0
                signals.append(f"Yield curve inverted ({v:+.2f}%)")
            elif v < 0.25:
                yc["status"] = "Flat"
                yc["tone"] = "neutral"
                stress += 12.0
                signals.append(f"Yield curve flat ({v:+.2f}%)")
            else:
                yc["status"] = "Normal"
                yc["tone"] = "positive"
                stress -= 6.0
                signals.append(f"Yield curve positive ({v:+.2f}%)")

        hy = by_key.get("hy_credit_oas")
        if hy is not None:
            v = hy["latest"]
            if v >= 5.5:
                hy["status"] = "Stressed"
                hy["tone"] = "negative"
                stress += 32.0
                signals.append(f"High-yield credit spreads stressed ({v:.2f}%)")
            elif v >= 4.2:
                hy["status"] = "Widening"
                hy["tone"] = "neutral"
                stress += 14.0
                signals.append(f"HY credit spreads widening ({v:.2f}%)")
            else:
                hy["status"] = "Contained"
                hy["tone"] = "positive"
                stress -= 8.0
                signals.append(f"HY credit spreads tight/contained ({v:.2f}%)")

        t10 = by_key.get("treasury_10y")
        if t10 is not None:
            v = t10["latest"]
            d20 = t10["delta_20d"]
            if d20 >= 0.35:
                t10["status"] = "Surging"
                t10["tone"] = "negative"
                stress += 12.0
            elif d20 <= -0.35:
                t10["status"] = "Easing"
                t10["tone"] = "positive"
                stress -= 4.0
            else:
                t10["status"] = "Stable"
                t10["tone"] = "neutral"

        usd = by_key.get("usd_broad")
        if usd is not None:
            pct_20 = (usd["delta_20d"] / max(usd["latest"] - usd["delta_20d"], 1e-6)) * 100.0
            if pct_20 >= 2.0:
                usd["status"] = "Strengthening"
                usd["tone"] = "neutral"
                stress += 8.0
            elif pct_20 <= -2.0:
                usd["status"] = "Softening"
                usd["tone"] = "positive"
                stress -= 4.0
            else:
                usd["status"] = "Balanced"
                usd["tone"] = "neutral"

        stress_score = int(round(max(0.0, min(100.0, stress))))
        if not indicators:
            backdrop = "Unavailable (Offline)"
            backdrop_tone = "neutral"
        elif stress_score >= 65:
            backdrop = "Credit / Curve Stress"
            backdrop_tone = "negative"
        elif stress_score >= 42:
            backdrop = "Tightening / Watchful"
            backdrop_tone = "neutral"
        else:
            backdrop = "Supportive Macro"
            backdrop_tone = "positive"

        payload = {
            "available": len(indicators) > 0,
            "fred_api_connected": fred_key_active,
            "backdrop": backdrop,
            "backdrop_tone": backdrop_tone,
            "stress_score": stress_score,
            "signals": signals,
            "indicators": indicators,
            "as_of_ts": time.time(),
        }
        if indicators:
            self.cache.set(ckey, payload, ttl_seconds=1800.0)
        return payload

    # ------------------------------------------------------------------
    # 4. Real Corporate Dividend & Split Auto-Sync (Phase 13 Ledger)
    # ------------------------------------------------------------------
    def sync_portfolio_dividends(
        self,
        portfolio_manager: Any,
        portfolio_id: int,
        workspace_id: str = "default",
        dataset_meta_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        allow_network: bool = True,
        lookback_days: int = 365,
    ) -> Dict[str, Any]:
        """Fetch real corporate dividends & splits for portfolio holdings and idempotently log DIVIDEND entries."""
        pf = portfolio_manager.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        positions = pf.get("positions") or []
        existing_txns = portfolio_manager.list_transactions(portfolio_id, workspace_id=workspace_id, limit=1000)

        existing_tags = set()
        earliest_trade_date: Optional[str] = None
        for t in existing_txns:
            note = str(t.get("note") or "")
            m = re.search(r"\[AUTO-DIV:([A-Z0-9._^-]+):(\d{4}-\d{2}-\d{2})\]", note)
            if m:
                existing_tags.add((m.group(1), m.group(2)))
            td = str(t.get("trade_date") or "")[:10]
            if len(td) == 10 and (earliest_trade_date is None or td < earliest_trade_date):
                earliest_trade_date = td

        default_cutoff = (datetime.now(timezone.utc).date() - timedelta(days=max(30, min(lookback_days, 1825)))).strftime("%Y-%m-%d")
        cutoff_date = min(default_cutoff, earliest_trade_date) if earliest_trade_date else default_cutoff

        net_ok = allow_network and not _offline_mode()
        synced_events: List[Dict[str, Any]] = []
        splits_detected: List[Dict[str, Any]] = []
        skipped_duplicates = 0
        total_cash = 0.0

        for pos in positions:
            shares = _safe_float(pos.get("shares"), 0.0) or 0.0
            if shares <= 0:
                continue
            ds_id = str(pos.get("dataset_id") or "")
            sym = self._resolve_position_symbol(ds_id, dataset_meta_lookup)
            if not sym or sym.startswith("^") or _is_crypto_symbol(sym):
                continue
            if not net_ok:
                continue

            actions = fetch_yahoo_corporate_actions(
                sym,
                range_str="2y",
                http_getter=self.http_getter,
            )
            for sp in actions.get("splits") or []:
                if sp["date"] >= cutoff_date:
                    splits_detected.append({"symbol": sym, "dataset_id": ds_id, **sp})

            for div in actions.get("dividends") or []:
                d_date = div["date"]
                if d_date < cutoff_date:
                    continue
                if (sym, d_date) in existing_tags:
                    skipped_duplicates += 1
                    continue
                per_share = _safe_float(div.get("amount"), 0.0) or 0.0
                cash_amt = round(shares * per_share, 2)
                if cash_amt < 0.01:
                    continue
                note = f"Auto-synced dividend ({sym} ${per_share:.4f}/sh) [AUTO-DIV:{sym}:{d_date}]"
                rec = portfolio_manager.add_transaction(
                    portfolio_id=portfolio_id,
                    side="DIVIDEND",
                    trade_date=d_date,
                    amount=cash_amt,
                    dataset_id=ds_id,
                    shares=shares,
                    price=per_share,
                    note=note,
                    apply_to_cash=False,
                    workspace_id=workspace_id,
                )
                existing_tags.add((sym, d_date))
                total_cash += cash_amt
                synced_events.append({
                    "id": rec["id"],
                    "symbol": sym,
                    "dataset_id": ds_id,
                    "date": d_date,
                    "per_share": round(per_share, 4),
                    "shares": round(shares, 4),
                    "amount": cash_amt,
                })

        return {
            "portfolio_id": int(portfolio_id),
            "synced_count": len(synced_events),
            "skipped_duplicates": skipped_duplicates,
            "total_dividend_cash": round(total_cash, 2),
            "cutoff_date": cutoff_date,
            "events": synced_events,
            "splits_detected": splits_detected,
        }

    @staticmethod
    def _resolve_position_symbol(
        dataset_id: str,
        dataset_meta_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> str:
        low = (dataset_id or "").strip().lower()
        if low in DATASET_TO_SYMBOL_MAP:
            return DATASET_TO_SYMBOL_MAP[low]
        if dataset_meta_lookup is not None:
            meta = dataset_meta_lookup(dataset_id)
            if meta:
                name = str(meta.get("name") or "")
                m = re.search(r"\(([A-Z0-9._^-]{1,12})\)", name)
                if m:
                    return m.group(1)
        clean = re.sub(r"_live$", "", low).upper()
        return clean.replace("_", "-") if clean else ""
