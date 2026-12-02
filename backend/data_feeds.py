"""
data_feeds.py
-------------

Live public market & macro data connector (Yahoo Finance primary + FRED + Stooq
fallbacks) with:
  - Instant live ticker autocomplete search (Yahoo Finance search + curated catalog)
  - Smart symbol/macro alias resolution (VIXCLS -> ^VIX, BTC -> BTC-USD, etc.)
  - Local disk caching with TTL freshness control & SQLite persistence
  - Holiday/null cleaning and deterministic offline companion series
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from model import parse_price_csv_text


FRED_KNOWN_SERIES: Dict[str, str] = {
    "SP500": "S&P 500 (FRED)",
    "VIXCLS": "CBOE VIX Index (FRED)",
    "T10Y2Y": "10Y-2Y Treasury Spread (FRED)",
    "BAMLH0A0HYM2": "US High-Yield OAS Spread (FRED)",
    "DGS10": "10Y Treasury Yield (FRED)",
    "DTWEXBGS": "Broad US Dollar Index (FRED)",
}

# Friendly aliases -> canonical Yahoo Finance symbols
YAHOO_ALIASES: Dict[str, str] = {
    "SP500": "^GSPC",
    "SPX": "^GSPC",
    "VIX": "^VIX",
    "VIXCLS": "^VIX",
    "DGS10": "^TNX",
    "TNX": "^TNX",
    "DXY": "DX-Y.NYB",
    "DTWEXBGS": "DX-Y.NYB",
    "NASDAQ": "^IXIC",
    "NDX": "^NDX",
    "DOW": "^DJI",
    "DJI": "^DJI",
    "RUT": "^RUT",
    "BTC": "BTC-USD",
    "BITCOIN": "BTC-USD",
    "ETH": "ETH-USD",
    "ETHEREUM": "ETH-USD",
    "SOL": "SOL-USD",
    "GOLD": "GLD",
    "SILVER": "SLV",
    "OIL": "USO",
    "CRUDE": "USO",
    "BONDS": "TLT",
    "TREASURY": "TLT",
}

# Curated quick-pick universe for instant zero-latency dropdown & offline search
CURATED_TICKERS: List[Dict[str, str]] = [
    # Equities
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "AAPL", "name": "Apple Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "AMZN", "name": "Amazon.com, Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "META", "name": "Meta Platforms, Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "TSLA", "name": "Tesla, Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "AMD", "name": "Advanced Micro Devices", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "JPM", "name": "JPMorgan Chase & Co.", "type": "EQUITY", "exchange": "NYQ", "group": "Popular Equities"},
    {"symbol": "BRK-B", "name": "Berkshire Hathaway Inc.", "type": "EQUITY", "exchange": "NYQ", "group": "Popular Equities"},
    {"symbol": "PLTR", "name": "Palantir Technologies", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    {"symbol": "AVGO", "name": "Broadcom Inc.", "type": "EQUITY", "exchange": "NMS", "group": "Popular Equities"},
    # ETFs & Macro
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "QQQ", "name": "Invesco QQQ Trust (Nasdaq-100)", "type": "ETF", "exchange": "NMS", "group": "ETFs & Macro"},
    {"symbol": "IWM", "name": "iShares Russell 2000 ETF", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "DIA", "name": "SPDR Dow Jones Industrial ETF", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "TLT", "name": "iShares 20+ Year Treasury Bond ETF", "type": "ETF", "exchange": "NMS", "group": "ETFs & Macro"},
    {"symbol": "IEF", "name": "iShares 7-10 Year Treasury Bond ETF", "type": "ETF", "exchange": "NMS", "group": "ETFs & Macro"},
    {"symbol": "HYG", "name": "iShares High Yield Corporate Bond", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "GLD", "name": "SPDR Gold Shares", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "SLV", "name": "iShares Silver Trust", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "USO", "name": "United States Oil Fund", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "XLF", "name": "Financial Select Sector SPDR", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "XLE", "name": "Energy Select Sector SPDR", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "XLK", "name": "Technology Select Sector SPDR", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "SMH", "name": "VanEck Semiconductor ETF", "type": "ETF", "exchange": "NMS", "group": "ETFs & Macro"},
    {"symbol": "EEM", "name": "iShares MSCI Emerging Markets ETF", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "VTI", "name": "Vanguard Total Stock Market ETF", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    {"symbol": "SCHD", "name": "Schwab US Dividend Equity ETF", "type": "ETF", "exchange": "PCX", "group": "ETFs & Macro"},
    # Crypto & Vol Indices
    {"symbol": "BTC-USD", "name": "Bitcoin USD", "type": "CRYPTO", "exchange": "CCC", "group": "Crypto & Vol"},
    {"symbol": "ETH-USD", "name": "Ethereum USD", "type": "CRYPTO", "exchange": "CCC", "group": "Crypto & Vol"},
    {"symbol": "SOL-USD", "name": "Solana USD", "type": "CRYPTO", "exchange": "CCC", "group": "Crypto & Vol"},
    {"symbol": "^VIX", "name": "CBOE Volatility Index (VIX)", "type": "INDEX", "exchange": "WCB", "group": "Crypto & Vol"},
    {"symbol": "^GSPC", "name": "S&P 500 Index (Live)", "type": "INDEX", "exchange": "SNP", "group": "Crypto & Vol"},
    {"symbol": "^TNX", "name": "CBOE 10-Year Treasury Yield", "type": "INDEX", "exchange": "NYB", "group": "Crypto & Vol"},
    {"symbol": "DX-Y.NYB", "name": "US Dollar Index (DXY)", "type": "INDEX", "exchange": "NYB", "group": "Crypto & Vol"},
]


class DataFeedError(Exception):
    """Raised when an external data fetch or parse fails."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def _default_http_get(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json,text/csv,text/plain,*/*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise DataFeedError(f"Upstream HTTP {exc.code} for {url}", status_code=503) from exc
    except urllib.error.URLError as exc:
        raise DataFeedError(f"Network unavailable fetching {url}: {exc.reason}", status_code=503) from exc
    except TimeoutError as exc:
        raise DataFeedError(f"Upstream request timed out for {url}", status_code=503) from exc


def sanitize_symbol(symbol: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._^=-]+", "", (symbol or "").strip()).upper()
    if not clean:
        raise ValueError("Ticker/series symbol cannot be empty.")
    return clean


def resolve_yahoo_symbol(symbol: str) -> str:
    sym = sanitize_symbol(symbol)
    return YAHOO_ALIASES.get(sym, sym)


def _alpaca_credentials() -> Optional[Tuple[str, str]]:
    """Return (api_key, secret_key) if Alpaca credentials are configured in env."""
    key = (
        os.environ.get("ALPACA_API_KEY")
        or os.environ.get("ALPACA_API_KEY_ID")
        or os.environ.get("APCA_API_KEY_ID")
        or os.environ.get("ALPACA_KEY")
        or ""
    ).strip()
    secret = (
        os.environ.get("ALPACA_SECRET_KEY")
        or os.environ.get("ALPACA_API_SECRET_KEY")
        or os.environ.get("APCA_API_SECRET_KEY")
        or os.environ.get("ALPACA_SECRET")
        or ""
    ).strip()
    if key and secret:
        return key, secret
    return None


def _alpaca_data_feed() -> str:
    feed = (os.environ.get("ALPACA_DATA_FEED") or "iex").strip().lower()
    return feed if feed in ("iex", "sip", "otc") else "iex"


def _alpaca_end_delay_minutes() -> int:
    raw = (os.environ.get("ALPACA_END_DELAY_MINUTES") or "").strip()
    if not raw:
        return 0
    try:
        return max(0, min(int(float(raw)), 1440))
    except ValueError:
        return 0


def _is_us_equity_symbol(sym: str) -> bool:
    """True for standard US stock/ETF tickers supported by Alpaca Stock Bars API."""
    s = (sym or "").strip().upper()
    return bool(s) and not s.startswith("^") and "-USD" not in s and "=" not in s and "." not in s and s not in FRED_KNOWN_SERIES


def _parse_alpaca_bars_json(raw_text: str, symbol: str) -> pd.DataFrame:
    """Parse Alpaca v2 /stocks/{symbol}/bars JSON into clean (observation_date, value) DataFrame."""
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DataFeedError(f"Invalid JSON returned from Alpaca for '{symbol}'.", status_code=503) from exc

    bars = payload.get("bars") or []
    if not isinstance(bars, list) or len(bars) < 20:
        raise DataFeedError(f"Insufficient Alpaca bar history ({len(bars) if isinstance(bars, list) else 0} rows) for '{symbol}'.", status_code=400)

    rows: List[Tuple[str, float]] = []
    for bar in bars:
        ts = str(bar.get("t") or "")
        px = bar.get("c")
        if len(ts) < 10 or px is None:
            continue
        try:
            fpx = float(px)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fpx) or fpx <= 0:
            continue
        rows.append((ts[:10], fpx))

    if len(rows) < 20:
        raise DataFeedError(f"Insufficient valid Alpaca bars ({len(rows)}) for '{symbol}'.", status_code=400)

    df = pd.DataFrame(rows, columns=["observation_date", "value"])
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    df = df.drop_duplicates(subset=["observation_date"], keep="last").sort_values("observation_date").reset_index(drop=True)
    return df


def _alpaca_http_get(url: str, key: str, secret: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
            "User-Agent": "RegimeQuantTerminal/9.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise DataFeedError(f"Alpaca HTTP {exc.code} for {url}", status_code=503) from exc
    except urllib.error.URLError as exc:
        raise DataFeedError(f"Alpaca network error: {exc.reason}", status_code=503) from exc
    except TimeoutError as exc:
        raise DataFeedError("Alpaca request timed out.", status_code=503) from exc


def get_provider_status() -> Dict[str, Any]:
    """Report active market data & broker providers configured in this environment."""
    alpaca_creds = _alpaca_credentials()
    alpaca_live_paper = str(os.environ.get("ALPACA_PAPER_LIVE", "")).lower() in ("1", "true", "yes")
    fred_key = bool((os.environ.get("FRED_API_KEY") or "").strip())
    finnhub_key = bool((os.environ.get("FINNHUB_API_KEY") or "").strip())
    groq_key = bool((os.environ.get("GROQ_API_KEY") or "").strip())
    return {
        "alpaca_data": "connected" if alpaca_creds else "standby_add_keys",
        "alpaca_feed": _alpaca_data_feed(),
        "alpaca_paper_broker": "live_paper" if (alpaca_creds and alpaca_live_paper) else "simulated_local",
        "yahoo_finance": "active_primary",
        "fred_api": "connected" if fred_key else "fallback_csv",
        "finnhub_api": "connected" if finnhub_key else "standby_optional",
        "coinbase_crypto": "active_free",
        "groq_ai": "connected" if groq_key else "standby_optional",
        "recommended_env_vars": [
            "ALPACA_API_KEY_ID",
            "ALPACA_API_SECRET_KEY",
            "ALPACA_PAPER_LIVE",
            "FRED_API_KEY",
            "FINNHUB_API_KEY",
        ],
    }


def resolve_feed_url(symbol: str, source: str = "auto") -> Tuple[str, str]:
    """Return (resolved_source, download_url) for a ticker or macro series."""
    sym = sanitize_symbol(symbol)
    src = (source or "auto").strip().lower()

    if src == "auto":
        src = "alpaca" if (_alpaca_credentials() and _is_us_equity_symbol(sym)) else "yahoo"

    if src == "alpaca":
        start_dt = datetime.fromtimestamp(time.time() - 10 * 365.25 * 86400, tz=timezone.utc).strftime("%Y-%m-%d")
        feed = _alpaca_data_feed()
        delay_min = _alpaca_end_delay_minutes()
        end_param = ""
        if delay_min > 0 and feed == "sip":
            end_iso = datetime.fromtimestamp(time.time() - delay_min * 60, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            end_param = f"&end={end_iso}"
        q_sym = urllib.parse.quote(sym, safe="")
        return (
            "alpaca",
            f"https://data.alpaca.markets/v2/stocks/{q_sym}/bars?timeframe=1Day&start={start_dt}{end_param}&limit=5000&adjustment=all&feed={feed}",
        )
    if src == "yahoo":
        y_sym = resolve_yahoo_symbol(sym)
        q_sym = urllib.parse.quote(y_sym, safe="")
        return "yahoo", f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}?range=10y&interval=1d"
    if src == "fred":
        fred_key = (os.environ.get("FRED_API_KEY") or "").strip()
        if fred_key:
            return "fred", f"https://api.stlouisfed.org/fred/series/observations?series_id={sym}&api_key={fred_key}&file_type=json"
        return "fred", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sym}"
    if src == "stooq":
        stooq_sym = sym.lower()
        if stooq_sym.startswith("^"):
            stooq_sym = stooq_sym[1:]
        elif "." not in stooq_sym and "-" not in stooq_sym:
            stooq_sym = f"{stooq_sym}.us"
        elif stooq_sym.endswith("-usd"):
            stooq_sym = stooq_sym.replace("-usd", ".v")
        return "stooq", f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"

    raise ValueError(f"Unsupported data source '{source}'. Use 'auto', 'alpaca', 'yahoo', 'fred', or 'stooq'.")


def _parse_yahoo_chart_json(raw_text: str, fallback_symbol: str) -> Tuple[pd.DataFrame, str]:
    """Parse Yahoo Finance v8 chart JSON into a clean (observation_date, value) DataFrame."""
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DataFeedError(f"Invalid JSON returned from Yahoo Finance for '{fallback_symbol}'.", status_code=503) from exc

    chart = payload.get("chart") or {}
    if chart.get("error"):
        err_desc = chart["error"].get("description") or str(chart["error"])
        raise DataFeedError(f"Yahoo Finance rejected '{fallback_symbol}': {err_desc}", status_code=400)

    results = chart.get("result") or []
    if not results:
        raise DataFeedError(f"No historical price data found for '{fallback_symbol}'.", status_code=400)

    res = results[0]
    meta = res.get("meta") or {}
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    adj_list = (indicators.get("adjclose") or [{}])[0].get("adjclose")
    close_list = (indicators.get("quote") or [{}])[0].get("close")

    # Prefer adjusted close when mostly populated; otherwise regular close
    vals = adj_list if (isinstance(adj_list, list) and sum(1 for v in adj_list if v is not None) >= 20) else close_list
    if not timestamps or not vals:
        raise DataFeedError(f"No daily close prices available for '{fallback_symbol}'.", status_code=400)

    rows: List[Tuple[str, float]] = []
    for ts, px in zip(timestamps, vals):
        if ts is None or px is None:
            continue
        try:
            fpx = float(px)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fpx) or fpx <= 0:
            continue
        dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append((dt_str, fpx))

    if len(rows) < 20:
        raise DataFeedError(f"Insufficient trading history ({len(rows)} rows) for '{fallback_symbol}'.", status_code=400)

    df = pd.DataFrame(rows, columns=["observation_date", "value"])
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    df = df.drop_duplicates(subset=["observation_date"], keep="last").sort_values("observation_date").reset_index(drop=True)

    short_name = str(meta.get("shortName") or meta.get("longName") or "").strip()
    sym_out = str(meta.get("symbol") or fallback_symbol).upper()
    display_name = f"{short_name} ({sym_out})" if short_name and sym_out not in short_name.upper() else (short_name or sym_out)
    return df, display_name


class MarketDataFeedManager:
    """Manages live ticker search & cached downloads of external market/macro series."""

    def __init__(
        self,
        cache_dir: str,
        ttl_seconds: int = 43200,
        http_getter: Optional[Callable[[str, float], str]] = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.ttl_seconds = ttl_seconds
        self.http_getter = http_getter or _default_http_get
        self._search_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_paths(self, slug: str) -> Tuple[str, str]:
        return (
            os.path.join(self.cache_dir, f"{slug}.csv"),
            os.path.join(self.cache_dir, f"{slug}.meta.json"),
        )

    def search_tickers(
        self,
        query: str = "",
        loaded_symbols: Optional[set[str]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Instant ticker autocomplete via Yahoo Finance search + curated catalog fallback."""
        q = (query or "").strip()
        loaded_upper = {s.upper() for s in (loaded_symbols or set())}

        def annotate(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            seen = set()
            for item in items:
                sym = str(item.get("symbol") or "").upper().strip()
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                slug = re.sub(r"[^a-z0-9]+", "_", sym.lower()).strip("_")
                out.append(
                    {
                        "symbol": sym,
                        "name": str(item.get("name") or sym),
                        "type": str(item.get("type") or "EQUITY").upper(),
                        "exchange": str(item.get("exchange") or ""),
                        "group": str(item.get("group") or "Market Match"),
                        "loaded": sym in loaded_upper or slug.upper() in loaded_upper,
                    }
                )
                if len(out) >= limit:
                    break
            return out

        # Empty query -> return curated quick picks immediately
        if not q:
            return annotate(CURATED_TICKERS[:limit])

        ql = q.lower()
        # Local curated matches first (instant zero-latency)
        local_matches = [
            item
            for item in CURATED_TICKERS
            if ql in item["symbol"].lower() or ql in item["name"].lower() or ql in item["group"].lower()
        ]
        # Rank exact symbol prefix matches first
        local_matches.sort(
            key=lambda x: (
                0 if x["symbol"].lower() == ql else 1 if x["symbol"].lower().startswith(ql) else 2,
                len(x["symbol"]),
            )
        )

        # Check short-lived search cache (5 min TTL)
        now = time.time()
        cached = self._search_cache.get(ql)
        live_matches: List[Dict[str, Any]] = []
        if cached and (now - cached[0]) < 300:
            live_matches = cached[1]
        else:
            try:
                enc = urllib.parse.quote(q)
                url = f"https://query2.finance.yahoo.com/v1/finance/search?q={enc}&quotesCount={max(8, limit)}&newsCount=0"
                raw = self.http_getter(url, 3.5)
                data = json.loads(raw)
                for qt in data.get("quotes") or []:
                    sym = str(qt.get("symbol") or "").strip().upper()
                    qtype = str(qt.get("quoteType") or "").upper()
                    if not sym or qtype in ("OPTION", "NONE", ""):
                        continue
                    name = str(qt.get("shortname") or qt.get("longname") or sym).strip()
                    live_matches.append(
                        {
                            "symbol": sym,
                            "name": name,
                            "type": "CRYPTO" if qtype == "CRYPTOCURRENCY" else qtype,
                            "exchange": str(qt.get("exchange") or qt.get("exchDisp") or ""),
                            "group": "Live Search",
                        }
                    )
                self._search_cache[ql] = (now, live_matches)
            except Exception:
                live_matches = []

        # Combine: exact/prefix local matches + live Yahoo results + remaining local matches
        combined: List[Dict[str, Any]] = []
        exact_local = [x for x in local_matches if x["symbol"].lower() == ql]
        combined.extend(exact_local)
        combined.extend(live_matches)
        combined.extend(local_matches)

        # If user typed a plausible raw ticker not in results, offer direct fetch option
        clean_raw = re.sub(r"[^A-Za-z0-9._^-]+", "", q).upper()
        if clean_raw and not any(x["symbol"] == clean_raw for x in combined):
            combined.append(
                {
                    "symbol": clean_raw,
                    "name": f"Fetch symbol '{clean_raw}' directly",
                    "type": "TICKER",
                    "exchange": "LIVE",
                    "group": "Direct Lookup",
                }
            )
        return annotate(combined)

    def _download_single(self, sym: str, source: str) -> Tuple[pd.DataFrame, str, str, str]:
        """Attempt download from a specific provider. Returns (df, display_name, provider, url)."""
        resolved_source, url = resolve_feed_url(sym, source=source)

        if resolved_source == "alpaca":
            creds = _alpaca_credentials()
            if not creds:
                raise DataFeedError("Alpaca API credentials are not configured.", status_code=503)
            try:
                raw = (
                    self.http_getter(url, 10.0)
                    if self.http_getter is not _default_http_get
                    else _alpaca_http_get(url, creds[0], creds[1], timeout=10.0)
                )
            except DataFeedError:
                # If SIP entitlement returns 403/422, transparently fall back to free real-time IEX feed
                if "feed=sip" in url:
                    iex_url = re.sub(r"&end=[^&]+", "", url).replace("feed=sip", "feed=iex")
                    raw = (
                        self.http_getter(iex_url, 10.0)
                        if self.http_getter is not _default_http_get
                        else _alpaca_http_get(iex_url, creds[0], creds[1], timeout=10.0)
                    )
                    url = iex_url
                else:
                    raise
            df = _parse_alpaca_bars_json(raw, sym)
            known = next((c["name"] for c in CURATED_TICKERS if c["symbol"] == sym), "")
            display_name = f"{known} ({sym})" if known and sym not in known.upper() else (known or f"{sym} (Alpaca)")
            return df, display_name, "alpaca", url

        if resolved_source == "yahoo":
            # Try query1 then query2 host for resilience
            urls_to_try = [url, url.replace("query1.finance.yahoo.com", "query2.finance.yahoo.com")]
            last_exc: Optional[Exception] = None
            for u in urls_to_try:
                try:
                    raw = self.http_getter(u, 10.0)
                    df, display_name = _parse_yahoo_chart_json(raw, sym)
                    return df, display_name, "yahoo", u
                except DataFeedError as exc:
                    last_exc = exc
                    if exc.status_code == 400:
                        raise
            raise last_exc or DataFeedError(f"Yahoo Finance unavailable for '{sym}'.", status_code=503)

        # FRED JSON API when FRED_API_KEY is configured
        if resolved_source == "fred" and "file_type=json" in url:
            raw = self.http_getter(url, 10.0)
            data = json.loads(raw)
            rows = []
            for obs in data.get("observations") or []:
                val_str = str(obs.get("value") or "").strip()
                if not val_str or val_str == ".":
                    continue
                try:
                    fval = float(val_str)
                except ValueError:
                    continue
                if np.isfinite(fval):
                    rows.append((str(obs.get("date"))[:10], fval))
            if len(rows) < 20:
                raise DataFeedError(f"Insufficient FRED observations for '{sym}'.", status_code=400)
            df = pd.DataFrame(rows, columns=["observation_date", "value"])
            df["observation_date"] = pd.to_datetime(df["observation_date"])
            df = df.drop_duplicates(subset=["observation_date"], keep="last").sort_values("observation_date").reset_index(drop=True)
            return df, FRED_KNOWN_SERIES.get(sym, f"{sym} (FRED)"), "fred", url

        # CSV providers: FRED CSV or Stooq
        csv_text = self.http_getter(url, 10.0)
        head = (csv_text or "")[:160].lower()
        if (
            not csv_text
            or len(csv_text.strip()) < 30
            or "no data" in head
            or "<html" in head
            or "<!doctype" in head
        ):
            raise DataFeedError(
                f"No valid CSV price data returned for '{sym}' from {resolved_source}.",
                status_code=503 if "<html" in head or "<!doctype" in head else 400,
            )

        try:
            df = parse_price_csv_text(csv_text, source_label=sym)
        except ValueError as exc:
            raise DataFeedError(str(exc), status_code=400) from exc

        display_name = FRED_KNOWN_SERIES.get(sym, f"{sym} ({resolved_source.upper()})")
        return df, display_name, resolved_source, url

    def fetch_series(
        self,
        symbol: str,
        source: str = "auto",
        force_refresh: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        raw_input = (symbol or "").strip()
        if not raw_input:
            raise ValueError("Ticker/series symbol cannot be empty.")

        # If user typed a company name with spaces (e.g. "Apple Inc" or "nvidia"), resolve via search
        src_clean = (source or "auto").strip().lower()
        if " " in raw_input and src_clean == "auto":
            matches = self.search_tickers(raw_input, limit=3)
            if matches and matches[0]["type"] != "TICKER":
                raw_input = matches[0]["symbol"]

        sym = sanitize_symbol(raw_input)
        canonical_sym = resolve_yahoo_symbol(sym) if src_clean in ("auto", "yahoo") else sym
        slug = re.sub(r"[^a-z0-9]+", "_", canonical_sym.lower()).strip("_") or "series"
        csv_path, meta_path = self._cache_paths(slug)

        now = time.time()
        if not force_refresh and os.path.isfile(csv_path) and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                age = now - float(meta.get("fetched_at", 0.0))
                if age <= self.ttl_seconds:
                    with open(csv_path, "r", encoding="utf-8") as fh:
                        df = parse_price_csv_text(fh.read(), source_label=canonical_sym)
                    meta["from_cache"] = True
                    meta["cache_age_sec"] = round(age, 1)
                    return df, meta
            except Exception:
                pass

        # Provider waterfall: auto uses Alpaca first for US equities when configured -> Yahoo -> FRED -> Stooq
        if src_clean == "auto":
            providers = []
            if _alpaca_credentials() and _is_us_equity_symbol(sym):
                providers.append("alpaca")
            providers.append("yahoo")
            if sym in FRED_KNOWN_SERIES:
                providers.append("fred")
            providers.append("stooq")
        else:
            providers = [src_clean]

        df: Optional[pd.DataFrame] = None
        display_name = sym
        resolved_source = providers[0]
        resolved_url = ""
        last_err: Optional[DataFeedError] = None

        for prov in providers:
            try:
                df, display_name, resolved_source, resolved_url = self._download_single(sym, prov)
                break
            except DataFeedError as exc:
                last_err = exc
                continue

        # If direct symbol failed on auto, try one live search resolution (e.g. "apple" -> "AAPL")
        if df is None and src_clean == "auto":
            matches = self.search_tickers(raw_input, limit=3)
            alt_sym = next(
                (m["symbol"] for m in matches if m["symbol"] != canonical_sym and m["type"] != "TICKER"),
                None,
            )
            if alt_sym:
                try:
                    df, display_name, resolved_source, resolved_url = self._download_single(alt_sym, "yahoo")
                    canonical_sym = alt_sym
                    slug = re.sub(r"[^a-z0-9]+", "_", canonical_sym.lower()).strip("_") or slug
                    csv_path, meta_path = self._cache_paths(slug)
                except DataFeedError as exc:
                    last_err = exc

        if df is None:
            raise last_err or DataFeedError(f"Could not fetch historical prices for '{sym}'.", status_code=503)

        # Save normalized 2-column CSV to local cache
        out_df = df.copy()
        out_df["observation_date"] = out_df["observation_date"].dt.strftime("%Y-%m-%d")
        out_df.to_csv(csv_path, index=False)

        meta = {
            "id": slug,
            "symbol": canonical_sym,
            "name": display_name,
            "source": resolved_source,
            "url": resolved_url,
            "fetched_at": now,
            "from_cache": False,
            "cache_age_sec": 0.0,
            "rows": len(df),
            "min_date": df["observation_date"].iloc[0].strftime("%Y-%m-%d"),
            "max_date": df["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
            "latest_close": round(float(df["value"].iloc[-1]), 2),
        }
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        return df, meta


def build_offline_companion_datasets(sp500_df: pd.DataFrame) -> Dict[str, Tuple[pd.DataFrame, str]]:
    """Build deterministic macro/cross-asset companion series aligned with SP500 dates.

    Ensures Cross-Market Correlation, Lead-Lag, Multi-Asset Portfolio, and Macro
    Stress Transitions work seamlessly out of the box even when completely offline.
    """
    dates = sp500_df["observation_date"].reset_index(drop=True)
    sp_ret = sp500_df["value"].pct_change().fillna(0.0).to_numpy(dtype=float)
    n = len(sp_ret)
    rng = np.random.default_rng(20260515)

    # 1. VIX Proxy: tracks 20D realized vol + asymmetric jump on equity drawdowns
    roll_vol = (
        pd.Series(sp_ret).rolling(20, min_periods=5).std().bfill().to_numpy(dtype=float)
        * np.sqrt(252.0)
        * 100.0
    )
    vix = np.empty(n, dtype=float)
    vix[0] = max(12.0, roll_vol[0])
    for t in range(1, n):
        shock = max(0.0, -sp_ret[t] * 180.0)
        target = max(10.5, 0.85 * roll_vol[t] + 3.2 + shock)
        vix[t] = np.clip(0.84 * vix[t - 1] + 0.16 * target + rng.normal(0.0, 0.45), 9.5, 85.0)

    # 2. US Long Treasuries Proxy (TLT): flight-to-safety negative beta in stress, mild rate drift
    tlt_ret = np.empty(n, dtype=float)
    for t in range(n):
        stress_beta = -0.35 if vix[t] > 24.0 else -0.10
        tlt_ret[t] = 0.00008 + stress_beta * sp_ret[t] + rng.normal(0.0, 0.0075)
    tlt_price = 120.0 * np.cumprod(1.0 + tlt_ret)

    # 3. Gold Proxy (GLD): low equity beta, crisis hedge & inflation drift
    gld_ret = np.empty(n, dtype=float)
    for t in range(n):
        beta = 0.04 if vix[t] < 25.0 else -0.08
        gld_ret[t] = 0.00028 + beta * sp_ret[t] + rng.normal(0.0, 0.0085)
    gld_price = 125.0 * np.cumprod(1.0 + gld_ret)

    # 4. Tech / Growth Proxy (QQQ): higher equity beta + idiosyncratic growth drift
    qqq_ret = 0.00018 + 1.18 * sp_ret + rng.normal(0.0, 0.0055, size=n)
    qqq_price = 110.0 * np.cumprod(1.0 + qqq_ret)

    return {
        "qqq_macro": (
            pd.DataFrame({"observation_date": dates, "value": np.round(qqq_price, 2)}),
            "Nasdaq-100 Proxy (QQQ)",
        ),
        "tlt_macro": (
            pd.DataFrame({"observation_date": dates, "value": np.round(tlt_price, 2)}),
            "20Y Treasury Proxy (TLT)",
        ),
        "gld_macro": (
            pd.DataFrame({"observation_date": dates, "value": np.round(gld_price, 2)}),
            "Gold Bullion Proxy (GLD)",
        ),
        "vix_macro": (
            pd.DataFrame({"observation_date": dates, "value": np.round(vix, 2)}),
            "Implied Vol Index (VIX)",
        ),
    }


def fetch_alpaca_snapshots(
    symbols: List[str],
    http_getter: Optional[Callable[[str, float], str]] = None,
    timeout: float = 8.0,
) -> Dict[str, Dict[str, Any]]:
    """Fetch batch real-time stock/ETF snapshots via Alpaca v2 /stocks/snapshots (1 call for all US tickers)."""
    creds = _alpaca_credentials()
    if not creds:
        return {}
    clean_syms = sorted({sanitize_symbol(s) for s in symbols if _is_us_equity_symbol(s)})
    if not clean_syms:
        return {}

    feed = _alpaca_data_feed()
    joined = urllib.parse.quote(",".join(clean_syms), safe=",")
    url = f"https://data.alpaca.markets/v2/stocks/snapshots?symbols={joined}&feed={feed}"

    def _get(u: str) -> str:
        if http_getter is not None:
            return http_getter(u, timeout)
        return _alpaca_http_get(u, creds[0], creds[1], timeout=timeout)

    raw = ""
    try:
        raw = _get(url)
    except Exception:
        if feed == "sip":
            iex_url = f"https://data.alpaca.markets/v2/stocks/snapshots?symbols={joined}&feed=iex"
            try:
                raw = _get(iex_url)
                feed = "iex"
            except Exception:
                return {}
        else:
            return {}

    try:
        payload = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}

    out: Dict[str, Dict[str, Any]] = {}
    now_ts = time.time()
    for sym, snap in payload.items():
        if not isinstance(snap, dict):
            continue
        trade = snap.get("latestTrade") or {}
        daily = snap.get("dailyBar") or {}
        prev = snap.get("prevDailyBar") or {}
        minute = snap.get("minuteBar") or {}
        px = trade.get("p") or minute.get("c") or daily.get("c") or prev.get("c")
        prev_c = prev.get("c") or daily.get("o") or px
        try:
            fpx = float(px)
            fprev = float(prev_c) if prev_c is not None else fpx
        except (TypeError, ValueError):
            continue
        if not np.isfinite(fpx) or fpx <= 0:
            continue
        if not np.isfinite(fprev) or fprev <= 0:
            fprev = fpx
        chg = fpx - fprev
        chg_pct = (fpx / fprev - 1.0) if fprev > 1e-9 else 0.0
        out[sym.upper()] = {
            "symbol": sym.upper(),
            "price": round(fpx, 4),
            "prev_close": round(fprev, 4),
            "change": round(chg, 4),
            "day_change_pct": round(chg_pct, 6),
            "high": round(float(daily.get("h") or fpx), 4),
            "low": round(float(daily.get("l") or fpx), 4),
            "volume": int(daily.get("v") or 0),
            "source": f"alpaca:{feed}",
            "is_live": True,
            "as_of_ts": now_ts,
        }
    return out


def fetch_yahoo_corporate_actions(
    symbol: str,
    range_str: str = "2y",
    http_getter: Optional[Callable[[str, float], str]] = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Fetch real dividend payouts and stock splits for a symbol via Yahoo Finance Chart events."""
    y_sym = resolve_yahoo_symbol(symbol)
    q_sym = urllib.parse.quote(y_sym, safe="")
    getter = http_getter or _default_http_get
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{q_sym}?range={range_str}&interval=1d&events=div%2Csplit"

    raw = ""
    for candidate in (url, url.replace("query1.finance.yahoo.com", "query2.finance.yahoo.com")):
        try:
            raw = getter(candidate, timeout)
            break
        except Exception:
            continue
    if not raw:
        return {"symbol": y_sym, "dividends": [], "splits": []}

    try:
        payload = json.loads(raw)
        result = ((payload.get("chart") or {}).get("result") or [None])[0] or {}
        events = result.get("events") or {}
    except Exception:
        return {"symbol": y_sym, "dividends": [], "splits": []}

    dividends: List[Dict[str, Any]] = []
    for item in (events.get("dividends") or {}).values():
        try:
            ts = int(item.get("date"))
            amt = float(item.get("amount"))
            if not np.isfinite(amt) or amt <= 0:
                continue
            dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            dividends.append({"date": dt_str, "amount": round(amt, 6)})
        except Exception:
            continue
    dividends.sort(key=lambda r: r["date"])

    splits: List[Dict[str, Any]] = []
    for item in (events.get("splits") or {}).values():
        try:
            ts = int(item.get("date"))
            num = float(item.get("numerator") or 1.0)
            den = float(item.get("denominator") or 1.0)
            if not (np.isfinite(num) and np.isfinite(den)) or den <= 0:
                continue
            dt_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
            splits.append({
                "date": dt_str,
                "numerator": num,
                "denominator": den,
                "ratio": round(num / den, 6),
                "label": str(item.get("splitRatio") or f"{int(num)}:{int(den)}"),
            })
        except Exception:
            continue
    splits.sort(key=lambda r: r["date"])

    return {"symbol": y_sym, "dividends": dividends, "splits": splits}
