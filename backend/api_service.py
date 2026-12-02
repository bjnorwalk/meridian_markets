"""
api_service.py
--------------

Unified service layer for Phases 1–5 of the REGIME Quantitative Markov Terminal.
Manages:
- Built-in S&P 500 + deterministic macro companion series + SQLite-persisted CSVs
- Cached live data feeds (FRED / Stooq)
- LRU-cached Markov & Gaussian HMM chains
- Cross-Market correlation, lead-lag mutual information & macro-conditioned transitions
- Single-asset & Multi-asset walk-forward backtesting, Overfitting Audit & Shock Stress tests
- SQLite experiments & idempotent alert rule evaluation
- Markdown research tear sheets & async background compute job queue
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from auth_workspaces import WorkspaceAuthManager
from briefings_and_shares import BriefingAndShareManager, compose_eod_briefing
from copilot import run_grounded_copilot, stream_grounded_copilot
from cross_market import compute_cross_market_analysis, compute_macro_conditioned_transitions
from data_feeds import (
    DataFeedError,
    MarketDataFeedManager,
    build_offline_companion_datasets,
    get_provider_status,
)
from drift_monitor import compute_drift_diagnostics
from execution_sim import run_microstructure_backtest
from factors import compute_regime_factor_attribution
from hsmm import (
    analyze_hsmm_durations,
    compute_hierarchical_regimes,
    run_bocpd,
    run_copula_msgarch_mc,
)
from investor_insights import (
    compute_portfolio_health,
    parse_brokerage_holdings_csv,
    run_dca_goal_simulation,
    run_portfolio_crash_test,
)
from market_context import COMPANION_FALLBACK_MAP, MarketContextManager, translate_market_weather
from model import (
    MarkovChain,
    build_chain_from_dataframe,
    create_default_chain,
    load_price_csv,
    parse_price_csv_text,
)
from options_lab import compute_vol_surface_analytics, run_tail_hedge_backtest
from paper_trader import PaperTradingEngine
from plugins import PLUGINS
from portfolio_accounting import build_portfolio_accounting_report
from portfolio_backtest import run_portfolio_backtest, run_robustness_audit
from db_adapter import PersistentKVCache, get_database_status, resolve_database_target
from portfolio_manager import PortfolioManager
from realtime_providers import RealtimeMarketHub
from reports import generate_markdown_tear_sheet
from storage import TerminalStorage
from stress_test import run_shock_monte_carlo
from user_auth import UserAuthManager


class DatasetRegistry:
    """Thread-safe dataset registry backed by dual SQLite/PostgreSQL persistence and LRU chain cache."""

    def __init__(self, db_path: Optional[str] = None, cache_dir: Optional[str] = None) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self._lock = threading.RLock()
        self._datasets: Dict[str, Dict[str, Any]] = {}
        self._chain_cache: "OrderedDict[Tuple[Any, ...], MarkovChain]" = OrderedDict()
        self._max_cache = 64

        resolved_db = resolve_database_target(explicit=db_path, default_base_dir=base_dir)
        self.db_target = resolved_db
        data_dir_env = (os.environ.get("DATA_DIR") or "").strip()
        resolved_cache = cache_dir or (
            os.path.join(data_dir_env, "cache") if data_dir_env else os.path.join(base_dir, "data", "cache")
        )
        self.storage = TerminalStorage(resolved_db)
        self.feeds = MarketDataFeedManager(resolved_cache)
        self.shared_kv_cache = PersistentKVCache(resolved_db)
        self.realtime = RealtimeMarketHub(self.feeds)
        self.realtime.cache.attach_persistent_store(self.shared_kv_cache)
        self.paper = PaperTradingEngine(resolved_db)
        self.portfolios = PortfolioManager(resolved_db)
        self.auth = WorkspaceAuthManager(resolved_db)
        self.users = UserAuthManager(resolved_db)
        self.context = MarketContextManager(resolved_db)
        self.briefings = BriefingAndShareManager(resolved_db)

        self._load_default_and_persisted()

    def _load_default_and_persisted(self) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(base_dir, "data", "SP500.csv")
        if os.path.exists(data_path):
            try:
                df = load_price_csv(data_path)
                self._datasets["sp500"] = {
                    "id": "sp500",
                    "name": "S&P 500 Index",
                    "source": "SP500.csv",
                    "data_quality": "offline_baseline",
                    "builtin": True,
                    "companion": False,
                    "df": df,
                    "rows": len(df),
                    "min_date": df["observation_date"].iloc[0].strftime("%Y-%m-%d"),
                    "max_date": df["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
                    "latest_close": round(float(df["value"].iloc[-1]), 2),
                }
                # Load aligned deterministic macro companions as offline fallback (replaced by live feeds at server boot)
                companions = build_offline_companion_datasets(df)
                for cid, (cdf, cname) in companions.items():
                    self._datasets[cid] = {
                        "id": cid,
                        "name": cname,
                        "source": "offline-proxy",
                        "data_quality": "offline_proxy",
                        "builtin": True,
                        "companion": True,
                        "df": cdf,
                        "rows": len(cdf),
                        "min_date": cdf["observation_date"].iloc[0].strftime("%Y-%m-%d"),
                        "max_date": cdf["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
                        "latest_close": round(float(cdf["value"].iloc[-1]), 2),
                    }
            except Exception as exc:
                print(f"[api_service] Warning: failed to load SP500.csv: {exc}")

        # Restore persisted uploaded / fetched datasets from SQLite
        for row in self.storage.load_persisted_datasets():
            try:
                df = parse_price_csv_text(row["csv_text"], source_label=row["source"])
                self._datasets[row["id"]] = {
                    "id": row["id"],
                    "name": row["name"],
                    "source": row["source"],
                    "builtin": False,
                    "companion": False,
                    "df": df,
                    "rows": len(df),
                    "min_date": df["observation_date"].iloc[0].strftime("%Y-%m-%d"),
                    "max_date": df["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
                    "latest_close": round(float(df["value"].iloc[-1]), 2),
                }
            except Exception:
                continue

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": meta["id"],
                    "name": meta["name"],
                    "source": meta["source"],
                    "data_quality": meta.get("data_quality", "live"),
                    "builtin": meta["builtin"],
                    "companion": meta.get("companion", False),
                    "rows": meta["rows"],
                    "min_date": meta["min_date"],
                    "max_date": meta["max_date"],
                    "latest_close": meta["latest_close"],
                }
                for meta in self._datasets.values()
                if meta["id"] != "vix3m_macro"
            ]

    def hydrate_live_core_datasets(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Hydrate core benchmarks (SP500, QQQ, TLT, GLD, VIX, VIX3M) with 100% real Alpaca/Yahoo data."""
        if str(os.environ.get("REGIME_OFFLINE_MODE", "")).lower() in ("1", "true", "yes"):
            return {"hydrated": [], "offline_mode": True}

        core_targets = [
            ("sp500", "^GSPC", "S&P 500 Index (^GSPC)", False),
            ("qqq_macro", "QQQ", "Nasdaq-100 ETF (QQQ)", True),
            ("tlt_macro", "TLT", "20Y Treasury ETF (TLT)", True),
            ("gld_macro", "GLD", "Gold ETF (GLD)", True),
            ("vix_macro", "^VIX", "CBOE VIX (^VIX)", True),
            ("vix3m_macro", "^VIX3M", "CBOE 3M VIX (^VIX3M)", True),
        ]

        def _fetch_one(item: Tuple[str, str, str, bool]) -> Optional[Tuple[str, str, bool, pd.DataFrame, Dict[str, Any]]]:
            ds_id, sym, label, is_comp = item
            try:
                df, meta = self.feeds.fetch_series(sym, source="auto", force_refresh=force_refresh)
                return ds_id, label, is_comp, df, meta
            except Exception:
                return None

        hydrated: List[str] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_fetch_one, core_targets))

        with self._lock:
            for item in results:
                if item is None:
                    continue
                ds_id, label, is_comp, df, meta = item
                quality = "cached" if meta.get("from_cache") else "live"
                self._datasets[ds_id] = {
                    "id": ds_id,
                    "name": label,
                    "source": f"live:{meta['source']}",
                    "data_quality": quality,
                    "builtin": True,
                    "companion": is_comp,
                    "df": df,
                    "rows": len(df),
                    "min_date": df["observation_date"].iloc[0].strftime("%Y-%m-%d"),
                    "max_date": df["observation_date"].iloc[-1].strftime("%Y-%m-%d"),
                    "latest_close": round(float(df["value"].iloc[-1]), 2),
                }
                hydrated.append(ds_id)
            if hydrated:
                self._chain_cache.clear()
                self.context._quote_cache.clear()

        return {"hydrated": hydrated, "count": len(hydrated), "providers": get_provider_status()}

    def get_dataset_df(self, dataset_id: str) -> Tuple[pd.DataFrame, str]:
        with self._lock:
            meta = self._datasets.get(dataset_id)
            if meta is None:
                raise ValueError(f"Unknown dataset '{dataset_id}'.")
            return meta["df"], meta["name"]

    def register_dataframe(
        self,
        dataset_id: str,
        name: str,
        source: str,
        df: pd.DataFrame,
        persist: bool = True,
    ) -> Dict[str, Any]:
        norm_df = df.copy()
        min_date = norm_df["observation_date"].iloc[0].strftime("%Y-%m-%d")
        max_date = norm_df["observation_date"].iloc[-1].strftime("%Y-%m-%d")
        latest_close = round(float(norm_df["value"].iloc[-1]), 2)
        entry = {
            "id": dataset_id,
            "name": name.strip()[:48],
            "source": source,
            "builtin": False,
            "companion": False,
            "df": norm_df,
            "rows": len(norm_df),
            "min_date": min_date,
            "max_date": max_date,
            "latest_close": latest_close,
        }
        with self._lock:
            self._datasets[dataset_id] = entry
            for k in [k for k in self._chain_cache if k[0] == dataset_id]:
                self._chain_cache.pop(k, None)

        if persist:
            export_df = norm_df.copy()
            export_df["observation_date"] = export_df["observation_date"].dt.strftime("%Y-%m-%d")
            csv_text = export_df.to_csv(index=False)
            self.storage.save_dataset(
                dataset_id=dataset_id,
                name=entry["name"],
                source=source,
                csv_text=csv_text,
                rows=entry["rows"],
                min_date=min_date,
                max_date=max_date,
                latest_close=latest_close,
            )
        return {k: v for k, v in entry.items() if k != "df"}

    def register_csv(self, filename: str, csv_text: str, display_name: Optional[str] = None) -> Dict[str, Any]:
        if not csv_text or len(csv_text.strip()) < 20:
            raise ValueError("CSV payload is empty or too short.")
        if len(csv_text) > 15_000_000:
            raise ValueError("CSV exceeds maximum allowed size (15 MB).")

        clean_filename = os.path.basename(filename or "custom.csv")
        df = parse_price_csv_text(csv_text, source_label=clean_filename)
        stem = os.path.splitext(clean_filename)[0]
        slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_") or "custom"

        with self._lock:
            if slug in self._datasets and self._datasets[slug]["builtin"]:
                slug = f"{slug}_{int(time.time()) % 10000}"

        name = (display_name or stem.upper().replace("_", " ").replace("-", " ")).strip()
        return self.register_dataframe(slug, name, clean_filename, df, persist=True)

    def fetch_external_series(
        self, symbol: str, source: str = "auto", force_refresh: bool = False
    ) -> Dict[str, Any]:
        df, meta = self.feeds.fetch_series(symbol, source=source, force_refresh=force_refresh)
        slug = meta["id"]
        with self._lock:
            if slug in self._datasets and self._datasets[slug]["builtin"]:
                slug = f"{slug}_live"
        entry = self.register_dataframe(slug, meta["name"], f"live:{meta['source']}", df, persist=True)
        entry["from_cache"] = meta.get("from_cache", False)
        entry["cache_age_sec"] = meta.get("cache_age_sec", 0.0)
        return entry

    def get_chain(
        self,
        dataset_id: str = "sp500",
        regime_mode: str = "returns_3",
        threshold: float = 0.005,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Tuple[MarkovChain, Dict[str, Any]]:
        with self._lock:
            if not self._datasets:
                return create_default_chain(), {"id": "synthetic", "name": "Synthetic Market"}

            meta = self._datasets.get(dataset_id)
            if meta is None:
                if dataset_id == "sp500":
                    meta = next(iter(self._datasets.values()))
                else:
                    raise ValueError(f"Unknown dataset '{dataset_id}'.")

            thr_key = round(float(threshold), 5)
            cache_key = (meta["id"], regime_mode, thr_key, start_date or "", end_date or "")
            cached = self._chain_cache.get(cache_key)
            if cached is not None:
                self._chain_cache.move_to_end(cache_key)
                return cached, meta

            chain = build_chain_from_dataframe(
                meta["df"],
                regime_mode=regime_mode,
                threshold=thr_key,
                start_date=start_date or None,
                end_date=end_date or None,
            )
            self._chain_cache[cache_key] = chain
            if len(self._chain_cache) > self._max_cache:
                self._chain_cache.popitem(last=False)
            return chain, meta


class BackgroundJobManager:
    """Thread-pool background job runner for heavy async computations."""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def submit(self, job_type: str, fn: Callable[[], Tuple[int, Dict[str, Any]]]) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        record = {
            "id": job_id,
            "type": job_type,
            "status": "queued",
            "created_at": time.time(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record

        def _runner() -> None:
            with self._lock:
                record["status"] = "running"
            try:
                status_code, payload = fn()
                with self._lock:
                    record["finished_at"] = time.time()
                    if status_code >= 400:
                        record["status"] = "failed"
                        record["error"] = payload.get("error", "Job failed")
                    else:
                        record["status"] = "completed"
                        record["result"] = payload
            except Exception as exc:
                with self._lock:
                    record["finished_at"] = time.time()
                    record["status"] = "failed"
                    record["error"] = str(exc)

        self._executor.submit(_runner)
        return dict(record)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec else None


REGISTRY = DatasetRegistry()
JOBS = BackgroundJobManager()


def _parse_model_params(params: Dict[str, Any]) -> Dict[str, Any]:
    dataset_id = str(params.get("dataset") or "sp500").strip()
    regime_mode = str(params.get("regime_mode") or "returns_3").strip()
    raw_thr = params.get("threshold", 0.005)
    try:
        threshold = float(raw_thr)
    except Exception:
        threshold = 0.005
    start_date = params.get("start_date") or None
    end_date = params.get("end_date") or None
    if isinstance(start_date, str):
        start_date = start_date.strip() or None
    if isinstance(end_date, str):
        end_date = end_date.strip() or None
    return {
        "dataset_id": dataset_id,
        "regime_mode": regime_mode,
        "threshold": threshold,
        "start_date": start_date,
        "end_date": end_date,
    }


# ---------------- Core & Phase 1 Handlers ----------------

def handle_datasets() -> Tuple[int, Dict[str, Any]]:
    return 200, {"datasets": REGISTRY.list_datasets()}


def handle_upload(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        filename = str(body.get("filename") or "uploaded.csv")
        csv_text = str(body.get("csv_text") or "")
        display_name = body.get("name")
        entry = REGISTRY.register_csv(filename, csv_text, display_name=display_name)
        return 200, {"dataset": entry, "datasets": REGISTRY.list_datasets()}
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except Exception as exc:
        return 400, {"error": f"Failed to parse CSV: {exc}"}


def handle_fetch(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        symbol = str(body.get("symbol") or "").strip()
        source = str(body.get("source") or "auto").strip()
        force_refresh = bool(body.get("force_refresh", False))
        entry = REGISTRY.fetch_external_series(symbol, source=source, force_refresh=force_refresh)
        return 200, {"dataset": entry, "datasets": REGISTRY.list_datasets()}
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except DataFeedError as exc:
        return exc.status_code, {"error": str(exc)}
    except Exception as exc:
        return 503, {"error": f"Feed error: {exc}"}


def handle_ticker_search(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    q = str(params.get("q") or "").strip()
    try:
        limit = max(1, min(20, int(params.get("limit", 10))))
    except Exception:
        limit = 10
    loaded_ids = {d["id"].upper() for d in REGISTRY.list_datasets()}
    results = REGISTRY.feeds.search_tickers(q, loaded_symbols=loaded_ids, limit=limit)
    return 200, {"query": q, "results": results}


def handle_states(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(params)
        chain, _ = REGISTRY.get_chain(**p)
        return 200, {
            "states": [
                {
                    "name": s.name,
                    "short_name": s.short_name,
                    "description": s.description,
                    "color": s.color,
                }
                for s in chain.states
            ]
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_matrix(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(params)
        chain, _ = REGISTRY.get_chain(**p)
        return 200, {
            "states": [s.name for s in chain.states],
            "matrix": chain.transition_matrix.tolist(),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_dashboard(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(params)
        chain, meta = REGISTRY.get_chain(**p)
        payload = chain.to_dashboard_payload(dataset_id=meta["id"], dataset_name=meta["name"])
        payload["datasets"] = REGISTRY.list_datasets()
        return 200, payload
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_predict(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        state_name = body.get("state") or chain.metadata.get("current_state") or chain.states[-1].name
        steps_int = int(body.get("steps", 5))
        if steps_int < 1 or steps_int > 120:
            raise ValueError("'steps' must be an integer between 1 and 120.")

        probs = chain.next_state_probs(state_name, steps_int)
        trajectory = chain.probability_trajectory(state_name, max_steps=max(steps_int, 20))
        simulation = chain.simulate(state_name, steps_int)
        recs = chain.get_recommendations(state_name)

        return 200, {
            "state": state_name,
            "steps": steps_int,
            "probabilities": [{"state": name, "prob": round(prob, 5)} for name, prob in probs],
            "trajectory": trajectory,
            "simulation": simulation,
            "recommendations": recs,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_recommend(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        state_name = body.get("state")
        if not state_name:
            raise ValueError("Missing 'state' parameter.")
        recs = chain.get_recommendations(state_name)
        return 200, {"state": state_name, "recommendations": recs}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_montecarlo(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        start_state = body.get("state") or chain.metadata.get("current_state")
        horizon = int(body.get("horizon", 30))
        n_paths = int(body.get("n_paths", 500))
        seed = body.get("seed")
        seed_int = int(seed) if seed is not None and str(seed).strip() != "" else None
        result = chain.run_monte_carlo(start_state=start_state, horizon=horizon, n_paths=n_paths, seed=seed_int)
        return 200, result
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_montecarlo_shock(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        shock_state = body.get("shock_state") or None
        shock_days = int(body.get("shock_days", 10))
        start_state = body.get("state") or chain.metadata.get("current_state")
        horizon = int(body.get("horizon", 45))
        n_paths = int(body.get("n_paths", 500))
        seed = int(body.get("seed", 2026))
        result = run_shock_monte_carlo(
            chain,
            shock_state=shock_state,
            shock_days=shock_days,
            start_state=start_state,
            horizon=horizon,
            n_paths=n_paths,
            seed=seed,
        )
        return 200, result
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_backtest(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        result = chain.run_backtest(
            strategy_type=str(body.get("strategy_type") or "signal_map"),
            state_weights=body.get("state_weights") if isinstance(body.get("state_weights"), dict) else None,
            train_ratio=float(body.get("train_ratio", 0.6)),
            cost_bps=float(body.get("cost_bps", 5.0)),
            cash_rate=float(body.get("cash_rate", 0.04)),
            refit_window=int(body.get("refit_window", 63)),
        )
        return 200, result
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 2 Handlers ----------------

def handle_cross_market(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        ds_ids = body.get("datasets")
        if not isinstance(ds_ids, list) or len(ds_ids) < 2:
            ds_ids = [d["id"] for d in REGISTRY.list_datasets()[:4]]
        ds_map = {ds_id: REGISTRY.get_dataset_df(ds_id) for ds_id in ds_ids}
        ref_id = str(body.get("reference_dataset") or p["dataset_id"])
        if ref_id not in ds_map:
            ref_id = ds_ids[0]
        res = compute_cross_market_analysis(
            ds_map,
            reference_id=ref_id,
            regime_mode=p["regime_mode"],
            threshold=p["threshold"],
            start_date=p["start_date"],
            end_date=p["end_date"],
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_macro_transitions(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        ref_df, ref_name = REGISTRY.get_dataset_df(p["dataset_id"])
        macro_id = str(body.get("macro_dataset") or "vix_macro")
        macro_df, macro_name = REGISTRY.get_dataset_df(macro_id)
        z_levels = body.get("z_levels") or [-1.0, 0.0, 1.0, 2.0]
        res = compute_macro_conditioned_transitions(
            ref_df,
            macro_df,
            ref_name=ref_name,
            macro_name=macro_name,
            regime_mode=p["regime_mode"],
            threshold=p["threshold"],
            start_date=p["start_date"],
            end_date=p["end_date"],
            z_levels=[float(z) for z in z_levels],
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 3 Handlers ----------------

def handle_portfolio_backtest(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        ds_ids = body.get("datasets")
        if not isinstance(ds_ids, list) or len(ds_ids) < 2:
            ds_ids = ["sp500", "qqq_macro", "tlt_macro", "gld_macro"]
        ds_map = {ds_id: REGISTRY.get_dataset_df(ds_id) for ds_id in ds_ids}
        ref_id = str(body.get("reference_dataset") or p["dataset_id"])
        vol_target = body.get("vol_target")
        vt_val = float(vol_target) if vol_target is not None and str(vol_target).strip() != "" else None
        res = run_portfolio_backtest(
            ds_map,
            reference_id=ref_id,
            regime_mode=p["regime_mode"],
            threshold=p["threshold"],
            start_date=p["start_date"],
            end_date=p["end_date"],
            engine=str(body.get("engine") or "regime_risk_parity"),
            custom_weights=body.get("custom_weights") if isinstance(body.get("custom_weights"), dict) else None,
            train_ratio=float(body.get("train_ratio", 0.6)),
            refit_window=int(body.get("refit_window", 63)),
            cost_bps=float(body.get("cost_bps", 5.0)),
            cash_rate=float(body.get("cash_rate", 0.04)),
            vol_target=vt_val,
            max_leverage=float(body.get("max_leverage", 1.0)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_robustness_audit(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        df, _ = REGISTRY.get_dataset_df(p["dataset_id"])
        res = run_robustness_audit(
            df,
            regime_mode=p["regime_mode"],
            threshold=p["threshold"],
            start_date=p["start_date"],
            end_date=p["end_date"],
            strategy_type=str(body.get("strategy_type") or "signal_map"),
            state_weights=body.get("state_weights") if isinstance(body.get("state_weights"), dict) else None,
            train_ratio=float(body.get("train_ratio", 0.6)),
            cost_bps=float(body.get("cost_bps", 5.0)),
            cash_rate=float(body.get("cash_rate", 0.04)),
            n_perm=int(body.get("n_perm", 250)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 4 Handlers (Experiments, Alerts, Reports) ----------------

def handle_list_experiments() -> Tuple[int, Dict[str, Any]]:
    return 200, {"experiments": REGISTRY.storage.list_experiments()}


def handle_save_experiment(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        name = str(body.get("name") or "")
        notes = str(body.get("notes") or "")
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        metrics = body.get("metrics") if isinstance(body.get("metrics"), dict) else {}
        saved = REGISTRY.storage.save_experiment(name=name, params=params, metrics=metrics, notes=notes)
        return 200, {"experiment": saved, "experiments": REGISTRY.storage.list_experiments()}
    except Exception as exc:
        return 400, {"error": str(exc)}


def handle_delete_experiment(exp_id: int) -> Tuple[int, Dict[str, Any]]:
    deleted = REGISTRY.storage.delete_experiment(exp_id)
    return 200, {"deleted": deleted, "experiments": REGISTRY.storage.list_experiments()}


def handle_list_alerts() -> Tuple[int, Dict[str, Any]]:
    return 200, {
        "rules": REGISTRY.storage.list_alert_rules(),
        "events": REGISTRY.storage.list_alert_events(),
    }


def handle_create_alert(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        rule = REGISTRY.storage.create_alert_rule(
            name=str(body.get("name") or ""),
            dataset_id=str(body.get("dataset_id") or "sp500"),
            regime_mode=str(body.get("regime_mode") or "returns_3"),
            condition_type=str(body.get("condition_type") or "regime_flip"),
            threshold_value=float(body.get("threshold_value", 1.0)),
            webhook_url=str(body.get("webhook_url") or ""),
        )
        return 200, {"rule": rule, "rules": REGISTRY.storage.list_alert_rules()}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_delete_alert(rule_id: int) -> Tuple[int, Dict[str, Any]]:
    deleted = REGISTRY.storage.delete_alert_rule(rule_id)
    return 200, {"deleted": deleted, "rules": REGISTRY.storage.list_alert_rules()}


def _default_webhook_post(url: str, payload: Dict[str, Any]) -> None:
    from url_safety import open_safe_webhook

    req = urllib.request.Request(
        url,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with open_safe_webhook(req, timeout=5.0):
        pass


def handle_evaluate_alerts(
    body: Dict[str, Any],
    webhook_sender: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[int, Dict[str, Any]]:
    sender = webhook_sender or _default_webhook_post
    rules = REGISTRY.storage.list_alert_rules()
    newly_triggered: List[Dict[str, Any]] = []
    evaluated_count = 0

    for rule in rules:
        if not rule.get("enabled", True):
            continue
        evaluated_count += 1
        try:
            chain, meta = REGISTRY.get_chain(
                dataset_id=rule["dataset_id"],
                regime_mode=rule["regime_mode"],
            )
        except ValueError:
            continue

        eval_date = str(chain.metadata.get("latest_date") or "unknown")
        cur_state = str(chain.metadata.get("current_state") or "")
        prev_state = chain.state_sequence[-2] if len(chain.state_sequence) >= 2 else cur_state
        streak = int(chain.metadata.get("current_streak") or 0)
        cur_dd = float(chain.stats.get("current_drawdown") or 0.0)
        cur_ent = float(chain.hmm_result.entropy[-1]) if chain.hmm_result is not None else 0.0
        cond = rule["condition_type"]
        thr = float(rule["threshold_value"])

        triggered = False
        msg = ""
        if cond == "regime_flip" and cur_state != prev_state:
            triggered = True
            msg = f"{meta['name']} flipped from {prev_state} → {cur_state} on {eval_date}"
        elif cond == "streak_gte" and streak >= thr:
            triggered = True
            msg = f"{meta['name']} in {cur_state} for {streak} consecutive days (threshold ≥ {int(thr)}d)"
        elif cond == "entropy_gte" and cur_ent >= thr:
            triggered = True
            msg = f"{meta['name']} HMM entropy reached {cur_ent:.2f} (threshold ≥ {thr:.2f})"
        elif cond == "drawdown_lte" and (cur_dd * 100.0) <= thr:
            triggered = True
            msg = f"{meta['name']} drawdown at {cur_dd * 100.0:.2f}% (threshold ≤ {thr:.2f}%)"

        if triggered:
            evt_payload = {
                "rule_id": rule["id"],
                "dataset": meta["name"],
                "date": eval_date,
                "current_state": cur_state,
                "streak": streak,
                "drawdown_pct": round(cur_dd * 100.0, 2),
                "entropy": round(cur_ent, 4),
            }
            recorded = REGISTRY.storage.record_alert_event(
                rule_id=rule["id"],
                rule_name=rule["name"],
                dataset_id=rule["dataset_id"],
                eval_date=eval_date,
                message=msg,
                payload=evt_payload,
            )
            if recorded is not None:
                newly_triggered.append(recorded)
                if rule.get("webhook_url"):
                    try:
                        sender(rule["webhook_url"], {"text": msg, **evt_payload})
                    except Exception:
                        pass

    return 200, {
        "evaluated": evaluated_count,
        "newly_triggered": newly_triggered,
        "events": REGISTRY.storage.list_alert_events(),
    }


def handle_report_markdown(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, meta = REGISTRY.get_chain(**p)
        dashboard = body.get("dashboard") or chain.to_dashboard_payload(dataset_id=meta["id"], dataset_name=meta["name"])
        forecast = body.get("forecast")
        if forecast is None:
            _, forecast = handle_predict({**body, "steps": int(body.get("steps", 10))})
        mc = body.get("monte_carlo")
        if mc is None:
            mc = chain.run_monte_carlo(horizon=30, n_paths=400, seed=2026)
        bt = body.get("backtest")
        if bt is None and len(chain.returns) >= 60:
            bt = chain.run_backtest(train_ratio=0.6)
        md = generate_markdown_tear_sheet(dashboard, forecast=forecast, monte_carlo=mc, backtest=bt)
        return 200, {
            "filename": f"regime-memo-{meta['id']}-{p['regime_mode']}.md",
            "markdown": md,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 5 Async Jobs ----------------

def handle_submit_job(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    job_type = str(body.get("type") or "").strip().lower()
    payload = body.get("payload") if isinstance(body.get("payload"), dict) else {}
    dispatch = {
        "montecarlo": lambda: handle_montecarlo(payload),
        "robustness": lambda: handle_robustness_audit(payload),
        "portfolio": lambda: handle_portfolio_backtest(payload),
        "shock": lambda: handle_montecarlo_shock(payload),
    }
    if job_type not in dispatch:
        return 400, {"error": f"Unsupported job type '{job_type}'. Choose from {sorted(dispatch.keys())}."}
    job = JOBS.submit(job_type, dispatch[job_type])
    return 202, {"job": job}


def handle_get_job(job_id: str) -> Tuple[int, Dict[str, Any]]:
    job = JOBS.get(job_id)
    if job is None:
        return 404, {"error": f"Job '{job_id}' not found."}
    return 200, {"job": job}


# ---------------- Phase 6–10 Handlers ----------------

def handle_hsmm_bocpd(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        colors = {s.name: s.color for s in chain.states}
        hsmm = analyze_hsmm_durations(
            chain.state_sequence,
            chain.state_names,
            state_colors=colors,
            max_dur=int(body.get("max_dur", 35)),
        )
        bocpd = run_bocpd(
            chain.returns,
            dates=chain.return_dates.tolist(),
            hazard_lambda=float(body.get("hazard_lambda", 80.0)),
        )
        bocpd.pop("full_cp_prob", None)
        hier = compute_hierarchical_regimes(chain)
        return 200, {"hsmm": hsmm, "bocpd": bocpd, "hierarchical": hier}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_copula_mc(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        ds_ids = body.get("datasets")
        if not isinstance(ds_ids, list) or len(ds_ids) < 2:
            ds_ids = ["sp500", "qqq_macro", "tlt_macro", "gld_macro"]
        ds_map = {ds_id: REGISTRY.get_dataset_df(ds_id) for ds_id in ds_ids}
        res = run_copula_msgarch_mc(
            ds_map,
            reference_id=str(body.get("reference_dataset") or p["dataset_id"]),
            regime_mode=p["regime_mode"],
            threshold=p["threshold"],
            horizon=int(body.get("horizon", 30)),
            n_paths=int(body.get("n_paths", 500)),
            seed=int(body.get("seed", 2026)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_options_surface(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        spot_df, _ = REGISTRY.get_dataset_df(p["dataset_id"])
        vix_df = None
        vix3m_df = None
        try:
            vix_df, _ = REGISTRY.get_dataset_df(str(body.get("vix_dataset") or "vix_macro"))
        except ValueError:
            vix_df = None
        try:
            vix3m_df, _ = REGISTRY.get_dataset_df("vix3m_macro")
        except ValueError:
            vix3m_df = None
        return 200, compute_vol_surface_analytics(spot_df, vix_df, vix3m_df)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_options_hedge(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        spot_df, _ = REGISTRY.get_dataset_df(p["dataset_id"])
        vix_df = None
        try:
            vix_df, _ = REGISTRY.get_dataset_df(str(body.get("vix_dataset") or "vix_macro"))
        except ValueError:
            vix_df = None
        res = run_tail_hedge_backtest(
            spot_df,
            vix_df,
            regime_mode=p["regime_mode"],
            hedge_type=str(body.get("hedge_type") or "protective_put"),
            otm_pct=float(body.get("otm_pct", 0.05)),
            trigger_prob=float(body.get("trigger_prob", 0.35)),
            roll_spread_pct=float(body.get("roll_spread_pct", 0.04)),
            risk_free=float(body.get("risk_free", 0.04)),
            train_ratio=float(body.get("train_ratio", 0.5)),
            refit_window=int(body.get("refit_window", 126)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_execution_backtest(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        res = run_microstructure_backtest(
            chain,
            initial_capital=float(body.get("initial_capital", 100000.0)),
            adv_dollars=float(body.get("adv_dollars", 50_000_000.0)),
            base_spread_bps=float(body.get("base_spread_bps", 2.0)),
            stress_spread_mult=float(body.get("stress_spread_mult", 3.0)),
            impact_kappa=float(body.get("impact_kappa", 0.25)),
            use_market_impact=bool(body.get("use_market_impact", True)),
            dividend_yield=float(body.get("dividend_yield", 0.015)),
            cash_rate=float(body.get("cash_rate", 0.04)),
            tax_lot_method=str(body.get("tax_lot_method") or "fifo"),
            apply_taxes=bool(body.get("apply_taxes", True)),
            state_weights=body.get("state_weights") if isinstance(body.get("state_weights"), dict) else None,
            train_ratio=float(body.get("train_ratio", 0.6)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_paper_list(workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    portfolios = REGISTRY.paper.list_portfolios(workspace_id=workspace_id)
    detailed = [REGISTRY.paper.get_portfolio(p["id"], workspace_id=workspace_id) for p in portfolios]
    return 200, {"portfolios": detailed}


def handle_paper_create(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        pf = REGISTRY.paper.create_portfolio(
            name=str(body.get("name") or "Regime Paper Desk"),
            dataset_id=str(body.get("dataset_id") or "sp500"),
            regime_mode=str(body.get("regime_mode") or "returns_3"),
            initial_cash=float(body.get("initial_cash", 100000.0)),
            max_drawdown_limit=float(body.get("max_drawdown_limit", 0.12)),
            workspace_id=workspace_id,
        )
        return 200, {"portfolio": pf}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_paper_rebalance(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        pid = int(body.get("portfolio_id", 0))
        pf = REGISTRY.paper.get_portfolio(pid, workspace_id=workspace_id)
        chain, _ = REGISTRY.get_chain(dataset_id=pf["dataset_id"], regime_mode=pf["regime_mode"])
        trade_date = str(body.get("trade_date") or chain.metadata.get("latest_date") or "2026-05-15")
        price = float(body.get("market_price") or chain.metadata.get("latest_close") or 100.0)
        cur_state = str(chain.metadata.get("current_state") or chain.states[-1].name)
        from model import DEFAULT_BACKTEST_WEIGHTS

        default_w = DEFAULT_BACKTEST_WEIGHTS.get(pf["regime_mode"], {}).get(cur_state, 0.5)
        target_w = float(body.get("target_weight") if body.get("target_weight") is not None else default_w)
        res = REGISTRY.paper.execute_rebalance(
            portfolio_id=pid,
            trade_date=trade_date,
            symbol=pf["dataset_id"].upper(),
            market_price=price,
            target_weight=target_w,
            current_regime=cur_state,
            workspace_id=workspace_id,
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_paper_reset(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        pid = int(body.get("portfolio_id", 0))
        pf = REGISTRY.paper.reset_circuit_breaker(pid, workspace_id=workspace_id)
        return 200, {"portfolio": pf}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_drift(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        return 200, compute_drift_diagnostics(chain, recent_window=int(body.get("recent_window", 63)))
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_factors(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        factor_dfs: Optional[Dict[str, pd.DataFrame]] = None
        if bool(body.get("live_factors", False)):
            try:
                tmp: Dict[str, pd.DataFrame] = {}
                for sym in ("IWM", "IVE", "IVW", "MTUM", "QUAL"):
                    df_f, _ = REGISTRY.feeds.fetch_series(sym, source="auto", force_refresh=False)
                    tmp[sym] = df_f
                factor_dfs = tmp
            except Exception:
                factor_dfs = None
        return 200, compute_regime_factor_attribution(
            chain,
            state_weights=body.get("state_weights") if isinstance(body.get("state_weights"), dict) else None,
            rf_annual=float(body.get("rf_annual", 0.04)),
            factor_etf_dfs=factor_dfs,
        )
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_data_status() -> Tuple[int, Dict[str, Any]]:
    datasets = REGISTRY.list_datasets()
    sp_meta = next((d for d in datasets if d["id"] == "sp500"), datasets[0] if datasets else {})
    all_live = all(
        d.get("data_quality") in ("live", "cached")
        for d in datasets
        if d["id"] in ("sp500", "qqq_macro", "tlt_macro", "gld_macro", "vix_macro")
    )
    return 200, {
        "all_core_live": all_live,
        "as_of_date": sp_meta.get("max_date", ""),
        "database": get_database_status(REGISTRY.db_target),
        "providers": get_provider_status(),
        "quote_cache": REGISTRY.realtime.cache.stats(),
        "core_datasets": [
            {
                "id": d["id"],
                "name": d["name"],
                "source": d["source"],
                "data_quality": d.get("data_quality", "live"),
                "max_date": d["max_date"],
                "latest_close": d["latest_close"],
            }
            for d in datasets
            if d["id"] in ("sp500", "qqq_macro", "tlt_macro", "gld_macro", "vix_macro")
        ],
    }


def handle_data_refresh(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    force = bool(body.get("force_refresh", True))
    res = REGISTRY.hydrate_live_core_datasets(force_refresh=force)
    fred_res = REGISTRY.realtime.get_fred_macro_snapshot(force_refresh=force, allow_network=True)
    _, status = handle_data_status()
    return 200, {**res, **status, "fred_macro_available": fred_res.get("available", False)}


def _build_copilot_tool_runner(workspace_id: str = "default") -> Callable[[str, Dict[str, Any]], Tuple[int, Dict[str, Any]]]:
    def _user_portfolio_tool(args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        st_ov, ov = handle_portfolio_overview(args, workspace_id=workspace_id)
        if st_ov != 200:
            return st_ov, ov
        st_ac, ac = handle_portfolio_accounting(args, workspace_id=workspace_id)
        out = dict(ov)
        if st_ac == 200:
            out["accounting"] = ac
        return 200, out

    routes: Dict[str, Callable[[Dict[str, Any]], Tuple[int, Dict[str, Any]]]] = {
        "dashboard": handle_dashboard,
        "hsmm_bocpd": handle_hsmm_bocpd,
        "options": handle_options_hedge,
        "portfolio": handle_portfolio_backtest,
        "robustness": handle_robustness_audit,
        "shock": handle_montecarlo_shock,
        "factors": handle_factors,
        "drift": handle_drift,
        "cross_market": handle_cross_market,
        "backtest": handle_backtest,
        "fred_macro": handle_fred_macro,
        "market_intel": handle_market_intelligence,
        "user_portfolio": _user_portfolio_tool,
    }

    def runner(tool_name: str, args: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        fn = routes.get(tool_name)
        return fn(args) if fn else (400, {"error": f"Unknown tool {tool_name}"})

    return runner


def handle_copilot(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        query = str(body.get("query") or "")
        runner = _build_copilot_tool_runner(workspace_id=workspace_id)
        return 200, run_grounded_copilot(query, body, tool_runner=runner)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_copilot_stream(body: Dict[str, Any], workspace_id: str = "default"):
    """Return SSE event iterator `(event_name, payload)` for Groq-powered grounded streaming."""
    query = str(body.get("query") or "")
    runner = _build_copilot_tool_runner(workspace_id=workspace_id)
    return stream_grounded_copilot(query, body, tool_runner=runner)


def handle_list_workspaces(workspace_id: Optional[str] = None) -> Tuple[int, Dict[str, Any]]:
    return 200, {"workspaces": REGISTRY.auth.list_workspaces(workspace_id=workspace_id)}


def handle_create_workspace(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        ws = REGISTRY.auth.create_workspace(
            workspace_id=str(body.get("workspace_id") or ""),
            name=str(body.get("name") or ""),
            admin_role=str(body.get("role") or "admin"),
        )
        return 200, ws
    except FileExistsError as exc:
        return 409, {"error": str(exc)}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def _dataset_fingerprint(df: pd.DataFrame) -> str:
    import hashlib

    sample = f"{len(df)}|{df['observation_date'].iloc[0]}|{df['observation_date'].iloc[-1]}|{float(df['value'].sum()):.6f}"
    return hashlib.sha256(sample.encode("utf-8")).hexdigest()[:24]


def handle_list_lineage(workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    return 200, {"manifests": REGISTRY.auth.list_manifests(workspace_id=workspace_id)}


def handle_create_lineage(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        seed = int(body.get("seed", 2026))
        df, _ = REGISTRY.get_dataset_df(p["dataset_id"])
        chain, _ = REGISTRY.get_chain(**p)
        mc = chain.run_monte_carlo(horizon=30, n_paths=300, seed=seed)
        metrics = {
            "cagr": chain.stats["cagr"],
            "sharpe_ratio": chain.stats["sharpe_ratio"],
            "mc_median_price": mc["summary"]["median_price"],
            "mc_var_95": mc["summary"]["var_95"],
        }
        matrix = [[float(v) for v in row] for row in chain.transition_matrix]
        manifest = REGISTRY.auth.save_manifest(
            workspace_id=workspace_id,
            name=str(body.get("name") or f"{p['dataset_id']} {p['regime_mode']}"),
            dataset_id=p["dataset_id"],
            dataset_fingerprint=_dataset_fingerprint(df),
            params=p,
            seed=seed,
            metrics=metrics,
            matrix=matrix,
        )
        return 200, {"manifest": manifest}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_replay_lineage(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        manifest_id = str(body.get("manifest_id") or "")
        manifest = REGISTRY.auth.get_manifest(manifest_id, workspace_id=workspace_id)
        p = manifest["params"]
        seed = int(manifest["seed"])
        chain, _ = REGISTRY.get_chain(**p)
        mc = chain.run_monte_carlo(horizon=30, n_paths=300, seed=seed)
        replayed_metrics = {
            "cagr": chain.stats["cagr"],
            "sharpe_ratio": chain.stats["sharpe_ratio"],
            "mc_median_price": mc["summary"]["median_price"],
            "mc_var_95": mc["summary"]["var_95"],
        }
        replayed_matrix = [[float(v) for v in row] for row in chain.transition_matrix]

        import numpy as np

        mat_diff = float(np.max(np.abs(np.asarray(replayed_matrix) - np.asarray(manifest["matrix"]))))
        metric_diff = max(abs(float(replayed_metrics[k]) - float(manifest["metrics"][k])) for k in replayed_metrics)
        max_diff = max(mat_diff, metric_diff)
        return 200, {
            "manifest_id": manifest_id,
            "sha256": manifest["sha256"],
            "verified_exact": bool(max_diff <= 1e-12),
            "max_abs_diff": max_diff,
            "replayed_metrics": replayed_metrics,
        }
    except PermissionError as exc:
        return 403, {"error": str(exc)}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_list_plugins() -> Tuple[int, Dict[str, Any]]:
    return 200, {"plugins": PLUGINS.list_plugins()}


# ---------------- Live Portfolio View Handlers ----------------

def _all_available_datasets() -> Dict[str, Tuple[pd.DataFrame, str]]:
    out: Dict[str, Tuple[pd.DataFrame, str]] = {}
    for meta in REGISTRY.list_datasets():
        ds_id = meta["id"]
        try:
            out[ds_id] = REGISTRY.get_dataset_df(ds_id)
        except ValueError:
            continue
    return out


def handle_portfolio_overview(params: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        default_pid = REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id)
        pid_raw = params.get("portfolio_id")
        pid = int(pid_raw) if pid_raw not in (None, "", "null") else default_pid
        p = _parse_model_params(params)
        chain, _ = REGISTRY.get_chain(**p)
        engine_override = str(params.get("target_engine") or "").strip() or None
        analysis = REGISTRY.portfolios.analyze_portfolio(
            portfolio_id=pid,
            available_datasets=avail,
            active_chain=chain,
            start_date=p["start_date"],
            end_date=p["end_date"],
            target_engine_override=engine_override,
            workspace_id=workspace_id,
        )
        portfolios_list = REGISTRY.portfolios.list_portfolios(workspace_id=workspace_id)
        health = compute_portfolio_health(analysis)
        return 200, {
            "portfolios": portfolios_list,
            "health": health,
            **analysis,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_create(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        raw_tpl = body.get("template_id")
        tpl_id = None if raw_tpl in ("", "empty", "cash_only", "none") else str(raw_tpl or "core_all_weather")
        created = REGISTRY.portfolios.create_portfolio(
            name=str(body.get("name") or "New Regime Portfolio"),
            initial_capital=float(body.get("initial_capital", 100000.0)),
            template_id=tpl_id,
            available_datasets=avail,
            target_engine=str(body.get("target_engine") or "regime_risk_parity"),
            workspace_id=workspace_id,
        )
        return 200, {
            "portfolio": created,
            "portfolios": REGISTRY.portfolios.list_portfolios(workspace_id=workspace_id),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_delete(portfolio_id: int, workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        deleted = REGISTRY.portfolios.delete_portfolio(portfolio_id, workspace_id=workspace_id)
        return 200, {
            "deleted": deleted,
            "portfolios": REGISTRY.portfolios.list_portfolios(workspace_id=workspace_id),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_template(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        tpl_id = str(body.get("template_id") or "core_all_weather")
        cap = float(body["total_capital"]) if body.get("total_capital") not in (None, "") else None
        REGISTRY.portfolios.apply_template(
            portfolio_id=pid,
            template_id=tpl_id,
            available_datasets=avail,
            total_capital=cap,
            workspace_id=workspace_id,
        )
        return handle_portfolio_overview({**body, "portfolio_id": pid}, workspace_id=workspace_id)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def _resolve_or_fetch_dataset_id(
    raw_identifier: str,
    avail: Dict[str, Tuple[pd.DataFrame, str]],
    allow_fetch: bool = True,
) -> Tuple[str, Dict[str, Tuple[pd.DataFrame, str]]]:
    """Resolve an existing dataset_id OR ticker symbol, auto-fetching live data if needed."""
    ident = str(raw_identifier or "").strip()
    if not ident:
        raise ValueError("Please enter a ticker symbol or choose an asset.")
    if ident in avail:
        return ident, avail

    low = ident.lower()
    slug = low.replace("^", "").replace("-", "_").replace(".", "_")
    if slug in avail:
        return slug, avail

    upper = ident.upper()
    if upper in COMPANION_FALLBACK_MAP and COMPANION_FALLBACK_MAP[upper] in avail:
        return COMPANION_FALLBACK_MAP[upper], avail

    if allow_fetch:
        try:
            entry = REGISTRY.fetch_external_series(upper, source="auto", force_refresh=False)
            refreshed = _all_available_datasets()
            if entry["id"] in refreshed:
                return entry["id"], refreshed
        except DataFeedError as exc:
            raise ValueError(f"Could not find live data for '{upper}': {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Could not resolve symbol '{upper}': {exc}") from exc

    raise ValueError(f"Asset '{ident}' not found in local datasets.")


def handle_portfolio_upsert_position(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        if body.get("cash") not in (None, ""):
            REGISTRY.portfolios.update_portfolio_settings(
                portfolio_id=pid,
                cash=float(body["cash"]),
                name=str(body.get("name") or "") or None,
                target_engine=str(body.get("target_engine") or "") or None,
                workspace_id=workspace_id,
            )
        raw_asset = str(body.get("dataset_id") or body.get("symbol") or "").strip()
        if raw_asset:
            allow_fetch = bool(body.get("allow_fetch", True))
            ds_id, avail = _resolve_or_fetch_dataset_id(raw_asset, avail, allow_fetch=allow_fetch)
            df, ds_name = avail[ds_id]
            latest_px = float(df["value"].iloc[-1])
            latest_date = df["observation_date"].iloc[-1].strftime("%Y-%m-%d")
            avg_cost = float(body.get("avg_cost") or latest_px)
            shares = float(body.get("shares", 0.0))
            REGISTRY.portfolios.upsert_position(
                portfolio_id=pid,
                dataset_id=ds_id,
                shares=shares,
                avg_cost=avg_cost,
                asset_class=str(body.get("asset_class") or ""),
                trade_date=latest_date,
                dataset_name=ds_name,
                workspace_id=workspace_id,
            )
        return handle_portfolio_overview({**body, "portfolio_id": pid}, workspace_id=workspace_id)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_remove_position(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        ds_id = str(body.get("dataset_id") or "").strip()
        if not ds_id:
            raise ValueError("dataset_id is required.")
        latest_px = float(avail[ds_id][0]["value"].iloc[-1]) if ds_id in avail else None
        credit_cash = bool(body.get("credit_cash", True))
        REGISTRY.portfolios.delete_position(
            portfolio_id=pid,
            dataset_id=ds_id,
            latest_price=latest_px,
            credit_cash=credit_cash,
            workspace_id=workspace_id,
        )
        return handle_portfolio_overview({**body, "portfolio_id": pid}, workspace_id=workspace_id)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_rebalance(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        engine_override = str(body.get("target_engine") or "").strip() or None
        res = REGISTRY.portfolios.execute_rebalance_ticket(
            portfolio_id=pid,
            available_datasets=avail,
            active_chain=chain,
            target_engine_override=engine_override,
            slippage_bps=float(body.get("slippage_bps", 5.0)),
            workspace_id=workspace_id,
        )
        portfolios_list = REGISTRY.portfolios.list_portfolios(workspace_id=workspace_id)
        return 200, {
            **res,
            "portfolios": portfolios_list,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 11 & 12 Handlers (Auth, Watchlist, Context, Guided Investor) ----------------

def handle_auth_register(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        res = REGISTRY.users.register(
            email=str(body.get("email") or ""),
            password=str(body.get("password") or ""),
            display_name=str(body.get("display_name") or ""),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_auth_login(body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        res = REGISTRY.users.login(
            email=str(body.get("email") or ""),
            password=str(body.get("password") or ""),
        )
        return 200, res
    except PermissionError as exc:
        return 401, {"error": str(exc)}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_auth_me(session_token: Optional[str]) -> Tuple[int, Dict[str, Any]]:
    user = REGISTRY.users.resolve_session(session_token)
    return 200, {"authenticated": user is not None, "user": user}


def handle_auth_logout(session_token: Optional[str]) -> Tuple[int, Dict[str, Any]]:
    REGISTRY.users.logout(session_token)
    return 200, {"logged_out": True}


def handle_watchlist_get(workspace_id: str = "default", allow_network: bool = True) -> Tuple[int, Dict[str, Any]]:
    avail = _all_available_datasets()
    items = REGISTRY.context.get_watchlist_quotes(avail, workspace_id=workspace_id, allow_network=allow_network)
    return 200, {"watchlist": items, "workspace_id": workspace_id}


def handle_watchlist_add(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        sym = str(body.get("symbol") or "").strip()
        label = str(body.get("label") or "").strip()
        REGISTRY.context.add_symbol(sym, label=label, workspace_id=workspace_id)
        return handle_watchlist_get(workspace_id=workspace_id, allow_network=bool(body.get("allow_network", True)))
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_watchlist_remove(symbol: str, workspace_id: str = "default", allow_network: bool = True) -> Tuple[int, Dict[str, Any]]:
    try:
        REGISTRY.context.remove_symbol(symbol, workspace_id=workspace_id)
        return handle_watchlist_get(workspace_id=workspace_id, allow_network=allow_network)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_ticker_context(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        ds_id = str(params.get("dataset") or "").strip()
        raw_sym = str(params.get("symbol") or "").strip()
        df = None
        display_name = ""
        if ds_id:
            try:
                df, display_name = REGISTRY.get_dataset_df(ds_id)
                if not raw_sym:
                    raw_sym = "SP500" if ds_id == "sp500" else ds_id.replace("_macro", "").upper()
            except ValueError:
                pass
        if not raw_sym:
            raw_sym = "SP500"
        allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
        ctx = REGISTRY.context.get_ticker_context(raw_sym, df=df, display_name=display_name, allow_network=allow_net)
        intel = REGISTRY.realtime.get_symbol_intelligence(raw_sym, local_df=df, allow_network=allow_net)
        ctx["intelligence"] = intel
        if (not ctx.get("news")) and intel.get("news"):
            ctx["news"] = intel["news"]
        return 200, ctx
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_simple_pulse(params: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    """Unified Guided Investor endpoint: Market Weather + simplified price series + live news."""
    try:
        p = _parse_model_params(params)
        chain, meta = REGISTRY.get_chain(**p)
        cur_state = str(chain.metadata.get("current_state") or chain.state_names[-1])
        probs_10d = chain.next_state_probs(cur_state, 10)
        top_state = chain.state_names[-1]
        bull_prob = next((pr for nm, pr in probs_10d if nm == top_state), None)
        vol_20d = float(chain.stats.get("current_vol_20d") or chain.stats.get("annualized_volatility") or 0.15)
        weather = translate_market_weather(cur_state, chain.state_names, vol_20d, next_10d_bull_prob=bull_prob)

        raw_sym = "SP500" if meta["id"] == "sp500" else meta["id"].replace("_macro", "").upper()
        allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
        ticker_ctx = REGISTRY.context.get_ticker_context(raw_sym, df=meta["df"], display_name=meta["name"], allow_network=allow_net)

        dash = chain.to_dashboard_payload(dataset_id=meta["id"], dataset_name=meta["name"])
        return 200, {
            "dataset": {"id": meta["id"], "name": meta["name"]},
            "datasets": REGISTRY.list_datasets(),
            "weather": weather,
            "context": ticker_ctx,
            "stats": dash["stats"],
            "metadata": dash["metadata"],
            "history": dash["history"],
            "outlook_10d": [{"state": nm, "prob": round(pr, 4)} for nm, pr in probs_10d],
            "recommendations": chain.get_recommendations(cur_state),
            "workspace_id": workspace_id,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_crash_test(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        st, ov = handle_portfolio_overview(body, workspace_id=workspace_id)
        if st != 200:
            return st, ov
        return 200, run_portfolio_crash_test(ov)
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_dca_plan(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        p = _parse_model_params(body)
        chain, _ = REGISTRY.get_chain(**p)
        init_cap = body.get("initial_capital")
        port_cagr = body.get("portfolio_cagr")
        port_vol = body.get("portfolio_vol")

        if init_cap in (None, "") or port_cagr in (None, ""):
            st, ov = handle_portfolio_overview(body, workspace_id=workspace_id)
            if st == 200:
                if init_cap in (None, ""):
                    init_cap = ov["summary"]["total_nav"]
                if port_cagr in (None, ""):
                    port_cagr = ov["summary"]["cagr"]
                if port_vol in (None, ""):
                    port_vol = ov["summary"]["annualized_volatility"]

        res = run_dca_goal_simulation(
            chain,
            initial_capital=float(init_cap if init_cap not in (None, "") else 100000.0),
            monthly_contribution=float(body.get("monthly_contribution", 500.0)),
            years=int(body.get("years", 10)),
            target_goal=float(body["target_goal"]) if body.get("target_goal") not in (None, "") else None,
            portfolio_cagr=float(port_cagr) if port_cagr not in (None, "") else None,
            portfolio_vol=float(port_vol) if port_vol not in (None, "") else None,
            n_paths=int(body.get("n_paths", 500)),
            seed=int(body.get("seed", 2026)),
        )
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_import_csv(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        csv_text = str(body.get("csv_text") or "")
        rows = parse_brokerage_holdings_csv(csv_text)
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        allow_fetch = bool(body.get("allow_fetch", True))

        imported: List[str] = []
        skipped: List[str] = []
        for item in rows:
            sym = item["symbol"]
            slug = sym.lower().replace("^", "").replace("-", "_")
            ds_id = None
            if slug in avail:
                ds_id = slug
            elif sym in COMPANION_FALLBACK_MAP and COMPANION_FALLBACK_MAP[sym] in avail:
                ds_id = COMPANION_FALLBACK_MAP[sym]
            elif allow_fetch:
                try:
                    entry = REGISTRY.fetch_external_series(sym, source="auto", force_refresh=False)
                    ds_id = entry["id"]
                    avail = _all_available_datasets()
                except Exception:
                    ds_id = None

            if ds_id and ds_id in avail:
                df, ds_name = avail[ds_id]
                latest_px = float(df["value"].iloc[-1])
                latest_dt = df["observation_date"].iloc[-1].strftime("%Y-%m-%d")
                REGISTRY.portfolios.upsert_position(
                    portfolio_id=pid,
                    dataset_id=ds_id,
                    shares=item["shares"],
                    avg_cost=item["avg_cost"] or latest_px,
                    trade_date=latest_dt,
                    dataset_name=ds_name,
                    workspace_id=workspace_id,
                )
                imported.append(sym)
            else:
                skipped.append(sym)

        if not imported:
            raise ValueError(f"None of the symbols in CSV could be matched or fetched: {', '.join(skipped)}")

        st, ov = handle_portfolio_overview({**body, "portfolio_id": pid}, workspace_id=workspace_id)
        if st != 200:
            return st, ov
        return 200, {
            "imported_symbols": imported,
            "skipped_symbols": skipped,
            "imported_count": len(imported),
            **ov,
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_accounting(params: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    """Phase 13: TWR/XIRR cash-flow accounting, ETF/Stock Overlap X-Ray & Tax-Loss Harvester."""
    try:
        st, ov = handle_portfolio_overview(params, workspace_id=workspace_id)
        if st != 200:
            return st, ov
        pid = int((ov.get("portfolio") or {}).get("id") or 0)
        txns = REGISTRY.portfolios.list_transactions(pid, workspace_id=workspace_id, limit=250)
        st_rate = float(params.get("short_term_rate") or 0.24)
        lt_rate = float(params.get("long_term_rate") or 0.15)
        report = build_portfolio_accounting_report(
            overview=ov,
            transactions=txns,
            short_term_rate=st_rate,
            long_term_rate=lt_rate,
        )
        return 200, report
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_add_transaction(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    """Phase 13: Log a dated DEPOSIT / WITHDRAWAL / BUY / SELL / DIVIDEND ledger entry."""
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        tx = REGISTRY.portfolios.add_transaction(
            portfolio_id=pid,
            side=str(body.get("side") or "DEPOSIT"),
            trade_date=str(body.get("trade_date") or ""),
            amount=float(body.get("amount") or body.get("notional") or 0.0),
            dataset_id=str(body.get("dataset_id") or "CASH"),
            shares=float(body.get("shares") or 0.0),
            price=float(body.get("price") or 0.0),
            note=str(body.get("note") or ""),
            apply_to_cash=bool(body.get("apply_to_cash", False)),
            workspace_id=workspace_id,
        )
        st, report = handle_portfolio_accounting({**body, "portfolio_id": pid}, workspace_id=workspace_id)
        if st != 200:
            return st, report
        return 200, {"transaction": tx, **report}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_delete_transaction(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    """Phase 13: Remove a logged cash-flow/trade ledger entry."""
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        tx_id = int(body.get("transaction_id") or 0)
        if tx_id <= 0:
            raise ValueError("transaction_id is required.")
        deleted = REGISTRY.portfolios.delete_transaction(pid, tx_id, workspace_id=workspace_id)
        if not deleted:
            return 404, {"error": f"Transaction {tx_id} not found."}
        st, report = handle_portfolio_accounting({**body, "portfolio_id": pid}, workspace_id=workspace_id)
        if st != 200:
            return st, report
        return 200, {"deleted": True, "transaction_id": tx_id, **report}
    except ValueError as exc:
        return 400, {"error": str(exc)}


# ---------------- Phase 14: EOD Briefings, Alert Channels & Signed Share Snapshots ----------------

def _build_workspace_eod_briefing(
    params: Dict[str, Any],
    workspace_id: str = "default",
    evaluate_rules: bool = True,
) -> Dict[str, Any]:
    ds_id = str(params.get("dataset") or "sp500")
    st_p, pulse = handle_simple_pulse({"dataset": ds_id, "allow_network": "false"}, workspace_id=workspace_id)
    pulse_data = pulse if st_p == 200 else {}

    st_ov, ov = handle_portfolio_overview(
        {"dataset": ds_id, "portfolio_id": params.get("portfolio_id") or ""},
        workspace_id=workspace_id,
    )
    ov_data = ov if st_ov == 200 else None

    acct_data = None
    if ov_data is not None:
        st_ac, ac = handle_portfolio_accounting(
            {"dataset": ds_id, "portfolio_id": (ov_data.get("portfolio") or {}).get("id") or ""},
            workspace_id=workspace_id,
        )
        if st_ac == 200:
            acct_data = ac

    triggered: List[Dict[str, Any]] = []
    if evaluate_rules:
        st_ev, ev_res = handle_evaluate_alerts({"send_webhooks": False})
        if st_ev == 200:
            triggered.extend(ev_res.get("triggered") or [])

    # Automatic portfolio drift & drawdown guards in the EOD brief
    if ov_data is not None:
        ticket = ov_data.get("rebalance_ticket") or {}
        max_drift = float(ticket.get("max_abs_drift") or 0.0)
        if max_drift >= 0.05:
            triggered.append({
                "rule_name": "Portfolio Drift Guard (>= 5%)",
                "message": f"Max sleeve drift reached {max_drift * 100:.1f}% ({ticket.get('order_count', 0)} rebalance orders suggested).",
            })
        s = ov_data.get("summary") or {}
        if float(s.get("day_pnl_pct") or 0.0) <= -0.025:
            triggered.append({
                "rule_name": "Portfolio Daily Drawdown Guard",
                "message": f"Portfolio marked {float(s.get('day_pnl_pct', 0.0)) * 100:.2f}% on the latest session.",
            })

    eval_date = str(params.get("eval_date") or "").strip() or None
    return compose_eod_briefing(
        pulse=pulse_data,
        portfolio_overview=ov_data,
        accounting=acct_data,
        triggered_alerts=triggered,
        eval_date=eval_date,
    )


def handle_briefing_preview(params: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        briefing = _build_workspace_eod_briefing(params, workspace_id=workspace_id, evaluate_rules=False)
        return 200, {
            "briefing": briefing,
            "channels": REGISTRY.briefings.list_channels(workspace_id),
            "deliveries": REGISTRY.briefings.list_deliveries(workspace_id, limit=25),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_briefing_channels_list(workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    return 200, {
        "channels": REGISTRY.briefings.list_channels(workspace_id),
        "deliveries": REGISTRY.briefings.list_deliveries(workspace_id, limit=25),
    }


def handle_briefing_channel_create(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        ch = REGISTRY.briefings.create_channel(
            workspace_id=workspace_id,
            name=str(body.get("name") or ""),
            channel_type=str(body.get("channel_type") or "discord"),
            target=str(body.get("target") or ""),
            include_eod_briefing=bool(body.get("include_eod_briefing", True)),
        )
        return 200, {
            "channel": ch,
            "channels": REGISTRY.briefings.list_channels(workspace_id),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_briefing_channel_delete(channel_id: int, workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    deleted = REGISTRY.briefings.delete_channel(workspace_id, channel_id)
    if not deleted:
        return 404, {"error": f"Channel {channel_id} not found."}
    return 200, {"deleted": True, "channels": REGISTRY.briefings.list_channels(workspace_id)}


def handle_briefing_run(
    body: Dict[str, Any],
    workspace_id: str = "default",
    poster: Optional[Callable[[str, Dict[str, Any]], int]] = None,
) -> Tuple[int, Dict[str, Any]]:
    try:
        briefing = _build_workspace_eod_briefing(body, workspace_id=workspace_id, evaluate_rules=True)
        dry_run = bool(body.get("dry_run", False))
        kind = str(body.get("delivery_kind") or "eod_briefing")
        dispatch = REGISTRY.briefings.dispatch_briefing(
            workspace_id=workspace_id,
            briefing=briefing,
            delivery_kind=kind,
            dry_run=dry_run,
            poster=poster,
        )
        return 200, {
            "briefing": briefing,
            "dispatch": dispatch,
            "deliveries": REGISTRY.briefings.list_deliveries(workspace_id, limit=25),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def run_scheduled_eod_briefings(dry_run: bool = False) -> Dict[str, Any]:
    """Run idempotent post-close EOD briefings across all workspaces with enabled channels."""
    workspaces = REGISTRY.briefings.list_all_enabled_workspaces()
    if not workspaces:
        workspaces = ["default"]
    summary: List[Dict[str, Any]] = []
    for ws in workspaces:
        st, res = handle_briefing_run({"dry_run": dry_run}, workspace_id=ws)
        if st == 200:
            summary.append({
                "workspace_id": ws,
                "sent": res["dispatch"]["sent_count"],
                "skipped_duplicates": res["dispatch"]["skipped_duplicate_count"],
            })
    return {"workspaces_processed": len(summary), "results": summary}


def handle_share_create(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        stype = str(body.get("snapshot_type") or "portfolio_brief").strip().lower()
        mask_dollars = bool(body.get("mask_dollars", False))
        exp_raw = body.get("expires_in_days", 30)
        expires_in_days = int(exp_raw) if exp_raw not in (None, "", 0, "0") else None

        if stype == "portfolio_brief":
            st_ov, ov = handle_portfolio_overview(body, workspace_id=workspace_id)
            if st_ov != 200:
                return st_ov, ov
            st_cr, cr = handle_portfolio_crash_test(body, workspace_id=workspace_id)
            st_ac, ac = handle_portfolio_accounting(body, workspace_id=workspace_id)
            pf_name = (ov.get("portfolio") or {}).get("name") or "Portfolio"
            title = str(body.get("title") or f"{pf_name} — Regime & Health Brief")
            payload = {
                "portfolio": ov.get("portfolio"),
                "summary": ov.get("summary"),
                "health": ov.get("health"),
                "holdings": ov.get("holdings"),
                "crash_test": cr if st_cr == 200 else None,
                "accounting": {
                    "twr_xirr": ac.get("twr_xirr"),
                    "overlap_xray": ac.get("overlap_xray"),
                    "tax_loss_harvesting": ac.get("tax_loss_harvesting"),
                } if st_ac == 200 else None,
            }
        elif stype == "regime_brief":
            st_p, pulse = handle_simple_pulse(
                {"dataset": body.get("dataset") or "sp500", "regime_mode": body.get("regime_mode") or "returns_3", "allow_network": "false"},
                workspace_id=workspace_id,
            )
            if st_p != 200:
                return st_p, pulse
            ds_name = (pulse.get("dataset") or {}).get("name") or "Market"
            title = str(body.get("title") or f"{ds_name} — Regime Outlook Brief")
            payload = {
                "dataset": pulse.get("dataset"),
                "metadata": pulse.get("metadata"),
                "weather": pulse.get("weather"),
                "outlook_10d": pulse.get("outlook_10d"),
                "recommendations": pulse.get("recommendations"),
                "context": {
                    "risk_tier": (pulse.get("context") or {}).get("risk_tier"),
                    "vol_20d": (pulse.get("context") or {}).get("vol_20d"),
                    "low_52w": (pulse.get("context") or {}).get("low_52w"),
                    "high_52w": (pulse.get("context") or {}).get("high_52w"),
                },
            }
        else:
            raise ValueError("snapshot_type must be 'portfolio_brief' or 'regime_brief'.")

        created = REGISTRY.briefings.create_share_snapshot(
            workspace_id=workspace_id,
            title=title,
            snapshot_type=stype,
            payload=payload,
            mask_dollars=mask_dollars,
            expires_in_days=expires_in_days,
        )
        return 200, {
            "share": created,
            "shares": REGISTRY.briefings.list_shares(workspace_id),
        }
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_share_list(workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    return 200, {"shares": REGISTRY.briefings.list_shares(workspace_id)}


def handle_share_resolve(token: str) -> Tuple[int, Dict[str, Any]]:
    """Public strictly read-only snapshot resolver — never exposes or mutates creator workspace."""
    return REGISTRY.briefings.resolve_share_token(token)


def handle_share_revoke(share_id: str, workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    ok = REGISTRY.briefings.revoke_share(workspace_id, share_id)
    if not ok:
        return 404, {"error": f"Share snapshot '{share_id}' not found."}
    return 200, {"revoked": True, "shares": REGISTRY.briefings.list_shares(workspace_id)}


# ---------------- v12.5 Real-Time Quotes, Finnhub Intelligence, FRED Macro & Dividend Auto-Sync ----------------


def _lookup_local_df_by_symbol(sym: str) -> Optional[pd.DataFrame]:
    clean = (sym or "").strip().upper()
    avail = _all_available_datasets()
    if clean in COMPANION_FALLBACK_MAP and COMPANION_FALLBACK_MAP[clean] in avail:
        return avail[COMPANION_FALLBACK_MAP[clean]][0]
    slug = re.sub(r"[^a-z0-9]+", "_", clean.lower()).strip("_")
    for candidate in (slug, f"{slug}_live", f"{slug}_macro"):
        if candidate in avail:
            return avail[candidate][0]
    return None


def _lookup_dataset_meta(ds_id: str) -> Optional[Dict[str, Any]]:
    for d in REGISTRY.list_datasets():
        if d["id"] == ds_id:
            return d
    return None


def handle_live_quotes(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        raw_syms = str(params.get("symbols") or "").strip()
        if raw_syms:
            symbols = [s.strip() for s in raw_syms.split(",") if s.strip()]
        else:
            symbols = ["SP500", "QQQ", "NVDA", "AAPL", "TLT", "GLD", "BTC-USD", "^VIX"]
        allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
        force = str(params.get("refresh", "false")).lower() in ("1", "true", "yes")
        data = REGISTRY.realtime.get_live_quotes(
            symbols=symbols,
            local_lookup=_lookup_local_df_by_symbol,
            allow_network=allow_net,
            force_refresh=force,
        )
        return 200, data
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_market_intelligence(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        sym = str(params.get("symbol") or "").strip()
        ds_id = str(params.get("dataset") or "").strip()
        df = None
        if ds_id:
            try:
                df, ds_name = REGISTRY.get_dataset_df(ds_id)
                if not sym:
                    m = re.search(r"\(([A-Z0-9._^-]{1,12})\)", ds_name)
                    sym = m.group(1) if m else ("SP500" if ds_id == "sp500" else ds_id.replace("_macro", "").upper())
            except ValueError:
                pass
        if not sym:
            sym = "SP500"
        if df is None:
            df = _lookup_local_df_by_symbol(sym)
        allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
        force = str(params.get("refresh", "false")).lower() in ("1", "true", "yes")
        intel = REGISTRY.realtime.get_symbol_intelligence(sym, local_df=df, allow_network=allow_net, force_refresh=force)
        return 200, intel
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_fred_macro(params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    try:
        allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
        force = str(params.get("refresh", "false")).lower() in ("1", "true", "yes")
        snap = REGISTRY.realtime.get_fred_macro_snapshot(force_refresh=force, allow_network=allow_net)
        return 200, snap
    except ValueError as exc:
        return 400, {"error": str(exc)}


def handle_portfolio_sync_dividends(body: Dict[str, Any], workspace_id: str = "default") -> Tuple[int, Dict[str, Any]]:
    try:
        avail = _all_available_datasets()
        pid = int(body.get("portfolio_id") or REGISTRY.portfolios.ensure_default_portfolio(avail, workspace_id=workspace_id))
        allow_net = bool(body.get("allow_network", True))
        lookback_days = int(body.get("lookback_days", 365))
        res = REGISTRY.realtime.sync_portfolio_dividends(
            portfolio_manager=REGISTRY.portfolios,
            portfolio_id=pid,
            workspace_id=workspace_id,
            dataset_meta_lookup=_lookup_dataset_meta,
            allow_network=allow_net,
            lookback_days=lookback_days,
        )
        st_acc, acc = handle_portfolio_accounting({"portfolio_id": pid}, workspace_id=workspace_id)
        if st_acc == 200:
            res["accounting"] = acc
        return 200, res
    except ValueError as exc:
        return 400, {"error": str(exc)}
