"""
portfolio_manager.py
--------------------

First-class live Portfolio Management, Holdings Ledger, Risk Attribution,
Regime Stress Analytics, and One-Click Regime Rebalance Engine.

Persists user portfolios, multi-asset positions (shares & cost basis), cash,
and an immutable transaction blotter in SQLite. Integrates directly with the
active Markov / Gaussian HMM / Student-t HMM chain to compute:
  - Live NAV, Day P&L, Unrealized P&L vs cost basis, and Asset-Class breakdown
  - Historical mark-to-market equity curve vs benchmark (S&P 500) + drawdown
  - Portfolio volatility, Sharpe, Sortino, Max Drawdown, Beta, 95% VaR/CVaR
  - Marginal & % Component Risk Contribution from the empirical covariance matrix
  - Diversification Ratio & Effective N (1 / HHI)
  - Regime-conditioned performance attribution for the user's exact holdings
  - Regime-optimal target weights, drift telemetry, and executable rebalance orders
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from cross_market import align_datasets
from model import MarkovChain


PORTFOLIO_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    name TEXT NOT NULL,
    cash REAL NOT NULL DEFAULT 10000.0,
    benchmark_id TEXT NOT NULL DEFAULT 'sp500',
    target_engine TEXT NOT NULL DEFAULT 'regime_risk_parity',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS portfolio_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL,
    dataset_id TEXT NOT NULL,
    shares REAL NOT NULL,
    avg_cost REAL NOT NULL,
    asset_class TEXT NOT NULL DEFAULT 'Equity',
    updated_at REAL NOT NULL,
    UNIQUE(portfolio_id, dataset_id),
    FOREIGN KEY(portfolio_id) REFERENCES user_portfolios(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS portfolio_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL,
    trade_date TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    side TEXT NOT NULL,
    shares REAL NOT NULL,
    price REAL NOT NULL,
    notional REAL NOT NULL,
    note TEXT DEFAULT '',
    created_at REAL NOT NULL,
    FOREIGN KEY(portfolio_id) REFERENCES user_portfolios(id) ON DELETE CASCADE
);
"""


ASSET_CLASS_MAP: Dict[str, str] = {
    "sp500": "US Equities",
    "qqq_macro": "Growth Equities",
    "tlt_macro": "Fixed Income",
    "gld_macro": "Commodities",
    "vix_macro": "Volatility",
}

ASSET_COLOR_PALETTE: List[str] = [
    "#2dd4a0",  # emerald
    "#38bdf8",  # ice blue
    "#e8a849",  # amber
    "#a78bfa",  # violet
    "#f43f5e",  # crimson
    "#22d3ee",  # cyan
    "#fb923c",  # copper
]

PORTFOLIO_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "core_all_weather": {
        "name": "All-Weather Regime Core",
        "description": "Balanced risk across US equities, growth tech, long Treasuries, gold, and T-bill cash",
        "weights": {"sp500": 0.35, "qqq_macro": 0.20, "tlt_macro": 0.25, "gld_macro": 0.12},
        "cash_weight": 0.08,
    },
    "classic_60_40": {
        "name": "Classic 60/40 Institutional",
        "description": "60% US broad equity core paired with 35% long-duration Treasuries and 5% cash",
        "weights": {"sp500": 0.60, "tlt_macro": 0.35},
        "cash_weight": 0.05,
    },
    "growth_tilt": {
        "name": "Growth & Tech Momentum",
        "description": "High-beta equity tilt across S&P 500 and Nasdaq-100 with a 10% gold hedge",
        "weights": {"sp500": 0.40, "qqq_macro": 0.45, "gld_macro": 0.10},
        "cash_weight": 0.05,
    },
    "defensive_barbell": {
        "name": "Defensive Crisis Barbell",
        "description": "Capital-preservation barbell heavy in Treasuries, gold, and T-bill cash",
        "weights": {"sp500": 0.20, "tlt_macro": 0.35, "gld_macro": 0.25},
        "cash_weight": 0.20,
    },
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def infer_asset_class(dataset_id: str, dataset_name: str = "") -> str:
    if dataset_id in ASSET_CLASS_MAP:
        return ASSET_CLASS_MAP[dataset_id]
    low = f"{dataset_id} {dataset_name}".lower()
    if any(k in low for k in ("tlt", "ief", "shy", "bond", "treasury", "agg", "bnd")):
        return "Fixed Income"
    if any(k in low for k in ("gld", "slv", "gold", "oil", "uso", "dbc", "comm")):
        return "Commodities"
    if any(k in low for k in ("btc", "eth", "crypto", "sol")):
        return "Digital Assets"
    if any(k in low for k in ("vix", "uvxy", "svxy")):
        return "Volatility"
    return "Equities"


class PortfolioManager:
    """Thread-safe SQLite portfolio store and institutional risk/rebalance engine."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(PORTFOLIO_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---------------- CRUD & Seeding ----------------

    def list_portfolios(self, workspace_id: str = "default") -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM user_portfolios WHERE workspace_id = ? ORDER BY id ASC",
                    (workspace_id,),
                ).fetchall()
                return [dict(r) for r in rows]

    def ensure_default_portfolio(
        self,
        available_datasets: Dict[str, Tuple[pd.DataFrame, str]],
        workspace_id: str = "default",
    ) -> int:
        """Guarantee at least one populated portfolio exists for a workspace."""
        existing = self.list_portfolios(workspace_id=workspace_id)
        if existing:
            return int(existing[0]["id"])
        created = self.create_portfolio(
            name="Core Regime Portfolio",
            initial_capital=100000.0,
            template_id="core_all_weather",
            available_datasets=available_datasets,
            workspace_id=workspace_id,
        )
        return int(created["id"])

    def create_portfolio(
        self,
        name: str,
        initial_capital: float = 100000.0,
        template_id: Optional[str] = "core_all_weather",
        available_datasets: Optional[Dict[str, Tuple[pd.DataFrame, str]]] = None,
        target_engine: str = "regime_risk_parity",
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        clean_name = (name or "Quant Portfolio").strip()[:64]
        cap = max(1000.0, _safe_float(initial_capital, 100000.0))
        engine = target_engine if target_engine in ("regime_risk_parity", "regime_mean_variance", "equal_weight") else "regime_risk_parity"
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO user_portfolios
                    (workspace_id, name, cash, benchmark_id, target_engine, created_at, updated_at)
                    VALUES (?, ?, ?, 'sp500', ?, ?, ?)
                    """,
                    (workspace_id, clean_name, cap, engine, now, now),
                )
                pid = int(cur.lastrowid)

        if template_id and template_id in PORTFOLIO_TEMPLATES and available_datasets:
            self.apply_template(
                portfolio_id=pid,
                template_id=template_id,
                available_datasets=available_datasets,
                total_capital=cap,
                workspace_id=workspace_id,
            )
        return self.get_portfolio_raw(pid, workspace_id=workspace_id)

    def delete_portfolio(self, portfolio_id: int, workspace_id: str = "default") -> bool:
        with self._lock:
            existing = self.list_portfolios(workspace_id=workspace_id)
            if len(existing) <= 1:
                raise ValueError("Cannot delete the last remaining portfolio.")
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM user_portfolios WHERE id = ? AND workspace_id = ?",
                    (int(portfolio_id), workspace_id),
                )
                return cur.rowcount > 0

    def get_portfolio_raw(self, portfolio_id: int, workspace_id: str = "default") -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM user_portfolios WHERE id = ? AND workspace_id = ?",
                    (int(portfolio_id), workspace_id),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Portfolio {portfolio_id} not found.")
                positions = conn.execute(
                    "SELECT * FROM portfolio_positions WHERE portfolio_id = ? ORDER BY id ASC",
                    (int(portfolio_id),),
                ).fetchall()
                txns = conn.execute(
                    "SELECT * FROM portfolio_transactions WHERE portfolio_id = ? ORDER BY id DESC LIMIT 40",
                    (int(portfolio_id),),
                ).fetchall()
                out = dict(row)
                out["positions"] = [dict(p) for p in positions]
                out["transactions"] = [dict(t) for t in txns]
                return out

    def list_transactions(
        self,
        portfolio_id: int,
        workspace_id: str = "default",
        limit: int = 250,
    ) -> List[Dict[str, Any]]:
        """Return chronological (newest first) cash-flow & trade transactions."""
        self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM portfolio_transactions
                    WHERE portfolio_id = ?
                    ORDER BY trade_date DESC, id DESC
                    LIMIT ?
                    """,
                    (int(portfolio_id), int(max(1, min(limit, 1000)))),
                ).fetchall()
                return [dict(r) for r in rows]

    def add_transaction(
        self,
        portfolio_id: int,
        side: str,
        trade_date: str,
        amount: float,
        dataset_id: str = "CASH",
        shares: float = 0.0,
        price: float = 0.0,
        note: str = "",
        apply_to_cash: bool = False,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        """Persist a dated cash-flow or trade ledger entry (DEPOSIT, WITHDRAWAL, BUY, SELL, DIVIDEND)."""
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        clean_side = str(side or "").strip().upper()
        if clean_side not in ("DEPOSIT", "WITHDRAWAL", "BUY", "SELL", "DIVIDEND"):
            raise ValueError("side must be one of DEPOSIT, WITHDRAWAL, BUY, SELL, DIVIDEND.")

        clean_date = str(trade_date or "").strip()[:10]
        try:
            pd.Timestamp(clean_date)
        except Exception as exc:
            raise ValueError("trade_date must be a valid YYYY-MM-DD date.") from exc

        sh = max(0.0, _safe_float(shares, 0.0))
        px = max(0.0, _safe_float(price, 0.0))
        notional = abs(_safe_float(amount, 0.0))
        if notional <= 0.0 and sh > 0.0 and px > 0.0:
            notional = round(sh * px, 2)
        if notional <= 0.0:
            raise ValueError("Transaction amount must be positive.")

        clean_ds = str(dataset_id or "CASH").strip() or "CASH"
        if clean_side in ("DEPOSIT", "WITHDRAWAL"):
            clean_ds = "CASH"
            sh = 0.0
            px = 1.0
        clean_note = str(note or "").strip()[:180]
        now = time.time()

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO portfolio_transactions
                    (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(portfolio_id),
                        clean_date,
                        clean_ds,
                        clean_side,
                        round(sh, 6),
                        round(px, 6),
                        round(notional, 2),
                        clean_note,
                        now,
                    ),
                )
                tx_id = int(cur.lastrowid)
                if apply_to_cash:
                    cur_cash = float(pf.get("cash", 0.0))
                    if clean_side in ("DEPOSIT", "DIVIDEND", "SELL"):
                        next_cash = round(cur_cash + notional, 2)
                    elif clean_side in ("WITHDRAWAL", "BUY"):
                        next_cash = round(max(0.0, cur_cash - notional), 2)
                    else:
                        next_cash = cur_cash
                    conn.execute(
                        "UPDATE user_portfolios SET cash = ?, updated_at = ? WHERE id = ?",
                        (next_cash, now, int(portfolio_id)),
                    )
                row = conn.execute(
                    "SELECT * FROM portfolio_transactions WHERE id = ?",
                    (tx_id,),
                ).fetchone()
                return dict(row)

    def delete_transaction(
        self,
        portfolio_id: int,
        transaction_id: int,
        workspace_id: str = "default",
    ) -> bool:
        """Delete a ledger entry after confirming portfolio belongs to workspace."""
        self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM portfolio_transactions WHERE id = ? AND portfolio_id = ?",
                    (int(transaction_id), int(portfolio_id)),
                )
                return cur.rowcount > 0

    def update_portfolio_settings(
        self,
        portfolio_id: int,
        cash: Optional[float] = None,
        name: Optional[str] = None,
        target_engine: Optional[str] = None,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        new_cash = max(0.0, _safe_float(cash, pf["cash"])) if cash is not None else float(pf["cash"])
        new_name = (name.strip()[:64] if name and name.strip() else pf["name"])
        new_engine = (
            target_engine
            if target_engine in ("regime_risk_parity", "regime_mean_variance", "equal_weight")
            else pf["target_engine"]
        )
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE user_portfolios SET name = ?, cash = ?, target_engine = ?, updated_at = ? WHERE id = ?",
                    (new_name, new_cash, new_engine, now, int(portfolio_id)),
                )
                if cash is not None and abs(new_cash - float(pf["cash"])) > 0.01:
                    delta = new_cash - float(pf["cash"])
                    conn.execute(
                        """
                        INSERT INTO portfolio_transactions
                        (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                        VALUES (?, ?, 'CASH', ?, 1.0, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            time.strftime("%Y-%m-%d"),
                            "DEPOSIT" if delta >= 0 else "WITHDRAW",
                            round(abs(delta), 2),
                            round(delta, 2),
                            f"Cash balance set to ${new_cash:,.2f}",
                            now,
                        ),
                    )
        return self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)

    def upsert_position(
        self,
        portfolio_id: int,
        dataset_id: str,
        shares: float,
        avg_cost: float,
        asset_class: str = "",
        trade_date: str = "",
        dataset_name: str = "",
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        qty = _safe_float(shares, 0.0)
        cost = _safe_float(avg_cost, 0.0)
        if qty <= 0:
            return self.delete_position(portfolio_id, dataset_id, workspace_id=workspace_id)
        if cost <= 0:
            raise ValueError("Average cost must be greater than 0.")
        cls_label = (asset_class or "").strip() or infer_asset_class(dataset_id, dataset_name)
        now = time.time()
        t_date = trade_date or time.strftime("%Y-%m-%d")

        prev_pos = next((p for p in pf["positions"] if p["dataset_id"] == dataset_id), None)
        delta_shares = qty - (float(prev_pos["shares"]) if prev_pos else 0.0)
        side = "BUY" if delta_shares >= 0 else "SELL"

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO portfolio_positions (portfolio_id, dataset_id, shares, avg_cost, asset_class, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(portfolio_id, dataset_id)
                    DO UPDATE SET shares = excluded.shares, avg_cost = excluded.avg_cost,
                                  asset_class = excluded.asset_class, updated_at = excluded.updated_at
                    """,
                    (int(portfolio_id), dataset_id, qty, cost, cls_label, now),
                )
                conn.execute(
                    "UPDATE user_portfolios SET updated_at = ? WHERE id = ?",
                    (now, int(portfolio_id)),
                )
                if abs(delta_shares) > 1e-6 or prev_pos is None:
                    conn.execute(
                        """
                        INSERT INTO portfolio_transactions
                        (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            t_date,
                            dataset_id,
                            side,
                            round(abs(delta_shares) if prev_pos else qty, 4),
                            round(cost, 4),
                            round((abs(delta_shares) if prev_pos else qty) * cost, 2),
                            "Position updated" if prev_pos else "Initial position added",
                            now,
                        ),
                    )
        return self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)

    def delete_position(
        self,
        portfolio_id: int,
        dataset_id: str,
        latest_price: Optional[float] = None,
        credit_cash: bool = False,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        prev_pos = next((p for p in pf["positions"] if p["dataset_id"] == dataset_id), None)
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM portfolio_positions WHERE portfolio_id = ? AND dataset_id = ?",
                    (int(portfolio_id), dataset_id),
                )
                if prev_pos is not None:
                    px = _safe_float(latest_price, float(prev_pos["avg_cost"]))
                    proceeds = float(prev_pos["shares"]) * px
                    if credit_cash:
                        conn.execute(
                            "UPDATE user_portfolios SET cash = cash + ?, updated_at = ? WHERE id = ?",
                            (proceeds, now, int(portfolio_id)),
                        )
                    conn.execute(
                        """
                        INSERT INTO portfolio_transactions
                        (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                        VALUES (?, ?, ?, 'SELL', ?, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            time.strftime("%Y-%m-%d"),
                            dataset_id,
                            round(float(prev_pos["shares"]), 4),
                            round(px, 4),
                            round(proceeds, 2),
                            "Position closed to cash" if credit_cash else "Position removed",
                            now,
                        ),
                    )
        return self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)

    def apply_template(
        self,
        portfolio_id: int,
        template_id: str,
        available_datasets: Dict[str, Tuple[pd.DataFrame, str]],
        total_capital: Optional[float] = None,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        """Reset holdings to a curated multi-asset template using realistic 1Y-ago entry prices."""
        if template_id not in PORTFOLIO_TEMPLATES:
            raise ValueError(f"Unknown template '{template_id}'.")
        tpl = PORTFOLIO_TEMPLATES[template_id]
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)

        # Compute current total NAV if total_capital not explicitly supplied
        if total_capital is None:
            cur_nav = float(pf["cash"])
            for p in pf["positions"]:
                ds = available_datasets.get(p["dataset_id"])
                px = float(ds[0]["value"].iloc[-1]) if ds is not None and len(ds[0]) else float(p["avg_cost"])
                cur_nav += float(p["shares"]) * px
            cap = max(10000.0, cur_nav)
        else:
            cap = max(1000.0, float(total_capital))

        weights: Dict[str, float] = {
            k: v for k, v in tpl["weights"].items() if k in available_datasets and len(available_datasets[k][0]) > 20
        }
        if not weights:
            first_id = next(iter(available_datasets.keys()))
            weights = {first_id: 0.90}

        cash_amt = round(cap * float(tpl.get("cash_weight", 0.08)), 2)
        investable = cap - cash_amt
        w_sum = sum(weights.values())
        now = time.time()

        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM portfolio_positions WHERE portfolio_id = ?", (int(portfolio_id),))
                conn.execute(
                    "UPDATE user_portfolios SET cash = ?, updated_at = ? WHERE id = ?",
                    (cash_amt, now, int(portfolio_id)),
                )
                for ds_id, w_raw in weights.items():
                    df, ds_name = available_datasets[ds_id]
                    norm_w = w_raw / max(w_sum, 1e-9)
                    latest_px = float(df["value"].iloc[-1])
                    # Use ~252 trading days ago as realistic cost basis so unrealized P&L is meaningful
                    cost_idx = max(0, len(df) - 252)
                    entry_px = float(df["value"].iloc[cost_idx])
                    entry_date = df["observation_date"].iloc[cost_idx].strftime("%Y-%m-%d")
                    alloc_dollars = investable * norm_w
                    shares = round(alloc_dollars / max(latest_px, 1e-6), 4)
                    conn.execute(
                        """
                        INSERT INTO portfolio_positions
                        (portfolio_id, dataset_id, shares, avg_cost, asset_class, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            ds_id,
                            shares,
                            round(entry_px, 4),
                            infer_asset_class(ds_id, ds_name),
                            now,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO portfolio_transactions
                        (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                        VALUES (?, ?, ?, 'BUY', ?, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            entry_date,
                            ds_id,
                            shares,
                            round(entry_px, 4),
                            round(shares * entry_px, 2),
                            f"Template: {tpl['name']}",
                            now,
                        ),
                    )
        return self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)

    # ---------------- Quantitative Portfolio Analytics ----------------

    def _compute_regime_targets(
        self,
        ret_mat: np.ndarray,
        asset_ids: List[str],
        regime_seq_aligned: List[str],
        current_regime: str,
        state_names: List[str],
        engine: str,
    ) -> Tuple[Dict[str, float], float]:
        """Compute regime-conditioned target weights for assets + cash."""
        M = len(asset_ids)
        if M == 0:
            return {}, 1.0

        # Scale risk budget based on current regime's ordered index (defensive in Bear/Crisis, fuller in Bull/Calm)
        n_states = max(1, len(state_names))
        cur_idx = state_names.index(current_regime) if current_regime in state_names else (n_states - 1)
        risk_budget = 0.60 + 0.36 * (cur_idx / max(n_states - 1, 1)) if n_states > 1 else 0.95
        risk_budget = max(0.45, min(0.96, risk_budget))

        if engine == "equal_weight":
            w = np.full(M, risk_budget / M, dtype=float)
        else:
            mask = np.array([s == current_regime for s in regime_seq_aligned], dtype=bool)
            sub = ret_mat[mask] if int(mask.sum()) >= max(15, M + 2) else ret_mat
            global_vol = np.maximum(ret_mat.std(axis=0, ddof=1), 1e-4)
            global_mu = ret_mat.mean(axis=0)
            if engine == "regime_risk_parity":
                vol_k = np.maximum(sub.std(axis=0, ddof=1), 1e-4)
                inv_v = 1.0 / vol_k
                w = (inv_v / inv_v.sum()) * risk_budget
            else:
                # Shrinkage Mean-Variance long-only
                mu_k = 0.65 * sub.mean(axis=0) + 0.35 * global_mu
                cov_k = np.cov(sub, rowvar=False) if sub.shape[0] > M + 1 else np.diag(global_vol ** 2)
                if cov_k.ndim == 0:
                    cov_k = np.array([[float(cov_k)]])
                cov_reg = 0.70 * cov_k + 0.30 * np.diag(np.diag(cov_k)) + np.eye(M) * 1e-5
                try:
                    raw = np.linalg.solve(cov_reg, np.maximum(mu_k, 0.0) + 1e-5)
                except np.linalg.LinAlgError:
                    raw = 1.0 / global_vol
                raw = np.maximum(raw, 0.0)
                if raw.sum() <= 1e-9:
                    inv_v = 1.0 / global_vol
                    w = (inv_v / inv_v.sum()) * risk_budget
                else:
                    w = (raw / raw.sum()) * risk_budget

        target_map = {aid: round(float(w[i]), 5) for i, aid in enumerate(asset_ids)}
        cash_target = round(max(0.0, 1.0 - sum(target_map.values())), 5)
        return target_map, cash_target

    def analyze_portfolio(
        self,
        portfolio_id: int,
        available_datasets: Dict[str, Tuple[pd.DataFrame, str]],
        active_chain: MarkovChain,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        target_engine_override: Optional[str] = None,
        cash_rate: float = 0.04,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        """Full live valuation, risk attribution, equity curve, regime stress & rebalance ticket."""
        pf = self.get_portfolio_raw(portfolio_id, workspace_id=workspace_id)
        engine = target_engine_override or pf.get("target_engine") or "regime_risk_parity"
        cash = float(pf["cash"])
        benchmark_id = pf.get("benchmark_id") or "sp500"
        if benchmark_id not in available_datasets:
            benchmark_id = next(iter(available_datasets.keys()))

        valid_positions = [p for p in pf["positions"] if p["dataset_id"] in available_datasets and float(p["shares"]) > 0]
        held_ids = [p["dataset_id"] for p in valid_positions]

        # Build aligned historical price frame across all held assets + benchmark
        align_ids = list(dict.fromkeys(held_ids + [benchmark_id]))
        subset_map = {aid: available_datasets[aid] for aid in align_ids}
        if len(align_ids) >= 2:
            merged, _, ds_names = align_datasets(subset_map, start_date=start_date, end_date=end_date, min_overlap=20)
        else:
            only_id = align_ids[0]
            raw_df, only_name = subset_map[only_id]
            df_one = raw_df[["observation_date", "value"]].copy().sort_values("observation_date")
            if start_date:
                df_one = df_one[df_one["observation_date"] >= pd.Timestamp(start_date)]
            if end_date:
                df_one = df_one[df_one["observation_date"] <= pd.Timestamp(end_date)]
            if len(df_one) < 2:
                df_one = raw_df[["observation_date", "value"]].copy().sort_values("observation_date")
            merged = df_one.rename(columns={"value": only_id}).reset_index(drop=True)
            ds_names = {only_id: only_name}

        dates = merged["observation_date"].dt.strftime("%Y-%m-%d").tolist()
        n_days = len(dates)
        latest_date = dates[-1]

        # Latest & previous session prices for every held position
        holdings_rows: List[Dict[str, Any]] = []
        invested_mv = 0.0
        total_cost_basis = 0.0
        total_day_pnl = 0.0

        for idx, pos in enumerate(valid_positions):
            aid = pos["dataset_id"]
            shares = float(pos["shares"])
            avg_cost = float(pos["avg_cost"])
            px_series = merged[aid].to_numpy(dtype=float)
            last_px = float(px_series[-1])
            prev_px = float(px_series[-2]) if len(px_series) >= 2 else last_px
            mv = shares * last_px
            cost_basis = shares * avg_cost
            day_pnl = shares * (last_px - prev_px)
            day_ret = (last_px / prev_px - 1.0) if prev_px > 1e-9 else 0.0
            unrl_pnl = mv - cost_basis
            unrl_pct = (unrl_pnl / cost_basis) if cost_basis > 1e-9 else 0.0

            invested_mv += mv
            total_cost_basis += cost_basis
            total_day_pnl += day_pnl

            holdings_rows.append(
                {
                    "dataset_id": aid,
                    "name": ds_names.get(aid, aid.upper()),
                    "asset_class": pos.get("asset_class") or infer_asset_class(aid, ds_names.get(aid, "")),
                    "color": ASSET_COLOR_PALETTE[idx % len(ASSET_COLOR_PALETTE)],
                    "shares": round(shares, 4),
                    "avg_cost": round(avg_cost, 4),
                    "last_price": round(last_px, 4),
                    "prev_price": round(prev_px, 4),
                    "day_return": round(_safe_float(day_ret), 5),
                    "market_value": round(mv, 2),
                    "cost_basis": round(cost_basis, 2),
                    "day_pnl": round(day_pnl, 2),
                    "unrealized_pnl": round(unrl_pnl, 2),
                    "unrealized_pct": round(_safe_float(unrl_pct), 5),
                }
            )

        total_nav = invested_mv + cash
        prev_nav = max(1e-6, total_nav - total_day_pnl)
        day_pnl_pct = total_day_pnl / prev_nav if total_nav > 0 else 0.0
        total_unrealized_pnl = invested_mv - total_cost_basis
        total_unrealized_pct = total_unrealized_pnl / total_cost_basis if total_cost_basis > 1e-9 else 0.0
        cash_weight = cash / total_nav if total_nav > 1e-9 else 1.0

        # Weights & historical mark-to-market return series
        daily_cash_yield = max(0.0, float(cash_rate)) / 252.0
        bench_px = merged[benchmark_id].to_numpy(dtype=float)
        bench_rets = np.diff(bench_px) / np.maximum(bench_px[:-1], 1e-9)
        ret_dates = dates[1:]

        if held_ids and total_nav > 1e-9:
            asset_px_mat = np.column_stack([merged[aid].to_numpy(dtype=float) for aid in held_ids])
            asset_ret_mat = np.diff(asset_px_mat, axis=0) / np.maximum(asset_px_mat[:-1], 1e-9)
            w_actual = np.array([row["market_value"] / total_nav for row in holdings_rows], dtype=float)
            port_rets = asset_ret_mat @ w_actual + cash_weight * daily_cash_yield
        else:
            asset_ret_mat = np.zeros((max(1, n_days - 1), 0), dtype=float)
            w_actual = np.zeros(0, dtype=float)
            port_rets = np.full(max(1, n_days - 1), daily_cash_yield, dtype=float)

        # Equity curves scaled to end at actual Total NAV (or start at initial equivalent)
        eq_growth = np.concatenate([[1.0], np.cumprod(1.0 + port_rets)])
        scale_start = total_nav / max(eq_growth[-1], 1e-9)
        port_equity = eq_growth * scale_start
        port_dd = (port_equity / np.maximum.accumulate(port_equity)) - 1.0

        bench_growth = np.concatenate([[1.0], np.cumprod(1.0 + bench_rets)])
        bench_equity = bench_growth * scale_start
        bench_dd = (bench_equity / np.maximum.accumulate(bench_equity)) - 1.0
        rel_alpha = (port_equity / np.maximum(bench_equity, 1e-9)) - 1.0

        # Portfolio Performance & Risk Metrics
        n_ret = len(port_rets)
        years = max(n_ret / 252.0, 1e-6)
        cagr = float((eq_growth[-1]) ** (1.0 / years) - 1.0) if eq_growth[-1] > 0 else -1.0
        ann_vol = float(port_rets.std(ddof=1) * np.sqrt(252.0)) if n_ret > 1 else 0.0
        excess = port_rets - daily_cash_yield
        sharpe = float((excess.mean() * 252.0) / ann_vol) if ann_vol > 1e-9 else 0.0
        downside = excess[excess < 0]
        down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0)) if len(downside) > 0 else 0.0
        sortino = float((excess.mean() * 252.0) / down_vol) if down_vol > 1e-9 else 0.0
        max_dd = float(port_dd.min())
        calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

        bench_var = float(np.var(bench_rets, ddof=1)) if n_ret > 1 else 0.0
        cov_pb = float(np.cov(port_rets, bench_rets, ddof=1)[0, 1]) if n_ret > 1 else 0.0
        beta = cov_pb / bench_var if bench_var > 1e-12 else 0.0
        corr_bench = float(np.corrcoef(port_rets, bench_rets)[0, 1]) if n_ret > 1 and ann_vol > 1e-9 else 0.0

        # 1D and 21D Historical VaR / CVaR (95%)
        var_1d_95 = float(np.percentile(port_rets, 5)) if n_ret > 0 else 0.0
        tail_1d = port_rets[port_rets <= var_1d_95]
        cvar_1d_95 = float(tail_1d.mean()) if len(tail_1d) > 0 else var_1d_95
        if n_ret >= 25:
            roll_21 = pd.Series(1.0 + port_rets).rolling(21).apply(lambda x: float(np.prod(x) - 1.0), raw=True).dropna().to_numpy()
            var_21d_95 = float(np.percentile(roll_21, 5)) if len(roll_21) > 0 else var_1d_95 * np.sqrt(21.0)
            tail_21 = roll_21[roll_21 <= var_21d_95]
            cvar_21d_95 = float(tail_21.mean()) if len(tail_21) > 0 else var_21d_95
        else:
            var_21d_95 = var_1d_95 * math.sqrt(21.0)
            cvar_21d_95 = cvar_1d_95 * math.sqrt(21.0)

        # Component Risk Attribution (Marginal Vol & % Risk Share)
        risk_shares: List[float] = []
        asset_vols: List[float] = []
        if len(held_ids) > 0 and n_ret > 2:
            cov_mat = np.cov(asset_ret_mat, rowvar=False) * 252.0
            if cov_mat.ndim == 0:
                cov_mat = np.array([[float(cov_mat)]])
            asset_vols = [float(np.sqrt(max(cov_mat[i, i], 0.0))) for i in range(len(held_ids))]
            port_var_ann = float(w_actual @ cov_mat @ w_actual)
            port_vol_cov = math.sqrt(max(port_var_ann, 0.0))
            if port_vol_cov > 1e-9:
                mrc = (cov_mat @ w_actual) / port_vol_cov
                comp_risk = w_actual * mrc
                cr_sum = float(comp_risk.sum())
                risk_shares = [float(c / cr_sum) if cr_sum > 1e-12 else 0.0 for c in comp_risk]
                weighted_ind_vol = float(np.dot(w_actual, asset_vols))
                div_ratio = weighted_ind_vol / port_vol_cov
            else:
                risk_shares = [0.0 for _ in held_ids]
                div_ratio = 1.0
        else:
            risk_shares = [0.0 for _ in held_ids]
            asset_vols = [0.0 for _ in held_ids]
            div_ratio = 1.0

        # Effective N (1 / HHI across invested + cash weights)
        all_w = list(w_actual) + ([cash_weight] if cash_weight > 1e-6 else [])
        hhi = sum(w * w for w in all_w)
        effective_n = (1.0 / hhi) if hhi > 1e-9 else 0.0

        # Align Active Chain Regimes onto Portfolio Return Dates
        chain_date_to_state = dict(zip(active_chain.return_dates.tolist(), active_chain.state_sequence))
        current_regime = str(active_chain.metadata.get("current_state") or active_chain.state_names[-1])
        state_colors = {s.name: s.color for s in active_chain.states}
        aligned_regimes = [chain_date_to_state.get(d, current_regime) for d in ret_dates]

        # Per-Regime Performance Breakdown for THIS Portfolio
        regime_attribution: List[Dict[str, Any]] = []
        for st in active_chain.states:
            idx_mask = np.array([r == st.name for r in aligned_regimes], dtype=bool)
            sub_r = port_rets[idx_mask]
            cnt = int(idx_mask.sum())
            if cnt > 0:
                mean_d = float(sub_r.mean())
                ann_r = mean_d * 252.0
                vol_r = float(sub_r.std(ddof=1) * np.sqrt(252.0)) if cnt > 1 else 0.0
                win_r = float(np.mean(sub_r > 0))
                worst_d = float(sub_r.min())
                exp_21d = float((1.0 + mean_d) ** 21 - 1.0)
            else:
                mean_d = ann_r = vol_r = win_r = worst_d = exp_21d = 0.0
            regime_attribution.append(
                {
                    "regime": st.name,
                    "short_name": st.short_name,
                    "color": st.color,
                    "days": cnt,
                    "share": round(cnt / max(n_ret, 1), 4),
                    "mean_daily": round(_safe_float(mean_d), 6),
                    "ann_return": round(_safe_float(ann_r), 5),
                    "ann_vol": round(_safe_float(vol_r), 5),
                    "win_rate": round(_safe_float(win_r), 4),
                    "worst_day": round(_safe_float(worst_d), 5),
                    "expected_21d_return": round(_safe_float(exp_21d), 5),
                    "is_current": st.name == current_regime,
                }
            )

        cur_reg_row = next((r for r in regime_attribution if r["is_current"]), None)
        expected_21d_ret = cur_reg_row["expected_21d_return"] if cur_reg_row else 0.0
        stress_reg_row = regime_attribution[0] if regime_attribution else None
        stress_21d_impact = (stress_reg_row["expected_21d_return"] * total_nav) if stress_reg_row else 0.0

        # Regime-Optimal Target Weights & Executable Rebalance Ticket
        target_weights, target_cash_w = self._compute_regime_targets(
            asset_ret_mat,
            held_ids,
            aligned_regimes,
            current_regime,
            active_chain.state_names,
            engine,
        )

        rebalance_orders: List[Dict[str, Any]] = []
        total_turnover_notional = 0.0
        for i, row in enumerate(holdings_rows):
            aid = row["dataset_id"]
            act_w = row["market_value"] / total_nav if total_nav > 1e-9 else 0.0
            tgt_w = target_weights.get(aid, 0.0)
            drift = act_w - tgt_w
            row["weight"] = round(_safe_float(act_w), 5)
            row["target_weight"] = round(_safe_float(tgt_w), 5)
            row["drift"] = round(_safe_float(drift), 5)
            row["risk_contribution"] = round(_safe_float(risk_shares[i] if i < len(risk_shares) else 0.0), 5)
            row["ann_vol"] = round(_safe_float(asset_vols[i] if i < len(asset_vols) else 0.0), 5)

            delta_val = (tgt_w - act_w) * total_nav
            delta_shares = delta_val / max(row["last_price"], 1e-6)
            if abs(delta_val) >= 25.0:
                total_turnover_notional += abs(delta_val)
                rebalance_orders.append(
                    {
                        "dataset_id": aid,
                        "name": row["name"],
                        "side": "BUY" if delta_val > 0 else "SELL",
                        "shares": round(abs(delta_shares), 4),
                        "price": row["last_price"],
                        "notional": round(abs(delta_val), 2),
                        "current_weight": round(act_w, 4),
                        "target_weight": round(tgt_w, 4),
                        "drift": round(drift, 4),
                    }
                )

        est_turnover = (0.5 * total_turnover_notional / total_nav) if total_nav > 1e-9 else 0.0
        est_slippage = total_turnover_notional * 0.0005  # 5 bps

        # Asset-Class Breakdown
        class_totals: Dict[str, float] = {}
        for row in holdings_rows:
            c_name = row["asset_class"]
            class_totals[c_name] = class_totals.get(c_name, 0.0) + row["market_value"]
        if cash > 0.01:
            class_totals["Cash & T-Bills"] = cash
        asset_class_breakdown = [
            {
                "asset_class": cname,
                "market_value": round(val, 2),
                "weight": round(val / total_nav if total_nav > 1e-9 else 0.0, 5),
            }
            for cname, val in sorted(class_totals.items(), key=lambda kv: kv[1], reverse=True)
        ]

        # Downsample chart series slightly if huge? 2515 points is fine, keep max ~500 points for crisp UI rendering
        step = max(1, len(dates) // 520)
        idx_pts = list(range(0, len(dates), step))
        if idx_pts[-1] != len(dates) - 1:
            idx_pts.append(len(dates) - 1)

        chart_dates = [dates[i] for i in idx_pts]
        chart_port_eq = [round(_safe_float(port_equity[i]), 2) for i in idx_pts]
        chart_bench_eq = [round(_safe_float(bench_equity[i]), 2) for i in idx_pts]
        chart_port_dd = [round(_safe_float(port_dd[i] * 100.0), 3) for i in idx_pts]
        chart_bench_dd = [round(_safe_float(bench_dd[i] * 100.0), 3) for i in idx_pts]
        chart_rel_alpha = [round(_safe_float(rel_alpha[i] * 100.0), 3) for i in idx_pts]
        chart_regimes = [
            aligned_regimes[min(i, len(aligned_regimes) - 1)] if aligned_regimes else current_regime for i in idx_pts
        ]
        chart_regime_colors = [state_colors.get(r, "#38bdf8") for r in chart_regimes]

        return {
            "portfolio": {
                "id": pf["id"],
                "name": pf["name"],
                "cash": round(cash, 2),
                "cash_weight": round(_safe_float(cash_weight), 5),
                "target_cash_weight": round(_safe_float(target_cash_w), 5),
                "benchmark_id": benchmark_id,
                "benchmark_name": ds_names.get(benchmark_id, benchmark_id.upper()),
                "target_engine": engine,
                "as_of_date": latest_date,
                "window_start": dates[0],
                "window_days": n_days,
            },
            "summary": {
                "total_nav": round(total_nav, 2),
                "invested_value": round(invested_mv, 2),
                "cash": round(cash, 2),
                "cash_weight": round(_safe_float(cash_weight), 5),
                "cost_basis": round(total_cost_basis, 2),
                "day_pnl": round(total_day_pnl, 2),
                "day_pnl_pct": round(_safe_float(day_pnl_pct), 5),
                "unrealized_pnl": round(total_unrealized_pnl, 2),
                "unrealized_pnl_pct": round(_safe_float(total_unrealized_pct), 5),
                "cagr": round(_safe_float(cagr), 5),
                "annualized_volatility": round(_safe_float(ann_vol), 5),
                "sharpe": round(_safe_float(sharpe), 3),
                "sortino": round(_safe_float(sortino), 3),
                "max_drawdown": round(_safe_float(max_dd), 5),
                "calmar": round(_safe_float(calmar), 3),
                "beta": round(_safe_float(beta), 3),
                "benchmark_corr": round(_safe_float(corr_bench), 3),
                "var_1d_95": round(_safe_float(var_1d_95), 5),
                "cvar_1d_95": round(_safe_float(cvar_1d_95), 5),
                "var_21d_95": round(_safe_float(var_21d_95), 5),
                "cvar_21d_95": round(_safe_float(cvar_21d_95), 5),
                "var_21d_95_dollars": round(_safe_float(var_21d_95 * total_nav), 2),
                "effective_n": round(_safe_float(effective_n), 2),
                "diversification_ratio": round(_safe_float(div_ratio), 3),
                "current_regime": current_regime,
                "current_regime_color": state_colors.get(current_regime, "#38bdf8"),
                "expected_21d_return": round(_safe_float(expected_21d_ret), 5),
                "stress_regime_name": stress_reg_row["regime"] if stress_reg_row else current_regime,
                "stress_21d_dollars": round(_safe_float(stress_21d_impact), 2),
            },
            "holdings": holdings_rows,
            "asset_classes": asset_class_breakdown,
            "regime_attribution": regime_attribution,
            "rebalance_ticket": {
                "engine": engine,
                "current_regime": current_regime,
                "orders": rebalance_orders,
                "order_count": len(rebalance_orders),
                "target_cash_weight": round(_safe_float(target_cash_w), 5),
                "target_cash_dollars": round(target_cash_w * total_nav, 2),
                "estimated_turnover": round(_safe_float(est_turnover), 4),
                "estimated_slippage_dollars": round(_safe_float(est_slippage), 2),
            },
            "series": {
                "dates": chart_dates,
                "portfolio_equity": chart_port_eq,
                "benchmark_equity": chart_bench_eq,
                "portfolio_drawdown": chart_port_dd,
                "benchmark_drawdown": chart_bench_dd,
                "relative_alpha": chart_rel_alpha,
                "regimes": chart_regimes,
                "regime_colors": chart_regime_colors,
            },
            "transactions": pf["transactions"],
            "templates": [
                {"id": tid, "name": t["name"], "description": t["description"]}
                for tid, t in PORTFOLIO_TEMPLATES.items()
            ],
        }

    def execute_rebalance_ticket(
        self,
        portfolio_id: int,
        available_datasets: Dict[str, Tuple[pd.DataFrame, str]],
        active_chain: MarkovChain,
        target_engine_override: Optional[str] = None,
        slippage_bps: float = 5.0,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        """Execute the regime-optimal rebalance orders and persist updated shares, cash & blotter."""
        analysis = self.analyze_portfolio(
            portfolio_id=portfolio_id,
            available_datasets=available_datasets,
            active_chain=active_chain,
            target_engine_override=target_engine_override,
            workspace_id=workspace_id,
        )
        ticket = analysis["rebalance_ticket"]
        orders = ticket["orders"]
        total_nav = float(analysis["summary"]["total_nav"])
        as_of = analysis["portfolio"]["as_of_date"]
        slip_rate = max(0.0, float(slippage_bps)) / 10000.0
        now = time.time()

        if not orders:
            return {"executed": False, "orders_filled": 0, "reason": "Portfolio is already aligned with regime targets.", "analysis": analysis}

        holdings_by_id = {h["dataset_id"]: h for h in analysis["holdings"]}
        new_cash = float(analysis["portfolio"]["cash"])
        slippage_paid = 0.0

        with self._lock:
            with self._connect() as conn:
                for order in orders:
                    aid = order["dataset_id"]
                    h = holdings_by_id[aid]
                    side = order["side"]
                    qty = float(order["shares"])
                    ref_px = float(order["price"])
                    fill_px = ref_px * (1.0 + slip_rate) if side == "BUY" else ref_px * (1.0 - slip_rate)
                    notional = qty * fill_px
                    slippage_paid += qty * ref_px * slip_rate

                    cur_shares = float(h["shares"])
                    cur_cost = float(h["avg_cost"])
                    if side == "BUY":
                        next_shares = cur_shares + qty
                        next_cost = ((cur_shares * cur_cost) + notional) / max(next_shares, 1e-9)
                        new_cash -= notional
                    else:
                        next_shares = max(0.0, cur_shares - qty)
                        next_cost = cur_cost
                        new_cash += notional

                    if next_shares <= 1e-5:
                        conn.execute(
                            "DELETE FROM portfolio_positions WHERE portfolio_id = ? AND dataset_id = ?",
                            (int(portfolio_id), aid),
                        )
                    else:
                        conn.execute(
                            "UPDATE portfolio_positions SET shares = ?, avg_cost = ?, updated_at = ? WHERE portfolio_id = ? AND dataset_id = ?",
                            (round(next_shares, 4), round(next_cost, 4), now, int(portfolio_id), aid),
                        )
                    conn.execute(
                        """
                        INSERT INTO portfolio_transactions
                        (portfolio_id, trade_date, dataset_id, side, shares, price, notional, note, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(portfolio_id),
                            as_of,
                            aid,
                            side,
                            round(qty, 4),
                            round(fill_px, 4),
                            round(notional, 2),
                            f"Regime rebalance ({ticket['engine']} · {ticket['current_regime']})",
                            now,
                        ),
                    )

                new_cash = max(0.0, round(new_cash, 2))
                conn.execute(
                    "UPDATE user_portfolios SET cash = ?, target_engine = ?, updated_at = ? WHERE id = ?",
                    (new_cash, ticket["engine"], now, int(portfolio_id)),
                )

        refreshed = self.analyze_portfolio(
            portfolio_id=portfolio_id,
            available_datasets=available_datasets,
            active_chain=active_chain,
            target_engine_override=ticket["engine"],
            workspace_id=workspace_id,
        )
        return {
            "executed": True,
            "orders_filled": len(orders),
            "slippage_dollars": round(slippage_paid, 2),
            "prior_nav": round(total_nav, 2),
            "post_nav": refreshed["summary"]["total_nav"],
            "analysis": refreshed,
        }
