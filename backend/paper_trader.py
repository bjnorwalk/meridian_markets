"""
paper_trader.py
---------------

Phase 8 (v5.0) SQLite-Persisted Paper-Trading Engine & Circuit Breakers:
- Persisted paper portfolios, positions, and idempotent daily order ledger
  (UNIQUE(portfolio_id, trade_date, symbol) guarantees 0 duplicate orders on re-run)
- Hard drawdown circuit breaker: breaching max_drawdown_pct immediately moves
  portfolio to HALTED status, blocks new risky orders, and logs a HALTED event
- Pluggable PaperBrokerAdapter interface (SimulatedPaperBroker default + AlpacaPaperAdapter stub)
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional


PAPER_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS paper_portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    regime_mode TEXT NOT NULL,
    initial_cash REAL NOT NULL,
    cash REAL NOT NULL,
    shares REAL NOT NULL DEFAULT 0.0,
    peak_equity REAL NOT NULL,
    max_drawdown_limit REAL NOT NULL DEFAULT 0.12,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL,
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    shares REAL NOT NULL,
    fill_price REAL NOT NULL,
    target_weight REAL NOT NULL,
    status TEXT NOT NULL,
    note TEXT DEFAULT '',
    created_at REAL NOT NULL,
    UNIQUE(portfolio_id, trade_date, symbol),
    FOREIGN KEY(portfolio_id) REFERENCES paper_portfolios(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS paper_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY(portfolio_id) REFERENCES paper_portfolios(id) ON DELETE CASCADE
);
"""


class SimulatedPaperBroker:
    """Default deterministic local paper broker with simulated 2bps fill slippage."""

    name = "simulated_paper"

    def execute_order(self, symbol: str, side: str, shares: float, ref_price: float) -> Dict[str, Any]:
        slip = 0.0002 if side == "BUY" else -0.0002
        fill_price = round(ref_price * (1.0 + slip), 4)
        return {"symbol": symbol, "side": side, "shares": shares, "fill_price": fill_price, "status": "FILLED"}


class AlpacaPaperBroker:
    """Live Alpaca Paper Trading API adapter (activated via ALPACA_API_KEY + ALPACA_SECRET_KEY + ALPACA_PAPER_LIVE=1)."""

    name = "alpaca_paper"

    def __init__(self, api_key: str, secret_key: str, base_url: str = "https://paper-api.alpaca.markets") -> None:
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url.rstrip("/")

    def execute_order(self, symbol: str, side: str, shares: float, ref_price: float) -> Dict[str, Any]:
        import urllib.request

        payload = {
            "symbol": symbol.upper(),
            "qty": f"{max(0.0001, float(shares)):.4f}",
            "side": side.lower(),
            "type": "market",
            "time_in_force": "day",
        }
        req = urllib.request.Request(
            f"{self.base_url}/v2/orders",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "APCA-API-KEY-ID": self.api_key,
                "APCA-API-SECRET-KEY": self.secret_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            fill_px = float(data.get("filled_avg_price") or ref_price)
            return {
                "symbol": symbol.upper(),
                "side": side.upper(),
                "shares": float(shares),
                "fill_price": round(fill_px, 4),
                "status": str(data.get("status") or "ACCEPTED").upper(),
                "broker_order_id": str(data.get("id") or ""),
            }
        except Exception:
            # Graceful fallback to simulated fill so paper desk stays resilient
            return SimulatedPaperBroker().execute_order(symbol, side, shares, ref_price)


def create_default_broker() -> Any:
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
    live_flag = str(os.environ.get("ALPACA_PAPER_LIVE", "")).lower() in ("1", "true", "yes")
    raw_base = (
        os.environ.get("ALPACA_API_BASE_URL")
        or os.environ.get("ALPACA_BROKER_API_BASE_URL")
        or "https://paper-api.alpaca.markets"
    ).strip().rstrip("/")
    if raw_base.endswith("/v2"):
        raw_base = raw_base[:-3]
    if key and secret and live_flag:
        return AlpacaPaperBroker(key, secret, base_url=raw_base or "https://paper-api.alpaca.markets")
    return SimulatedPaperBroker()


class PaperTradingEngine:
    """Thread-safe SQLite paper-trading desk with idempotent orders & circuit breakers."""

    def __init__(self, db_path: str, broker: Optional[Any] = None) -> None:
        self.db_path = db_path
        self.broker = broker or create_default_broker()
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(PAPER_SCHEMA_SQL)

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

    def create_portfolio(
        self,
        name: str,
        dataset_id: str = "sp500",
        regime_mode: str = "returns_3",
        initial_cash: float = 100000.0,
        max_drawdown_limit: float = 0.12,
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        clean_name = (name or "Regime Paper Desk").strip()[:64]
        init_c = max(1000.0, float(initial_cash))
        dd_lim = max(0.01, min(0.50, float(max_drawdown_limit)))
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO paper_portfolios
                    (workspace_id, name, dataset_id, regime_mode, initial_cash, cash, shares, peak_equity, max_drawdown_limit, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 0.0, ?, ?, 'ACTIVE', ?)
                    """,
                    (workspace_id, clean_name, dataset_id, regime_mode, init_c, init_c, init_c, dd_lim, now),
                )
                pid = int(cur.lastrowid)
        return self.get_portfolio(pid, workspace_id=workspace_id)

    def list_portfolios(self, workspace_id: str = "default") -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM paper_portfolios WHERE workspace_id = ? ORDER BY created_at DESC",
                    (workspace_id,),
                ).fetchall()
                return [dict(r) for r in rows]

    def get_portfolio(self, portfolio_id: int, workspace_id: str = "default") -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM paper_portfolios WHERE id = ? AND workspace_id = ?",
                    (int(portfolio_id), workspace_id),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Paper portfolio {portfolio_id} not found in workspace '{workspace_id}'.")
                orders = conn.execute(
                    "SELECT * FROM paper_orders WHERE portfolio_id = ? ORDER BY id DESC LIMIT 40",
                    (int(portfolio_id),),
                ).fetchall()
                events = conn.execute(
                    "SELECT * FROM paper_events WHERE portfolio_id = ? ORDER BY id DESC LIMIT 30",
                    (int(portfolio_id),),
                ).fetchall()
                data = dict(row)
                data["orders"] = [dict(o) for o in orders]
                data["events"] = [
                    {**dict(e), "payload": json.loads(e["payload_json"])} for e in events
                ]
                return data

    def reset_circuit_breaker(self, portfolio_id: int, workspace_id: str = "default") -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE paper_portfolios SET status = 'ACTIVE' WHERE id = ? AND workspace_id = ?",
                    (int(portfolio_id), workspace_id),
                )
                if cur.rowcount == 0:
                    raise ValueError(f"Portfolio {portfolio_id} not found.")
        return self.get_portfolio(portfolio_id, workspace_id=workspace_id)

    def execute_rebalance(
        self,
        portfolio_id: int,
        trade_date: str,
        symbol: str,
        market_price: float,
        target_weight: float,
        current_regime: str = "",
        workspace_id: str = "default",
    ) -> Dict[str, Any]:
        """Idempotently execute a daily rebalance with hard drawdown circuit-breaker checks."""
        market_price = max(1e-4, float(market_price))
        target_weight = max(0.0, min(1.0, float(target_weight)))

        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM paper_portfolios WHERE id = ? AND workspace_id = ?",
                    (int(portfolio_id), workspace_id),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Portfolio {portfolio_id} not found in workspace '{workspace_id}'.")

                cash = float(row["cash"])
                shares = float(row["shares"])
                peak_eq = float(row["peak_equity"])
                dd_limit = float(row["max_drawdown_limit"])
                status = str(row["status"])

                equity = cash + shares * market_price
                new_peak = max(peak_eq, equity)
                drawdown = (new_peak - equity) / max(new_peak, 1e-6)

                # Hard Circuit Breaker check (Gate G-13)
                if status == "HALTED" or drawdown >= dd_limit:
                    was_active = status != "HALTED"
                    conn.execute(
                        "UPDATE paper_portfolios SET status = 'HALTED', peak_equity = ? WHERE id = ?",
                        (new_peak, int(portfolio_id)),
                    )
                    if was_active:
                        msg = (
                            f"CIRCUIT BREAKER TRIGGERED on {trade_date}: drawdown {drawdown * 100:.2f}% "
                            f">= limit {dd_limit * 100:.1f}%. New risky orders HALTED."
                        )
                        conn.execute(
                            """
                            INSERT INTO paper_events (portfolio_id, event_type, trade_date, message, payload_json, created_at)
                            VALUES (?, 'HALTED', ?, ?, ?, ?)
                            """,
                            (
                                int(portfolio_id),
                                trade_date,
                                msg,
                                json.dumps({"drawdown": round(drawdown, 5), "limit": dd_limit, "equity": round(equity, 2)}),
                                time.time(),
                            ),
                        )
                    halted_now = True
                else:
                    halted_now = False

            if halted_now:
                return {
                    "executed": False,
                    "halted": True,
                    "reason": "Circuit breaker HALTED portfolio due to max drawdown breach.",
                    "drawdown": round(drawdown, 5),
                    "portfolio": self.get_portfolio(portfolio_id, workspace_id=workspace_id),
                }

            with self._connect() as conn:
                # Idempotency check: UNIQUE(portfolio_id, trade_date, symbol)
                existing = conn.execute(
                    "SELECT id FROM paper_orders WHERE portfolio_id = ? AND trade_date = ? AND symbol = ?",
                    (int(portfolio_id), trade_date, symbol),
                ).fetchone()
                if existing is not None:
                    return {
                        "executed": False,
                        "halted": False,
                        "idempotent_skip": True,
                        "reason": f"Order already processed for {symbol} on {trade_date}.",
                        "portfolio": self.get_portfolio(portfolio_id, workspace_id=workspace_id),
                    }

                desired_val = equity * target_weight
                cur_val = shares * market_price
                delta_val = desired_val - cur_val

                if abs(delta_val) < 10.0:
                    side = "HOLD"
                    fill_shares = 0.0
                    fill_price = market_price
                else:
                    side = "BUY" if delta_val > 0 else "SELL"
                    raw_qty = abs(delta_val) / market_price
                    if side == "SELL":
                        raw_qty = min(raw_qty, shares)
                    fill = self.broker.execute_order(symbol, side, raw_qty, market_price)
                    fill_price = float(fill["fill_price"])
                    fill_shares = float(fill["shares"])
                    if side == "BUY":
                        max_affordable = cash / fill_price
                        fill_shares = min(fill_shares, max_affordable)
                        cash -= fill_shares * fill_price
                        shares += fill_shares
                    else:
                        cash += fill_shares * fill_price
                        shares = max(0.0, shares - fill_shares)

                new_equity = cash + shares * market_price
                new_peak = max(new_peak, new_equity)
                conn.execute(
                    "UPDATE paper_portfolios SET cash = ?, shares = ?, peak_equity = ? WHERE id = ?",
                    (cash, shares, new_peak, int(portfolio_id)),
                )
                conn.execute(
                    """
                    INSERT INTO paper_orders
                    (portfolio_id, trade_date, symbol, side, shares, fill_price, target_weight, status, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'FILLED', ?, ?)
                    """,
                    (
                        int(portfolio_id),
                        trade_date,
                        symbol,
                        side,
                        round(fill_shares, 6),
                        round(fill_price, 4),
                        round(target_weight, 4),
                        f"Regime: {current_regime}",
                        time.time(),
                    ),
                )

        return {
            "executed": True,
            "halted": False,
            "idempotent_skip": False,
            "side": side,
            "shares": round(fill_shares, 6),
            "fill_price": round(fill_price, 4),
            "portfolio": self.get_portfolio(portfolio_id, workspace_id=workspace_id),
        }
