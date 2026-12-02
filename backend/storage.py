"""
storage.py
----------

Phase 4 SQLite Persistence Layer for:
- Uploaded & fetched datasets (CSV text + metadata)
- Saved quantitative experiments (parameters + summary metrics)
- Alert rules & idempotent alert event logs (UNIQUE(rule_id, eval_date))
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    csv_text TEXT NOT NULL,
    rows INTEGER NOT NULL,
    min_date TEXT NOT NULL,
    max_date TEXT NOT NULL,
    latest_close REAL NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    notes TEXT DEFAULT '',
    params_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    regime_mode TEXT NOT NULL,
    condition_type TEXT NOT NULL,
    threshold_value REAL NOT NULL,
    webhook_url TEXT DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id INTEGER NOT NULL,
    rule_name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    eval_date TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    triggered_at REAL NOT NULL,
    UNIQUE(rule_id, eval_date),
    FOREIGN KEY(rule_id) REFERENCES alert_rules(id) ON DELETE CASCADE
);
"""


class TerminalStorage:
    """Thread-safe SQLite store for datasets, experiments, and alerts."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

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

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)

    # ---------------- Datasets ----------------
    def save_dataset(
        self,
        dataset_id: str,
        name: str,
        source: str,
        csv_text: str,
        rows: int,
        min_date: str,
        max_date: str,
        latest_close: float,
    ) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO datasets
                    (id, name, source, csv_text, rows, min_date, max_date, latest_close, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (dataset_id, name, source, csv_text, rows, min_date, max_date, latest_close, time.time()),
                )

    def load_persisted_datasets(self) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM datasets ORDER BY created_at ASC").fetchall()
                return [dict(r) for r in rows]

    # ---------------- Experiments ----------------
    def save_experiment(
        self,
        name: str,
        params: Dict[str, Any],
        metrics: Dict[str, Any],
        notes: str = "",
    ) -> Dict[str, Any]:
        clean_name = (name or "").strip() or f"Run {time.strftime('%Y-%m-%d %H:%M')}"
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO experiments (name, notes, params_json, metrics_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (clean_name[:80], (notes or "")[:300], json.dumps(params), json.dumps(metrics), now),
                )
                exp_id = int(cur.lastrowid)
        return {
            "id": exp_id,
            "name": clean_name[:80],
            "notes": (notes or "")[:300],
            "params": params,
            "metrics": metrics,
            "created_at": now,
        }

    def list_experiments(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "name": r["name"],
                        "notes": r["notes"],
                        "params": json.loads(r["params_json"]),
                        "metrics": json.loads(r["metrics_json"]),
                        "created_at": float(r["created_at"]),
                    }
                    for r in rows
                ]

    def delete_experiment(self, exp_id: int) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM experiments WHERE id = ?", (int(exp_id),))
                return cur.rowcount > 0

    # ---------------- Alert Rules & Events ----------------
    def create_alert_rule(
        self,
        name: str,
        dataset_id: str,
        regime_mode: str,
        condition_type: str,
        threshold_value: float = 1.0,
        webhook_url: str = "",
    ) -> Dict[str, Any]:
        allowed = {"regime_flip", "streak_gte", "entropy_gte", "drawdown_lte"}
        if condition_type not in allowed:
            raise ValueError(f"Unsupported condition_type '{condition_type}'. Allowed: {sorted(allowed)}")
        clean_name = (name or f"{dataset_id} {condition_type}").strip()[:80]
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO alert_rules
                    (name, dataset_id, regime_mode, condition_type, threshold_value, webhook_url, enabled, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (clean_name, dataset_id, regime_mode, condition_type, float(threshold_value), webhook_url or "", now),
                )
                rule_id = int(cur.lastrowid)
        return {
            "id": rule_id,
            "name": clean_name,
            "dataset_id": dataset_id,
            "regime_mode": regime_mode,
            "condition_type": condition_type,
            "threshold_value": float(threshold_value),
            "webhook_url": webhook_url or "",
            "enabled": True,
            "created_at": now,
        }

    def list_alert_rules(self) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM alert_rules ORDER BY created_at DESC").fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "name": r["name"],
                        "dataset_id": r["dataset_id"],
                        "regime_mode": r["regime_mode"],
                        "condition_type": r["condition_type"],
                        "threshold_value": float(r["threshold_value"]),
                        "webhook_url": r["webhook_url"],
                        "enabled": bool(r["enabled"]),
                        "created_at": float(r["created_at"]),
                    }
                    for r in rows
                ]

    def delete_alert_rule(self, rule_id: int) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM alert_rules WHERE id = ?", (int(rule_id),))
                return cur.rowcount > 0

    def record_alert_event(
        self,
        rule_id: int,
        rule_name: str,
        dataset_id: str,
        eval_date: str,
        message: str,
        payload: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Idempotently record an alert event (returns None if already recorded for (rule_id, eval_date))."""
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO alert_events
                    (rule_id, rule_name, dataset_id, eval_date, message, payload_json, triggered_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (int(rule_id), rule_name, dataset_id, eval_date, message, json.dumps(payload), now),
                )
                if cur.rowcount == 0:
                    return None
                return {
                    "id": int(cur.lastrowid),
                    "rule_id": int(rule_id),
                    "rule_name": rule_name,
                    "dataset_id": dataset_id,
                    "eval_date": eval_date,
                    "message": message,
                    "payload": payload,
                    "triggered_at": now,
                }

    def list_alert_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM alert_events ORDER BY triggered_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "rule_id": int(r["rule_id"]),
                        "rule_name": r["rule_name"],
                        "dataset_id": r["dataset_id"],
                        "eval_date": r["eval_date"],
                        "message": r["message"],
                        "payload": json.loads(r["payload_json"]),
                        "triggered_at": float(r["triggered_at"]),
                    }
                    for r in rows
                ]
