"""
test_phase15_postgres_cache_pwa.py
----------------------------------
Phase 15 (v13.0) Gate G-23 & Gate G-24 verification:
- Gate G-23: Dual SQLite + PostgreSQL adapter (DATABASE_URL) dialect translation,
  full multi-manager lifecycle & zero data loss across simulated container restart,
  plus PersistentKVCache sharing live quotes across restarts.
- Gate G-24: Valid PWA manifest.json, Service Worker sw.js, vector icon, and mobile nav assets.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRONTEND_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from auth_workspaces import WorkspaceAuthManager  # noqa: E402
from briefings_and_shares import BriefingAndShareManager  # noqa: E402
from db_adapter import (  # noqa: E402
    PersistentKVCache,
    get_database_status,
    normalize_postgres_url,
    resolve_database_target,
    set_postgres_connector_for_testing,
    translate_ddl_to_postgres,
    translate_dml_to_postgres,
)
from market_context import MarketContextManager  # noqa: E402
from paper_trader import PaperTradingEngine  # noqa: E402
from portfolio_manager import PortfolioManager  # noqa: E402
from realtime_providers import SharedQuoteCache  # noqa: E402
from storage import TerminalStorage  # noqa: E402
from user_auth import UserAuthManager  # noqa: E402


class _MockPostgresCursor:
    """Executes translated PostgreSQL SQL (including ON CONFLICT & RETURNING id) over a persistent SQLite file."""

    def __init__(self, sq_conn: sqlite3.Connection) -> None:
        self._sq = sq_conn
        self._cur = sq_conn.cursor()

    @property
    def description(self):
        return self._cur.description

    @property
    def rowcount(self):
        return self._cur.rowcount

    def execute(self, pg_sql: str, params=None) -> None:
        # Verify caller truly sent PostgreSQL dialect (no raw SQLite AUTOINCREMENT or unescaped ?)
        assert "AUTOINCREMENT" not in pg_sql.upper(), f"Untranslated AUTOINCREMENT in: {pg_sql}"
        assert "INSERT OR " not in pg_sql.upper(), f"Untranslated INSERT OR in: {pg_sql}"

        # Reverse only PostgreSQL-only syntax back to SQLite 3.45+ (which supports ON CONFLICT + RETURNING natively!)
        sql = re.sub(r"\bSERIAL\s+PRIMARY\s+KEY\b", "INTEGER PRIMARY KEY AUTOINCREMENT", pg_sql, flags=re.IGNORECASE)
        sql = re.sub(r"\bDOUBLE\s+PRECISION\b", "REAL", sql, flags=re.IGNORECASE)
        sql = sql.replace("%s", "?").replace("%%", "%")
        if params is not None:
            self._cur.execute(sql, tuple(params))
        else:
            self._cur.execute(sql)

    def fetchone(self):
        return self._cur.fetchone()

    def fetchall(self):
        return self._cur.fetchall()


class _MockPostgresConn:
    def __init__(self, backing_file: str) -> None:
        self._sq = sqlite3.connect(backing_file, check_same_thread=False)
        self._sq.execute("PRAGMA foreign_keys = ON;")

    def cursor(self) -> _MockPostgresCursor:
        return _MockPostgresCursor(self._sq)

    def commit(self) -> None:
        self._sq.commit()

    def rollback(self) -> None:
        self._sq.rollback()

    def close(self) -> None:
        self._sq.close()


class TestPhase15PostgresCacheAndPwa(unittest.TestCase):
    def test_database_target_precedence_and_dialect_translation(self) -> None:
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": "postgres://user:pass@pg.railway.internal:5432/railway",
                "REGIME_DB_PATH": "/tmp/should_be_ignored.db",
                "DATA_DIR": "/data",
            },
            clear=True,
        ):
            target = resolve_database_target()
            self.assertEqual(target, "postgresql://user:pass@pg.railway.internal:5432/railway")
            status = get_database_status(target)
            self.assertEqual(status["engine"], "postgresql")
            self.assertTrue(status["database_url_configured"])

        with patch.dict(os.environ, {"DATA_DIR": "/mnt/railway_vol"}, clear=True):
            target2 = resolve_database_target()
            self.assertTrue(target2.endswith("regime_terminal.db"))
            self.assertIn("railway_vol", target2)
            self.assertEqual(get_database_status(target2)["engine"], "sqlite")

        self.assertEqual(normalize_postgres_url("postgres://a:b@h/d"), "postgresql://a:b@h/d")

        # DDL translation
        ddls = translate_ddl_to_postgres(
            "CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY AUTOINCREMENT, x REAL NOT NULL);"
        )
        self.assertEqual(len(ddls), 1)
        self.assertIn("SERIAL PRIMARY KEY", ddls[0])
        self.assertIn("DOUBLE PRECISION", ddls[0])

        # DML translation: literal '?' preserved, bind '?' -> '%s', INSERT OR REPLACE -> ON CONFLICT
        pg1, ret1 = translate_dml_to_postgres(
            "INSERT INTO users (email, display_name) VALUES (?, 'who?')"
        )
        self.assertTrue(ret1)
        self.assertIn("VALUES (%s, 'who?') RETURNING id", pg1)

        pg2, ret2 = translate_dml_to_postgres(
            "INSERT OR REPLACE INTO briefing_config (key, value) VALUES ('share_hmac_secret', ?)"
        )
        self.assertFalse(ret2)
        self.assertIn("ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", pg2)
        self.assertIn("VALUES ('share_hmac_secret', %s)", pg2)

        pg3, ret3 = translate_dml_to_postgres(
            "INSERT OR IGNORE INTO alert_events (rule_id, eval_date) VALUES (?, ?)"
        )
        self.assertTrue(ret3)
        self.assertIn("ON CONFLICT DO NOTHING RETURNING id", pg3)

    def test_gate_g23_postgres_full_lifecycle_and_restart_zero_data_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backing = os.path.join(tmp, "mock_pg_cluster.sqlite")
            dsn = "postgresql://regime:secret@pg.internal:5432/regime_prod"

            set_postgres_connector_for_testing(lambda _dsn: _MockPostgresConn(backing))
            try:
                # Boot #1: Write user, portfolio, position, transaction, watchlist, channel, share & cached quote
                storage1 = TerminalStorage(dsn)
                users1 = UserAuthManager(dsn)
                ws1 = WorkspaceAuthManager(dsn)
                pf1 = PortfolioManager(dsn)
                paper1 = PaperTradingEngine(dsn)
                ctx1 = MarketContextManager(dsn)
                br1 = BriefingAndShareManager(dsn)
                kv1 = PersistentKVCache(dsn)

                reg = users1.register("founder@regime.app", "QuantPass123!", "Founder")
                ws_id = reg["user"]["workspace_id"]
                token = reg["session_token"]

                p = pf1.create_portfolio(name="PG Persistent Core", initial_capital=75000.0, template_id=None, workspace_id=ws_id)
                pf1.upsert_position(p["id"], "sp500", shares=12.5, avg_cost=550.0, trade_date="2026-06-01", workspace_id=ws_id)
                pf1.add_transaction(p["id"], "DIVIDEND", "2026-09-15", 142.50, dataset_id="sp500", note="Q3 Div", workspace_id=ws_id)
                ctx1.add_symbol("NVDA", "NVIDIA", workspace_id=ws_id)
                ch = br1.create_channel(ws_id, "Ops Digest", "digest", "in-app")
                share = br1.create_share_snapshot(ws_id, "PG Share Brief", "regime_brief", {"weather": {"weather": "Clear Skies"}})
                exp = storage1.save_experiment("PG Exp", {"mode": "hmm_3"}, {"sharpe": 1.42})
                pp = paper1.create_portfolio("PG Paper", workspace_id=ws_id)
                ws_created = ws1.create_workspace("desk_alpha", "Alpha Desk")

                cache1 = SharedQuoteCache(persistent_store=kv1)
                cache1.set("quote:NVDA", {"symbol": "NVDA", "price": 144.25, "source": "alpaca:iex"}, ttl_seconds=120.0)

                # Simulated container restart: destroy all in-memory objects and reconnect cleanly to same DATABASE_URL
                del storage1, users1, ws1, pf1, paper1, ctx1, br1, kv1, cache1

                storage2 = TerminalStorage(dsn)
                users2 = UserAuthManager(dsn)
                ws2 = WorkspaceAuthManager(dsn)
                pf2 = PortfolioManager(dsn)
                paper2 = PaperTradingEngine(dsn)
                ctx2 = MarketContextManager(dsn)
                br2 = BriefingAndShareManager(dsn)
                kv2 = PersistentKVCache(dsn)

                # Gate G-23 assertions: 0 data loss across restart across every single table!
                resolved_user = users2.resolve_session(token)
                self.assertIsNotNone(resolved_user)
                self.assertEqual(resolved_user["email"], "founder@regime.app")

                pfs_after = pf2.list_portfolios(workspace_id=ws_id)
                self.assertEqual(len(pfs_after), 1)
                self.assertEqual(pfs_after[0]["name"], "PG Persistent Core")
                raw_pf = pf2.get_portfolio_raw(p["id"], workspace_id=ws_id)
                self.assertEqual(len(raw_pf["positions"]), 1)
                self.assertAlmostEqual(raw_pf["positions"][0]["shares"], 12.5, places=4)
                txns = pf2.list_transactions(p["id"], workspace_id=ws_id)
                self.assertTrue(any(t["side"] == "DIVIDEND" and abs(t["notional"] - 142.5) < 0.01 for t in txns))

                wl = ctx2.list_watchlist_raw(workspace_id=ws_id)
                self.assertTrue(any(w["symbol"] == "NVDA" for w in wl))

                chs = br2.list_channels(ws_id)
                self.assertEqual(len(chs), 1)
                self.assertEqual(chs[0]["id"], ch["id"])

                st_sh, resolved_sh = br2.resolve_share_token(share["token"])
                self.assertEqual(st_sh, 200)
                self.assertEqual(resolved_sh["title"], "PG Share Brief")

                self.assertTrue(any(e["id"] == exp["id"] for e in storage2.list_experiments()))
                self.assertTrue(any(x["id"] == pp["id"] for x in paper2.list_portfolios(workspace_id=ws_id)))
                self.assertTrue(any(w["id"] == ws_created["workspace_id"] for w in ws2.list_workspaces()))

                # Shared Quote Cache survives container restart with cold RAM!
                cache2 = SharedQuoteCache(persistent_store=kv2)
                cached_nvda = cache2.get("quote:NVDA", ttl_seconds=120.0)
                self.assertIsNotNone(cached_nvda)
                self.assertAlmostEqual(cached_nvda["price"], 144.25, places=2)
                self.assertTrue(cache2.stats()["persistent_backed"])
            finally:
                set_postgres_connector_for_testing(None)

    def test_gate_g24_pwa_manifest_sw_and_mobile_nav_assets(self) -> None:
        manifest_path = os.path.join(FRONTEND_DIR, "manifest.json")
        sw_path = os.path.join(FRONTEND_DIR, "sw.js")
        icon_path = os.path.join(FRONTEND_DIR, "icons", "regime-icon.svg")
        simple_html_path = os.path.join(FRONTEND_DIR, "simple.html")

        self.assertTrue(os.path.isfile(manifest_path))
        self.assertTrue(os.path.isfile(sw_path))
        self.assertTrue(os.path.isfile(icon_path))

        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest.get("display"), "standalone")
        self.assertEqual(manifest.get("start_url"), "/simple")
        self.assertGreaterEqual(len(manifest.get("icons") or []), 1)
        self.assertGreaterEqual(len(manifest.get("shortcuts") or []), 2)

        with open(sw_path, "r", encoding="utf-8") as fh:
            sw_txt = fh.read()
        self.assertIn("/api/quotes/stream", sw_txt)
        self.assertIn("skipWaiting", sw_txt)

        with open(simple_html_path, "r", encoding="utf-8") as fh:
            html_txt = fh.read()
        self.assertIn('rel="manifest"', html_txt)
        self.assertIn("mobile-bottom-nav", html_txt)


if __name__ == "__main__":
    unittest.main()
