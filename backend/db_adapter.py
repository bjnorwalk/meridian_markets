"""
db_adapter.py
-------------

Phase 15 (v13.0) Unified Dual-Engine Persistence & Persistent Shared Quote Cache:
- Seamless dual database engine:
    * PostgreSQL when target starts with `postgresql://` or `postgres://` (or `DATABASE_URL` is set)
    * SQLite for local dev, unit tests, and volume-backed single-node deploys (`DATA_DIR` / `REGIME_DB_PATH`)
- Transparent SQLite -> PostgreSQL dialect translation:
    * DDL: `INTEGER PRIMARY KEY AUTOINCREMENT` -> `SERIAL PRIMARY KEY`, `REAL` -> `DOUBLE PRECISION`
    * DML: `?` -> `%s` (literal-safe), `INSERT OR IGNORE` -> `ON CONFLICT DO NOTHING`,
      `INSERT OR REPLACE` -> `ON CONFLICT (pk) DO UPDATE SET ...`,
      automatic `RETURNING id` for `SERIAL` tables so `cursor.lastrowid` and `cursor.rowcount` match SQLite identically.
- Persistent `shared_kv_cache` table backing `SharedQuoteCache` across container restarts and multi-user traffic.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple


POSTGRES_SCHEMES = ("postgresql://", "postgres://")

# Tables whose primary key is an auto-incrementing `id` column (need RETURNING id on Postgres INSERT)
SERIAL_ID_TABLES = frozenset({
    "experiments",
    "alert_rules",
    "alert_events",
    "users",
    "user_portfolios",
    "portfolio_positions",
    "portfolio_transactions",
    "paper_portfolios",
    "paper_orders",
    "paper_events",
    "user_watchlists",
    "alert_channels",
    "briefing_deliveries",
})

SHARED_CACHE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shared_kv_cache (
    cache_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
"""


def is_postgres_target(target: str) -> bool:
    t = (target or "").strip().lower()
    return t.startswith(POSTGRES_SCHEMES)


def normalize_postgres_url(url: str) -> str:
    clean = (url or "").strip()
    if clean.startswith("postgres://"):
        return "postgresql://" + clean[len("postgres://"):]
    return clean


def _postgres_url_from_env() -> str:
    """Resolve PostgreSQL DSN from standard Railway / Heroku / libpq environment variables."""
    for var in ("DATABASE_URL", "DATABASE_PRIVATE_URL", "POSTGRES_URL", "DATABASE_PUBLIC_URL"):
        val = (os.environ.get(var) or "").strip()
        if val and is_postgres_target(val):
            return normalize_postgres_url(val)
    pghost = (os.environ.get("PGHOST") or "").strip()
    pguser = (os.environ.get("PGUSER") or "").strip()
    pgdb = (os.environ.get("PGDATABASE") or "").strip()
    if pghost and pguser and pgdb:
        pgpass = (os.environ.get("PGPASSWORD") or "").strip()
        pgport = (os.environ.get("PGPORT") or "5432").strip()
        auth = f"{pguser}:{pgpass}@" if pgpass else f"{pguser}@"
        return f"postgresql://{auth}{pghost}:{pgport}/{pgdb}"
    return ""


def resolve_database_target(explicit: Optional[str] = None, default_base_dir: Optional[str] = None) -> str:
    """Resolve active persistence target with strict precedence:
    1. Explicit argument (unit tests / custom instances)
    2. DATABASE_URL / DATABASE_PRIVATE_URL / POSTGRES_URL / PG* (Railway Managed PostgreSQL)
    3. REGIME_DB_PATH (explicit SQLite file override)
    4. DATA_DIR/regime_terminal.db (Railway persistent volume)
    5. <backend>/data/regime_terminal.db (local default)
    """
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    pg_url = _postgres_url_from_env()
    if pg_url:
        return pg_url
    explicit_path = (os.environ.get("REGIME_DB_PATH") or "").strip()
    if explicit_path:
        return explicit_path
    data_dir = (os.environ.get("DATA_DIR") or "").strip()
    if data_dir:
        return os.path.join(data_dir, "regime_terminal.db")
    base = default_base_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "data", "regime_terminal.db")


def get_database_status(target: str) -> Dict[str, Any]:
    pg = is_postgres_target(target)
    return {
        "engine": "postgresql" if pg else "sqlite",
        "database_url_configured": bool(_postgres_url_from_env()),
        "data_dir_configured": bool((os.environ.get("DATA_DIR") or "").strip()),
        "persistent_shared_cache": True,
    }


# ---------------- SQLite -> PostgreSQL Dialect Translation ----------------


def _replace_qmarks_outside_literals(sql: str) -> str:
    """Replace SQLite `?` bind placeholders with PostgreSQL `%s` without touching string literals."""
    out: List[str] = []
    in_single = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == "?" and not in_single:
            out.append("%s")
        elif ch == "%" and not in_single:
            out.append("%%")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def translate_ddl_to_postgres(script: str) -> List[str]:
    """Translate a multi-statement SQLite schema DDL script into PostgreSQL DDL statements."""
    # Remove single-line comments cleanly before splitting
    lines = []
    for line in script.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    raw_stmts = [s.strip() for s in cleaned.split(";") if s.strip()]
    pg_stmts: List[str] = []
    for stmt in raw_stmts:
        if stmt.upper().startswith("PRAGMA"):
            continue
        pg = re.sub(
            r"\bINTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT\b",
            "SERIAL PRIMARY KEY",
            stmt,
            flags=re.IGNORECASE,
        )
        pg = re.sub(r"\bREAL\b", "DOUBLE PRECISION", pg)
        pg_stmts.append(pg)
    return pg_stmts


def translate_dml_to_postgres(sql: str) -> Tuple[str, bool]:
    """Translate a SQLite DML/query string into PostgreSQL SQL.

    Returns (pg_sql, expects_returning_id).
    """
    stripped = sql.strip()
    if stripped.upper().startswith("PRAGMA"):
        return "", False

    # 1) INSERT OR IGNORE INTO ... -> INSERT INTO ... ON CONFLICT DO NOTHING
    is_ignore = False
    if re.match(r"^INSERT\s+OR\s+IGNORE\s+INTO\b", stripped, flags=re.IGNORECASE):
        stripped = re.sub(r"^INSERT\s+OR\s+IGNORE\s+INTO\b", "INSERT INTO", stripped, count=1, flags=re.IGNORECASE)
        is_ignore = True

    # 2) INSERT OR REPLACE INTO tbl (pk, c2, ...) VALUES (...) -> ON CONFLICT (pk) DO UPDATE SET ...
    m_rep = re.match(
        r"^INSERT\s+OR\s+REPLACE\s+INTO\s+([A-Za-z0-9_]+)\s*\(([^)]+)\)\s*(VALUES\s*\(.+\))$",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_rep:
        tbl = m_rep.group(1)
        cols = [c.strip() for c in m_rep.group(2).split(",") if c.strip()]
        vals_clause = m_rep.group(3).strip().rstrip(";")
        pk = cols[0]
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols[1:])
        if updates:
            stripped = f"INSERT INTO {tbl} ({', '.join(cols)}) {vals_clause} ON CONFLICT ({pk}) DO UPDATE SET {updates}"
        else:
            stripped = f"INSERT INTO {tbl} ({', '.join(cols)}) {vals_clause} ON CONFLICT ({pk}) DO NOTHING"

    if is_ignore and "ON CONFLICT" not in stripped.upper():
        stripped = stripped.rstrip(";") + " ON CONFLICT DO NOTHING"

    # 3) Detect INSERT into a SERIAL id table so cur.lastrowid works identically to SQLite
    expects_id = False
    m_ins = re.match(r"^INSERT\s+INTO\s+([A-Za-z0-9_]+)\b", stripped, flags=re.IGNORECASE)
    if m_ins:
        tbl = m_ins.group(1).lower()
        if tbl in SERIAL_ID_TABLES and "RETURNING" not in stripped.upper():
            stripped = stripped.rstrip(";") + " RETURNING id"
            expects_id = True

    pg_sql = _replace_qmarks_outside_literals(stripped)
    return pg_sql, expects_id


# ---------------- Row & Cursor Adapters ----------------


class DualRow(dict):
    """Dict-like row matching sqlite3.Row indexing by column name OR integer index."""

    def __init__(self, columns: Sequence[str], values: Sequence[Any]) -> None:
        super().__init__(zip(columns, values))
        self._values = tuple(values)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


class PostgresCursorAdapter:
    """Wraps a psycopg/psycopg2 cursor to provide sqlite3.Cursor-compatible fetchone/fetchall/lastrowid/rowcount."""

    def __init__(
        self,
        raw_cursor: Any,
        lastrowid: int = 0,
        rowcount: Optional[int] = None,
        prefetched_rows: Optional[List[DualRow]] = None,
    ) -> None:
        self._cur = raw_cursor
        self.lastrowid = lastrowid
        self.rowcount = rowcount if rowcount is not None else getattr(raw_cursor, "rowcount", 0)
        self._prefetched = prefetched_rows

    def _wrap_row(self, row: Any) -> Optional[DualRow]:
        if row is None:
            return None
        if isinstance(row, DualRow):
            return row
        if isinstance(row, dict):
            return DualRow(list(row.keys()), list(row.values()))
        desc = getattr(self._cur, "description", None) or []
        cols = [d[0] for d in desc]
        return DualRow(cols, row)

    def fetchone(self) -> Optional[DualRow]:
        if self._prefetched is not None:
            return self._prefetched.pop(0) if self._prefetched else None
        return self._wrap_row(self._cur.fetchone())

    def fetchall(self) -> List[DualRow]:
        if self._prefetched is not None:
            out = list(self._prefetched)
            self._prefetched.clear()
            return out
        return [r for r in (self._wrap_row(x) for x in self._cur.fetchall()) if r is not None]


def _sanitize_pg_params(params: Sequence[Any]) -> Tuple[Any, ...]:
    """Convert NumPy scalars cleanly to native Python primitives so psycopg never rejects them."""
    clean: List[Any] = []
    for v in params:
        if hasattr(v, "item") and callable(v.item):
            try:
                v = v.item()
            except Exception:
                pass
        clean.append(v)
    return tuple(clean)


class PostgresConnectionAdapter:
    """Wraps a raw PostgreSQL DB-API connection with sqlite3.Connection-compatible execute & executescript."""

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> PostgresCursorAdapter:
        pg_sql, expects_id = translate_dml_to_postgres(sql)
        if not pg_sql:
            return PostgresCursorAdapter(None, lastrowid=0, rowcount=0, prefetched_rows=[])
        cur = self._conn.cursor()
        cur.execute(pg_sql, _sanitize_pg_params(params) if params else None)
        if expects_id:
            row = cur.fetchone()
            if row is not None:
                rid = row[0] if not isinstance(row, dict) else next(iter(row.values()))
                return PostgresCursorAdapter(cur, lastrowid=int(rid), rowcount=1, prefetched_rows=[])
            return PostgresCursorAdapter(cur, lastrowid=0, rowcount=0, prefetched_rows=[])
        return PostgresCursorAdapter(cur)

    def executescript(self, script: str) -> None:
        for stmt in translate_ddl_to_postgres(script):
            cur = self._conn.cursor()
            cur.execute(stmt)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


# Pluggable PostgreSQL driver connector (supports psycopg v3, psycopg2, or test injection)
_CUSTOM_PG_CONNECTOR: Optional[Callable[[str], Any]] = None


def set_postgres_connector_for_testing(connector: Optional[Callable[[str], Any]]) -> None:
    """Inject a mock DB-API connector in tests (pass None to restore real psycopg/psycopg2)."""
    global _CUSTOM_PG_CONNECTOR
    _CUSTOM_PG_CONNECTOR = connector


def _connect_postgres_raw(dsn: str) -> Any:
    if _CUSTOM_PG_CONNECTOR is not None:
        return _CUSTOM_PG_CONNECTOR(dsn)
    driver = None
    try:
        import psycopg  # type: ignore

        driver = ("psycopg", psycopg)
    except ImportError:
        try:
            import psycopg2  # type: ignore

            driver = ("psycopg2", psycopg2)
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is set to PostgreSQL, but neither 'psycopg' nor 'psycopg2' is installed. "
                "Install with: pip install 'psycopg[binary]'"
            ) from exc

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            return driver[1].connect(dsn, connect_timeout=10)
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.4 * (2 ** attempt))
    raise last_err or RuntimeError("Failed to connect to PostgreSQL.")


def ensure_sqlite_parent_dir(target: str) -> None:
    if not is_postgres_target(target) and target != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)


@contextmanager
def open_database(target: str) -> Iterator[Any]:
    """Unified context manager returning a transactional SQLite or PostgreSQL connection."""
    if is_postgres_target(target):
        dsn = normalize_postgres_url(target)
        raw = _connect_postgres_raw(dsn)
        conn = PostgresConnectionAdapter(raw)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        ensure_sqlite_parent_dir(target)
        conn = sqlite3.connect(target, check_same_thread=False)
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


# ---------------- Persistent Shared Quote / Macro / Intel Cache ----------------


class PersistentKVCache:
    """DB-backed shared TTL cache surviving restarts and sharing live quotes across users."""

    def __init__(self, db_target: str) -> None:
        self.db_target = db_target
        self._lock = threading.RLock()
        with open_database(self.db_target) as conn:
            conn.executescript(SHARED_CACHE_SCHEMA_SQL)

    def get_cached_value(self, key: str, ttl_seconds: float) -> Optional[Any]:
        now = time.time()
        with self._lock:
            with open_database(self.db_target) as conn:
                row = conn.execute(
                    "SELECT payload_json, updated_at, expires_at FROM shared_kv_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    return None
                updated_at = float(row["updated_at"])
                expires_at = float(row["expires_at"])
                if now > expires_at or (now - updated_at) > ttl_seconds:
                    return None
                try:
                    return json.loads(row["payload_json"])
                except Exception:
                    return None

    def set_cached_value(self, key: str, value: Any, ttl_seconds: float = 300.0) -> None:
        now = time.time()
        expires = now + max(1.0, float(ttl_seconds))
        raw = json.dumps(value, separators=(",", ":"), allow_nan=False)
        with self._lock:
            with open_database(self.db_target) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO shared_kv_cache (cache_key, payload_json, updated_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (key, raw, now, expires),
                )

    def purge_expired(self) -> int:
        now = time.time()
        with self._lock:
            with open_database(self.db_target) as conn:
                cur = conn.execute("DELETE FROM shared_kv_cache WHERE expires_at < ?", (now,))
                return int(cur.rowcount or 0)
