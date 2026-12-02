"""
user_auth.py
------------

Phase 11 (v8.0) Real User Accounts, Session Tokens & Per-User Data Isolation:
- PBKDF2-HMAC-SHA256 salted password hashing (stdlib hashlib + hmac)
- Cryptographically random bearer/cookie session tokens stored in SQLite
- Automatic per-user workspace isolation (workspace_id = f"user_{id}")
- Zero-friction guest mode falls back to "default" workspace when unauthenticated
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, Optional

from db_adapter import ensure_sqlite_parent_dir, open_database


AUTH_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    workspace_id TEXT NOT NULL UNIQUE,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
"""

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SESSION_TTL_SECONDS = 30 * 24 * 3600  # 30 days


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        120_000,
    )
    return dk.hex()


def _hash_session_token(token: str) -> str:
    return f"sha256:{hashlib.sha256(token.encode('utf-8')).hexdigest()}"


class UserAuthManager:
    """Thread-safe SQLite user account & session manager."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        ensure_sqlite_parent_dir(db_path)
        with self._connect() as conn:
            conn.executescript(AUTH_SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with open_database(self.db_path) as conn:
            yield conn

    def register(self, email: str, password: str, display_name: str = "") -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        if not EMAIL_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if not password or len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")
        name = (display_name or clean_email.split("@")[0]).strip()[:48]
        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt_hex)
        now = time.time()
        ws_id = f"user_{secrets.token_hex(6)}"

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
                if existing is not None:
                    raise ValueError("An account with that email already exists.")
                cur = conn.execute(
                    """
                    INSERT INTO users (email, display_name, password_hash, password_salt, workspace_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_email, name, pw_hash, salt_hex, ws_id, now),
                )
                uid = int(cur.lastrowid)
                token = secrets.token_urlsafe(32)
                token_hash = _hash_session_token(token)
                conn.execute(
                    "INSERT INTO user_sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (token_hash, uid, now, now + SESSION_TTL_SECONDS),
                )

        return {
            "user": {
                "id": uid,
                "email": clean_email,
                "display_name": name,
                "workspace_id": ws_id,
            },
            "session_token": token,
        }

    def login(self, email: str, password: str) -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        if not clean_email or not password:
            raise ValueError("Email and password are required.")
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
                if row is None:
                    raise PermissionError("Invalid email or password.")
                expected = _hash_password(password, str(row["password_salt"]))
                if not hmac.compare_digest(expected, str(row["password_hash"])):
                    raise PermissionError("Invalid email or password.")
                token = secrets.token_urlsafe(32)
                token_hash = _hash_session_token(token)
                conn.execute(
                    "INSERT INTO user_sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (token_hash, int(row["id"]), now, now + SESSION_TTL_SECONDS),
                )
                return {
                    "user": {
                        "id": int(row["id"]),
                        "email": str(row["email"]),
                        "display_name": str(row["display_name"]),
                        "workspace_id": str(row["workspace_id"]),
                    },
                    "session_token": token,
                }

    def resolve_session(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token or not token.strip():
            return None
        clean_tok = token.strip()
        tok_hash = _hash_session_token(clean_tok)
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT u.id, u.email, u.display_name, u.workspace_id, s.expires_at, s.token AS stored_token
                    FROM user_sessions s
                    JOIN users u ON u.id = s.user_id
                    WHERE s.token = ? OR s.token = ?
                    """,
                    (tok_hash, clean_tok),
                ).fetchone()
                if row is None:
                    return None
                if float(row["expires_at"]) < now:
                    conn.execute("DELETE FROM user_sessions WHERE token = ?", (str(row["stored_token"]),))
                    return None
                return {
                    "id": int(row["id"]),
                    "email": str(row["email"]),
                    "display_name": str(row["display_name"]),
                    "workspace_id": str(row["workspace_id"]),
                }

    def logout(self, token: Optional[str]) -> bool:
        if not token:
            return False
        clean_tok = token.strip()
        tok_hash = _hash_session_token(clean_tok)
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM user_sessions WHERE token = ? OR token = ?",
                    (tok_hash, clean_tok),
                )
                return cur.rowcount > 0
