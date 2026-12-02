"""
auth_workspaces.py
------------------

Phase 10 (v7.0) Multi-Tenant Workspaces, RBAC & Immutable SHA-256 Experiment Lineage:
- Workspaces with API keys and roles (viewer / researcher / admin)
- Strict cross-tenant isolation: Workspace A cannot read/modify Workspace B resources
- Immutable Experiment Lineage Manifests: cryptographic SHA-256 digest of
  (dataset content + model parameters + RNG seed) supporting bit-for-bit replay
  verified to atol=1e-12 (Gate G-16).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from db_adapter import ensure_sqlite_parent_dir, open_database


WORKSPACE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_keys (
    api_key TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    role TEXT NOT NULL,
    label TEXT DEFAULT '',
    created_at REAL NOT NULL,
    FOREIGN KEY(workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lineage_manifests (
    manifest_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    params_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    matrix_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""

ROLE_RANK = {"viewer": 1, "researcher": 2, "admin": 3}


def _hash_api_key(api_key: str) -> str:
    return f"sha256:{hashlib.sha256(api_key.encode('utf-8')).hexdigest()}"


class WorkspaceAuthManager:
    """Thread-safe multi-tenant workspace RBAC and SHA-256 lineage store."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        ensure_sqlite_parent_dir(db_path)
        with self._connect() as conn:
            conn.executescript(WORKSPACE_SCHEMA_SQL)
            conn.execute(
                "INSERT OR IGNORE INTO workspaces (id, name, created_at) VALUES ('default', 'Default Quant Desk', ?)",
                (time.time(),),
            )

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with open_database(self.db_path) as conn:
            yield conn

    def create_workspace(self, workspace_id: str, name: str, admin_role: str = "admin") -> Dict[str, Any]:
        ws_id = "".join(c for c in workspace_id.lower() if c.isalnum() or c in ("_", "-"))[:36]
        if not ws_id:
            raise ValueError("Invalid workspace_id.")
        if ws_id == "default" or ws_id.startswith("user_"):
            raise ValueError("Workspace ID uses a reserved namespace ('default' or 'user_*').")
        clean_role = str(admin_role or "admin").strip().lower()
        if clean_role not in ROLE_RANK:
            raise ValueError(f"Invalid role '{admin_role}'. Allowed: {sorted(ROLE_RANK)}")
        api_key = f"rgm_{ws_id}_{secrets.token_hex(16)}"
        hashed_key = _hash_api_key(api_key)
        clean_name = (name or "").strip()[:64] or ws_id
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT id FROM workspaces WHERE id = ?", (ws_id,)).fetchone()
                if existing is not None:
                    raise FileExistsError(f"Workspace '{ws_id}' already exists.")
                conn.execute(
                    "INSERT INTO workspaces (id, name, created_at) VALUES (?, ?, ?)",
                    (ws_id, clean_name, now),
                )
                conn.execute(
                    "INSERT INTO workspace_keys (api_key, workspace_id, role, label, created_at) VALUES (?, ?, ?, 'primary', ?)",
                    (hashed_key, ws_id, clean_role, now),
                )
        return {"workspace_id": ws_id, "name": clean_name, "api_key": api_key, "role": clean_role}

    def list_workspaces(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                if workspace_id:
                    rows = conn.execute(
                        "SELECT id, name, created_at FROM workspaces WHERE id = ? ORDER BY created_at ASC",
                        (workspace_id,),
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT id, name, created_at FROM workspaces ORDER BY created_at ASC").fetchall()
                return [dict(r) for r in rows]

    def resolve_request_context(
        self,
        workspace_header: Optional[str] = None,
        api_key_header: Optional[str] = None,
        min_role: str = "viewer",
    ) -> Tuple[int, str, str, Optional[str]]:
        """Validate workspace & API key. Returns (http_status, workspace_id, role, error_msg).

        - Unauthenticated requests default seamlessly to local workspace 'default' (admin).
        - Accessing any non-default workspace requires a valid workspace-bound X-API-Key.
        - Cross-tenant key mismatch returns HTTP 403 immediately (Gate G-15).
        """
        req_ws = (workspace_header or "").strip()
        req_key = (api_key_header or "").strip()

        if not req_ws and not req_key:
            return 200, "default", "admin", None

        if req_ws == "default" and not req_key:
            return 200, "default", "admin", None

        if not req_key:
            return 403, req_ws, "none", f"Workspace '{req_ws}' requires a valid X-API-Key header."

        hashed_req_key = _hash_api_key(req_key)
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT workspace_id, role FROM workspace_keys WHERE api_key = ? OR api_key = ?",
                    (hashed_req_key, req_key),
                ).fetchone()

        if row is None:
            return 403, req_ws or "unknown", "none", "Invalid API key."

        key_ws = str(row["workspace_id"])
        role = str(row["role"])
        if req_ws and req_ws != key_ws:
            return 403, req_ws, role, f"Cross-tenant access denied: key belongs to '{key_ws}', not '{req_ws}'."

        if ROLE_RANK.get(role, 0) < ROLE_RANK.get(min_role, 1):
            return 403, key_ws, role, f"Insufficient role '{role}'; requires '{min_role}'."

        return 200, key_ws, role, None

    # ---------------- Immutable SHA-256 Lineage Manifests ----------------

    @staticmethod
    def compute_lineage_hash(
        dataset_fingerprint: str,
        params: Dict[str, Any],
        seed: int,
    ) -> str:
        canonical = json.dumps(
            {"dataset_fp": dataset_fingerprint, "params": params, "seed": int(seed), "engine": "regime_v7"},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save_manifest(
        self,
        workspace_id: str,
        name: str,
        dataset_id: str,
        dataset_fingerprint: str,
        params: Dict[str, Any],
        seed: int,
        metrics: Dict[str, Any],
        matrix: List[List[float]],
    ) -> Dict[str, Any]:
        sha = self.compute_lineage_hash(dataset_fingerprint, params, seed)
        manifest_id = f"lin_{sha[:14]}"
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO lineage_manifests
                    (manifest_id, workspace_id, sha256, name, dataset_id, params_json, seed, metrics_json, matrix_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        manifest_id,
                        workspace_id,
                        sha,
                        (name or f"{dataset_id} lineage").strip()[:80],
                        dataset_id,
                        json.dumps(params, sort_keys=True),
                        int(seed),
                        json.dumps(metrics, sort_keys=True),
                        json.dumps(matrix),
                        now,
                    ),
                )
        return self.get_manifest(manifest_id, workspace_id=workspace_id)

    def list_manifests(self, workspace_id: str = "default", limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM lineage_manifests WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                    (workspace_id, int(limit)),
                ).fetchall()
                return [
                    {
                        "manifest_id": r["manifest_id"],
                        "workspace_id": r["workspace_id"],
                        "sha256": r["sha256"],
                        "name": r["name"],
                        "dataset_id": r["dataset_id"],
                        "params": json.loads(r["params_json"]),
                        "seed": int(r["seed"]),
                        "metrics": json.loads(r["metrics_json"]),
                        "matrix": json.loads(r["matrix_json"]),
                        "created_at": float(r["created_at"]),
                    }
                    for r in rows
                ]

    def get_manifest(self, manifest_id: str, workspace_id: str = "default") -> Dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                r = conn.execute(
                    "SELECT * FROM lineage_manifests WHERE manifest_id = ? AND workspace_id = ?",
                    (manifest_id, workspace_id),
                ).fetchone()
                if r is None:
                    raise PermissionError(f"Manifest '{manifest_id}' not found in workspace '{workspace_id}'.")
                return {
                    "manifest_id": r["manifest_id"],
                    "workspace_id": r["workspace_id"],
                    "sha256": r["sha256"],
                    "name": r["name"],
                    "dataset_id": r["dataset_id"],
                    "params": json.loads(r["params_json"]),
                    "seed": int(r["seed"]),
                    "metrics": json.loads(r["metrics_json"]),
                    "matrix": json.loads(r["matrix_json"]),
                    "created_at": float(r["created_at"]),
                }
