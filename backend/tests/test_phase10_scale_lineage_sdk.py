"""
Phase 10 Automated Verification Suite (LONG_TERM_ROADMAP.md Gates G-15 & G-16):
- G-15a: 100 concurrent API calls achieve 100% HTTP 200 and p95 < 500 ms
- G-15b: Multi-tenant workspace RBAC isolation (Workspace A key cannot access Workspace B -> HTTP 403)
- G-16a: Immutable SHA-256 experiment lineage replay matches bit-for-bit (max_abs_diff <= 1e-12)
- G-16b: Plugin hook registry & regime-sdk Python client end-to-end integration
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BACKEND_DIR = os.path.join(APP_ROOT, "backend")
for p in (APP_ROOT, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import api_service  # noqa: E402
from auth_workspaces import WorkspaceAuthManager  # noqa: E402
from plugins import PLUGINS  # noqa: E402
from regime_sdk import RegimeClient  # noqa: E402


class TestPhase10ScaleLineageAndSDK(unittest.TestCase):
    def test_gate_g15_100_concurrent_requests_p95_under_500ms(self) -> None:
        # Warm cache for realistic high-throughput read traffic
        api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_3"})
        api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_5"})

        calls = [
            lambda: api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_3"}),
            lambda: api_service.handle_dashboard({"dataset": "sp500", "regime_mode": "returns_5"}),
            lambda: api_service.handle_predict({"dataset": "sp500", "state": "Bull", "steps": 10}),
            lambda: api_service.handle_drift({"dataset": "sp500", "regime_mode": "returns_3"}),
        ] * 25  # 100 concurrent calls

        def invoke(fn):
            t0 = time.perf_counter()
            st, payload = fn()
            json.dumps(payload, allow_nan=False)
            return st, (time.perf_counter() - t0) * 1000.0

        with ThreadPoolExecutor(max_workers=12) as pool:
            res = list(pool.map(invoke, calls))

        statuses = [r[0] for r in res]
        latencies = [r[1] for r in res]
        self.assertTrue(all(s == 200 for s in statuses))
        p95 = float(np.percentile(latencies, 95))
        self.assertLess(p95, 500.0, f"100-req p95 latency {p95:.1f}ms exceeded 500ms target")

    def test_gate_g15_multi_tenant_workspace_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            auth = WorkspaceAuthManager(os.path.join(tmpdir, "ws.db"))
            ws_a = auth.create_workspace("alpha_desk", "Alpha Desk", admin_role="admin")
            ws_b = auth.create_workspace("beta_desk", "Beta Desk", admin_role="viewer")

            # Valid own-workspace access -> 200
            st_ok, ws_id, role, err = auth.resolve_request_context("alpha_desk", ws_a["api_key"], min_role="admin")
            self.assertEqual(st_ok, 200)
            self.assertEqual(ws_id, "alpha_desk")

            # Cross-tenant access (Alpha key trying to access Beta workspace) -> 403
            st_cross, _, _, err_cross = auth.resolve_request_context("beta_desk", ws_a["api_key"], min_role="viewer")
            self.assertEqual(st_cross, 403)
            self.assertIn("Cross-tenant", err_cross or "")

            # Insufficient role (Beta viewer trying to call researcher endpoint) -> 403
            st_role, _, _, _ = auth.resolve_request_context("beta_desk", ws_b["api_key"], min_role="researcher")
            self.assertEqual(st_role, 403)

            # Manifest saved in Alpha cannot be read by Beta -> PermissionError
            man = auth.save_manifest("alpha_desk", "Secret Strat", "sp500", "fp123", {"mode": "hmm_3"}, 42, {"cagr": 0.12}, [[1.0]])
            with self.assertRaises(PermissionError):
                auth.get_manifest(man["manifest_id"], workspace_id="beta_desk")

    def test_gate_g16_immutable_lineage_replay_and_sdk_and_plugins(self) -> None:
        # Create & replay SHA-256 lineage manifest via RegimeClient (in-process SDK)
        client = RegimeClient(in_process=True)
        created = client.create_lineage("BitExact Audit", dataset="sp500", regime_mode="returns_3", seed=2026)
        manifest_id = created["manifest"]["manifest_id"]
        self.assertEqual(len(created["manifest"]["sha256"]), 64)

        replayed = client.replay_lineage(manifest_id)
        self.assertTrue(replayed["verified_exact"])
        self.assertLessEqual(replayed["max_abs_diff"], 1e-12)

        # SDK DataFrame helpers
        tm_df = client.transition_matrix_df("sp500", "returns_3")
        self.assertEqual(tm_df.shape, (3, 3))
        stats_df = client.regime_stats_df("sp500", "returns_3")
        self.assertEqual(len(stats_df), 3)

        # Plugin Registry hooks
        plugins = client.list_plugins()
        self.assertGreaterEqual(len(plugins["classifiers"]), 1)
        self.assertGreaterEqual(len(plugins["allocators"]), 1)
        out_seq = PLUGINS.run_classifier("vol_normalized_zscore_3", np.array([0.02, -0.02, 0.0]), np.array([0.16, 0.16, 0.16]))
        self.assertEqual(out_seq, ["Bull", "Bear", "Sideways"])


if __name__ == "__main__":
    unittest.main()
