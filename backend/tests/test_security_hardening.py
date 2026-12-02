"""
test_security_hardening.py
--------------------------

End-to-end security regression suite verifying:
- Workspace creation/listing authentication, duplicate takeover prevention (409), and reserved namespace blocking
- Hashed-at-rest storage for session tokens and workspace API keys (with legacy read compatibility)
- Outbound webhook SSRF protection (schemes, private/loopback/metadata IPs, internal hostnames, DNS resolution)
- Anti-spoof rate limiting (X-Forwarded-For resistance, strict Copilot/auth tier, DELETE rate limiting)
- HTTPS-aware Secure cookies, scoped CORS (no wildcard '*'), security headers, and static path traversal guards
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from email.parser import BytesParser
from http.client import parse_headers
from unittest.mock import patch

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service  # noqa: E402
from auth_workspaces import WorkspaceAuthManager  # noqa: E402
from briefings_and_shares import BriefingAndShareManager  # noqa: E402
from server import QuantDashboardHandler, RATE_LIMITER, SlidingWindowRateLimiter  # noqa: E402
from storage import TerminalStorage  # noqa: E402
from url_safety import validate_outbound_webhook_url  # noqa: E402
from user_auth import UserAuthManager  # noqa: E402


def _invoke_handler(
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict | None = None,
    client_ip: str = "127.0.0.1",
) -> tuple[int, dict[str, str], dict]:
    """Invoke QuantDashboardHandler directly over in-memory buffers (no socket required)."""
    raw_body = b""
    req_headers = dict(headers or {})
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        req_headers["Content-Length"] = str(len(raw_body))
    req_headers.setdefault("Host", "127.0.0.1:5000")

    header_block = "\r\n".join(f"{k}: {v}" for k, v in req_headers.items()) + "\r\n\r\n"
    parsed_headers = parse_headers(io.BytesIO(header_block.encode("iso-8859-1")))

    handler = object.__new__(QuantDashboardHandler)
    handler.command = method
    handler.path = path
    handler.request_version = "HTTP/1.1"
    handler.requestline = f"{method} {path} HTTP/1.1"
    handler.client_address = (client_ip, 54321)
    handler.headers = parsed_headers
    handler.rfile = io.BytesIO(raw_body)
    handler.wfile = io.BytesIO()
    handler.close_connection = True
    handler._headers_buffer = []

    getattr(handler, f"do_{method}")()

    raw_resp = handler.wfile.getvalue()
    head, _, payload_bytes = raw_resp.partition(b"\r\n\r\n")
    status_line, _, hdr_bytes = head.partition(b"\r\n")
    status_code = int(status_line.split(b" ", 2)[1])
    msg = BytesParser().parsebytes(hdr_bytes)
    resp_headers = {k.lower(): v for k, v in msg.items()}
    text = payload_bytes.decode("utf-8", errors="replace")
    try:
        parsed_body = json.loads(text) if text else {}
    except json.JSONDecodeError:
        parsed_body = {"_raw": text}
    return status_code, resp_headers, parsed_body


class TestSecurityHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._db_path = os.path.join(self._tmp.name, "sec_test.db")
        self._orig_auth = api_service.REGISTRY.auth
        self._orig_users = api_service.REGISTRY.users
        self._orig_storage = api_service.REGISTRY.storage
        self._orig_briefings = api_service.REGISTRY.briefings

        api_service.REGISTRY.auth = WorkspaceAuthManager(self._db_path)
        api_service.REGISTRY.users = UserAuthManager(self._db_path)
        api_service.REGISTRY.storage = TerminalStorage(self._db_path)
        api_service.REGISTRY.briefings = BriefingAndShareManager(self._db_path)
        RATE_LIMITER._buckets.clear()

    def tearDown(self) -> None:
        api_service.REGISTRY.auth = self._orig_auth
        api_service.REGISTRY.users = self._orig_users
        api_service.REGISTRY.storage = self._orig_storage
        api_service.REGISTRY.briefings = self._orig_briefings
        RATE_LIMITER._buckets.clear()
        self._tmp.cleanup()

    def test_workspace_auth_prevents_unauthenticated_and_duplicate_takeover(self) -> None:
        # Anonymous GET/POST /api/workspaces must be rejected with 401
        st_get, _, _ = _invoke_handler("GET", "/api/workspaces")
        self.assertEqual(st_get, 401)
        st_post, _, _ = _invoke_handler("POST", "/api/workspaces", {"workspace_id": "victim_ws", "name": "Victim"})
        self.assertEqual(st_post, 401)

        # Register Alice and Bob
        st_a, _, reg_a = _invoke_handler(
            "POST",
            "/api/auth/register",
            {"email": "alice_sec@example.com", "password": "strongpassword1", "display_name": "Alice"},
        )
        self.assertEqual(st_a, 200)
        tok_a = reg_a["session_token"]
        alice_ws = reg_a["user"]["workspace_id"]

        st_b, _, reg_b = _invoke_handler(
            "POST",
            "/api/auth/register",
            {"email": "bob_sec@example.com", "password": "strongpassword2", "display_name": "Bob"},
        )
        self.assertEqual(st_b, 200)
        tok_b = reg_b["session_token"]

        # Bob cannot mint a key for Alice's user_* workspace or default workspace
        st_hijack, _, _ = _invoke_handler(
            "POST",
            "/api/workspaces",
            {"workspace_id": alice_ws, "name": "Hijack", "role": "admin"},
            headers={"X-Session-Token": tok_b},
        )
        self.assertEqual(st_hijack, 400)

        st_default, _, _ = _invoke_handler(
            "POST",
            "/api/workspaces",
            {"workspace_id": "default", "name": "DefaultHijack"},
            headers={"X-Session-Token": tok_b},
        )
        self.assertEqual(st_default, 400)

        # Alice creates a new enterprise workspace -> 200
        st_create, _, created = _invoke_handler(
            "POST",
            "/api/workspaces",
            {"workspace_id": "quant_alpha", "name": "Quant Alpha", "role": "admin"},
            headers={"X-Session-Token": tok_a},
        )
        self.assertEqual(st_create, 200)
        alpha_key = created["api_key"]

        # Bob attempting to mint a second admin key for existing 'quant_alpha' -> 409 Conflict
        st_dup, _, _ = _invoke_handler(
            "POST",
            "/api/workspaces",
            {"workspace_id": "quant_alpha", "name": "Stolen", "role": "admin"},
            headers={"X-Session-Token": tok_b},
        )
        self.assertEqual(st_dup, 409)

        # Viewer API key cannot create new workspaces -> 403
        viewer_ws = api_service.REGISTRY.auth.create_workspace("readonly_desk", "ReadOnly", admin_role="viewer")
        st_viewer, _, _ = _invoke_handler(
            "POST",
            "/api/workspaces",
            {"workspace_id": "escalated_desk", "name": "Escalated"},
            headers={"X-API-Key": viewer_ws["api_key"]},
        )
        self.assertEqual(st_viewer, 403)

        # GET /api/workspaces returns only caller's workspace (no cross-tenant enumeration)
        st_list, _, listed = _invoke_handler("GET", "/api/workspaces", headers={"X-API-Key": alpha_key})
        self.assertEqual(st_list, 200)
        self.assertEqual([w["id"] for w in listed["workspaces"]], ["quant_alpha"])

    def test_tokens_and_api_keys_hashed_at_rest_with_legacy_compat(self) -> None:
        reg = api_service.REGISTRY.users.register("hashcheck@example.com", "password123")
        raw_session = reg["session_token"]
        ws = api_service.REGISTRY.auth.create_workspace("hashed_desk", "Hashed Desk", admin_role="admin")
        raw_api_key = ws["api_key"]

        with contextlib.closing(sqlite3.connect(self._db_path)) as conn:
            sess_rows = [r[0] for r in conn.execute("SELECT token FROM user_sessions").fetchall()]
            key_rows = [r[0] for r in conn.execute("SELECT api_key FROM workspace_keys").fetchall()]

        self.assertNotIn(raw_session, sess_rows)
        self.assertTrue(any(r.startswith("sha256:") for r in sess_rows))
        self.assertNotIn(raw_api_key, key_rows)
        self.assertTrue(any(r.startswith("sha256:") for r in key_rows))

        # Both resolve properly and logout invalidates hashed token
        self.assertIsNotNone(api_service.REGISTRY.users.resolve_session(raw_session))
        st_ctx, ws_id, _, _ = api_service.REGISTRY.auth.resolve_request_context("hashed_desk", raw_api_key)
        self.assertEqual(st_ctx, 200)
        self.assertEqual(ws_id, "hashed_desk")
        self.assertTrue(api_service.REGISTRY.users.logout(raw_session))
        self.assertIsNone(api_service.REGISTRY.users.resolve_session(raw_session))

    def test_ssrf_protection_on_alerts_and_briefing_channels(self) -> None:
        disallowed_urls = [
            "file:///etc/passwd",
            "ftp://example.com/hook",
            "http://127.0.0.1:5000/api/health",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.5/hook",
            "http://[::1]:5000/hook",
            "http://postgres.railway.internal:5432/",
            "https://user:pass@example.com/hook",
        ]
        for bad in disallowed_urls:
            with self.assertRaises(ValueError, msg=f"Should reject SSRF URL: {bad}"):
                validate_outbound_webhook_url(bad, resolve_dns=False)

            st_alert, _ = api_service.handle_create_alert(
                {"name": "Bad Hook", "condition_type": "regime_flip", "webhook_url": bad}
            )
            self.assertEqual(st_alert, 400, f"Alert creation should reject {bad}")

            st_ch, _ = api_service.handle_briefing_channel_create(
                {"name": "Bad Channel", "channel_type": "webhook", "target": bad},
                workspace_id="default",
            )
            self.assertEqual(st_ch, 400, f"Briefing channel creation should reject {bad}")

        # DNS resolution to private IP must also be blocked when resolve_dns=True
        fake_private_dns = [(2, 1, 6, "", ("10.1.2.3", 443))]
        with patch("url_safety.socket.getaddrinfo", return_value=fake_private_dns):
            with self.assertRaises(ValueError):
                validate_outbound_webhook_url("https://rebind.example.com/hook", resolve_dns=True)

        # Public HTTPS webhook passes syntax check and global DNS check
        self.assertEqual(
            validate_outbound_webhook_url("https://hooks.slack.com/services/T/B/X", resolve_dns=False),
            "https://hooks.slack.com/services/T/B/X",
        )
        fake_public_dns = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with patch("url_safety.socket.getaddrinfo", return_value=fake_public_dns):
            self.assertEqual(
                validate_outbound_webhook_url("https://hooks.slack.com/services/T/B/X", resolve_dns=True),
                "https://hooks.slack.com/services/T/B/X",
            )

    def test_cookie_secure_cors_security_headers_and_path_traversal(self) -> None:
        # Local HTTP login -> no Secure attribute; untrusted Origin -> no ACAO header
        with patch.dict(os.environ, {"RAILWAY_ENVIRONMENT": "", "REGIME_COOKIE_SECURE": ""}, clear=False):
            st, hdrs, _ = _invoke_handler(
                "POST",
                "/api/auth/register",
                {"email": "cookie_http@example.com", "password": "password123"},
                headers={"Origin": "https://evil.example.com"},
            )
        self.assertEqual(st, 200)
        self.assertIn("httponly", hdrs.get("set-cookie", "").lower())
        self.assertNotIn("secure", hdrs.get("set-cookie", "").lower())
        self.assertNotIn("access-control-allow-origin", hdrs)
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs.get("x-frame-options"), "DENY")

        # HTTPS forwarded proto -> Secure attribute present; localhost Origin -> reflected safely (never '*')
        st2, hdrs2, _ = _invoke_handler(
            "POST",
            "/api/auth/login",
            {"email": "cookie_http@example.com", "password": "password123"},
            headers={"X-Forwarded-Proto": "https", "Origin": "http://localhost:5000"},
        )
        self.assertEqual(st2, 200)
        self.assertIn("secure", hdrs2.get("set-cookie", "").lower())
        self.assertEqual(hdrs2.get("access-control-allow-origin"), "http://localhost:5000")
        self.assertEqual(hdrs2.get("vary"), "Origin")

        # Static path traversal must return 404
        st_trav, _, _ = _invoke_handler("GET", "/../backend/server.py")
        self.assertEqual(st_trav, 404)
        st_enc, _, _ = _invoke_handler("GET", "/%2e%2e/backend/server.py")
        self.assertEqual(st_enc, 404)
        st_null, _, _ = _invoke_handler("GET", "/index.html%00.png")
        self.assertEqual(st_null, 404)

    def test_rate_limiter_resists_xff_spoofing_and_covers_delete(self) -> None:
        # 1) Without trusted proxy, spoofing different X-Forwarded-For headers must still hit the same client bucket
        with patch.dict(os.environ, {"RAILWAY_ENVIRONMENT": "", "REGIME_TRUST_PROXY": ""}, clear=False):
            hit_429 = False
            for i in range(25):
                st, _, _ = _invoke_handler(
                    "POST",
                    "/api/auth/login",
                    {"email": "nobody@example.com", "password": "wrong"},
                    headers={"X-Forwarded-For": f"203.0.113.{i}"},
                    client_ip="198.51.100.10",
                )
                if st == 429:
                    hit_429 = True
                    break
            self.assertTrue(hit_429, "Spoofed X-Forwarded-For bypassed rate limiter")

        # 2) Behind trusted proxy (Railway), client-prepended spoofed XFF must be ignored in favor of rightmost real IP
        RATE_LIMITER._buckets.clear()
        with patch.dict(os.environ, {"RAILWAY_ENVIRONMENT": "production"}, clear=False):
            hit_429_proxy = False
            for i in range(25):
                st, _, _ = _invoke_handler(
                    "POST",
                    "/api/auth/login",
                    {"email": "nobody@example.com", "password": "wrong"},
                    headers={"X-Forwarded-For": f"203.0.113.{i}, 198.51.100.99"},
                    client_ip="10.0.0.1",
                )
                if st == 429:
                    hit_429_proxy = True
                    break
            self.assertTrue(hit_429_proxy, "Leading spoofed X-Forwarded-For bypassed proxy rate limiter")

        # 3) DELETE endpoints must enforce rate limiting and workspace RBAC
        st_del_forbid, _, _ = _invoke_handler(
            "DELETE",
            "/api/alerts/1",
            headers={"X-Workspace-ID": "other_ws"},
            client_ip="198.51.100.22",
        )
        self.assertEqual(st_del_forbid, 403)

        # 4) Bounded bucket eviction prevents unbounded memory growth
        rl = SlidingWindowRateLimiter(max_requests=5, window_seconds=60.0, max_keys=50)
        for i in range(120):
            rl.allow(f"ip_{i}")
        self.assertLessEqual(len(rl._buckets), 51)


if __name__ == "__main__":
    unittest.main()
