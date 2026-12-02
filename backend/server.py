"""
server.py
---------

Unified zero-dependency HTTP server for the REGIME Quantitative Markov Terminal.
Serves all Phase 1–5 REST endpoints, OpenAPI 3.1 docs, strict allow_nan=False
JSON responses, and static frontend assets on http://127.0.0.1:5000.

Run:
    python backend/server.py
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import time
from collections import deque
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

FRONTEND_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))

import api_service  # noqa: E402
from briefings_and_shares import DailyBriefingScheduler  # noqa: E402
from db_adapter import get_database_status  # noqa: E402
from openapi_spec import get_api_docs_html, get_openapi_spec  # noqa: E402


mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("application/manifest+json", ".webmanifest")


def _query_to_dict(query_string: str) -> Dict[str, Any]:
    parsed = parse_qs(query_string, keep_blank_values=False)
    return {k: v[-1] for k, v in parsed.items() if v}


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter for production hardening."""

    def __init__(self, max_requests: int = 240, window_seconds: float = 60.0, max_keys: int = 10_000) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def allow(self, key: str, limit_override: Optional[int] = None) -> tuple[bool, int]:
        cap = limit_override or self.max_requests
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._buckets) > self.max_keys:
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) > self.max_keys:
                    self._buckets.clear()
            q = self._buckets.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= cap:
                return False, 0
            q.append(now)
            return True, max(0, cap - len(q))


RATE_LIMITER = SlidingWindowRateLimiter(max_requests=300, window_seconds=60.0)

STRICT_RATE_LIMIT_PATHS = frozenset(
    {
        "/api/auth/login",
        "/api/auth/register",
        "/api/copilot",
        "/api/copilot/stream",
        "/api/workspaces",
    }
)

HEAVY_RATE_LIMIT_PATHS = frozenset(
    {
        "/api/fetch",
        "/api/backtest/robustness",
        "/api/copula-mc",
        "/api/briefings/run",
        "/api/alerts/evaluate",
        "/api/upload",
    }
)


class QuantDashboardHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the full REST API, OpenAPI explorer, Guided & Pro frontends."""

    server_version = "RegimeQuantTerminal/13.5"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[HTTP] {self.address_string()} - {format % args}\n")

    def _is_https_request(self) -> bool:
        explicit = (os.environ.get("REGIME_COOKIE_SECURE") or "").strip().lower()
        if explicit in ("0", "false", "no"):
            return False
        if explicit in ("1", "true", "yes"):
            return True
        proto = (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
        if proto == "https":
            return True
        return bool(os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID"))

    def _session_cookie_header(self, token: str, max_age: int = 2592000) -> str:
        secure_attr = "; Secure" if self._is_https_request() else ""
        return f"regime_session={token}; Path=/; HttpOnly; SameSite=Lax{secure_attr}; Max-Age={max_age}"

    def _cors_origin_header(self) -> Optional[str]:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return None
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return None
        host_hdr = (self.headers.get("Host") or "").strip().lower()
        if host_hdr and parsed.netloc.lower() == host_hdr:
            return origin
        if (parsed.hostname or "").lower() in ("127.0.0.1", "localhost"):
            return origin
        raw_allowed = os.environ.get("REGIME_ALLOWED_ORIGINS") or ""
        allowed = {o.strip().rstrip("/") for o in raw_allowed.split(",") if o.strip()}
        if origin.rstrip("/") in allowed:
            return origin
        return None

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")

    def _send_cors_headers(self) -> None:
        allowed_origin = self._cors_origin_header()
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, X-Workspace-ID, X-API-Key, X-Session-Token, Authorization",
            )

    def _extract_session_token(self) -> Optional[str]:
        hdr = self.headers.get("X-Session-Token")
        if hdr and hdr.strip():
            return hdr.strip()
        auth_hdr = self.headers.get("Authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            return auth_hdr[7:].strip()
        cookie_hdr = self.headers.get("Cookie")
        if cookie_hdr:
            try:
                c = SimpleCookie()
                c.load(cookie_hdr)
                if "regime_session" in c:
                    return c["regime_session"].value
            except Exception:
                pass
        return None

    def _client_ip(self) -> str:
        trust_proxy = (os.environ.get("REGIME_TRUST_PROXY") or "").strip().lower() in ("1", "true", "yes") or bool(
            os.environ.get("RAILWAY_ENVIRONMENT") or os.environ.get("RAILWAY_PROJECT_ID")
        )
        if trust_proxy:
            fwd = self.headers.get("X-Forwarded-For")
            if fwd:
                parts = [p.strip() for p in fwd.split(",") if p.strip()]
                if parts:
                    try:
                        hops = max(1, int(os.environ.get("REGIME_TRUSTED_PROXY_HOPS", "1")))
                    except ValueError:
                        hops = 1
                    idx = max(0, len(parts) - hops)
                    return parts[idx]
        return self.client_address[0] if self.client_address else "local"

    def _check_rate_limit(self, path: str) -> bool:
        if not path.startswith("/api/"):
            return True
        if path in STRICT_RATE_LIMIT_PATHS:
            tier, cap = "s", 20
        elif path in HEAVY_RATE_LIMIT_PATHS:
            tier, cap = "h", 60
        else:
            tier, cap = "g", 300
        ok, remaining = RATE_LIMITER.allow(f"{self._client_ip()}:{tier}", limit_override=cap)
        if not ok:
            self._send_json(429, {"error": "Rate limit exceeded. Please wait a moment and try again."})
            return False
        self._last_rl_remaining = remaining
        return True

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        # Strict allow_nan=False enforces Global Gate #3 on every single API response
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_security_headers()
        self._send_cors_headers()
        self.send_header("Cache-Control", "no-store")
        if hasattr(self, "_last_rl_remaining"):
            self.send_header("X-RateLimit-Remaining", str(self._last_rl_remaining))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _serve_quote_sse(self, params: Dict[str, Any]) -> None:
        """Stream live quotes over Server-Sent Events (SSE) using the shared TTL cache."""
        interval = max(5.0, min(float(params.get("interval", 15)), 60.0))
        max_events_raw = params.get("max_events")
        max_events = max(1, min(int(max_events_raw), 200)) if max_events_raw not in (None, "") else 40
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Connection", "keep-alive")
        self._send_security_headers()
        self._send_cors_headers()
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        for idx in range(max_events):
            st, payload = api_service.handle_live_quotes(params)
            if st != 200:
                break
            chunk = f"event: quotes\ndata: {json.dumps(payload, separators=(',', ':'), allow_nan=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                break
            if idx + 1 >= max_events:
                break
            # Sleep in short slices so disconnect/shutdown exits promptly
            end_t = time.monotonic() + interval
            while time.monotonic() < end_t:
                time.sleep(min(0.5, max(0.05, end_t - time.monotonic())))

    def _serve_copilot_sse(self, body: Dict[str, Any], workspace_id: str) -> None:
        """Stream Groq-powered grounded Copilot response over Server-Sent Events (SSE)."""
        try:
            gen = api_service.handle_copilot_stream(body, workspace_id=workspace_id)
            first_ev, first_payload = next(gen)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except StopIteration:
            self._send_json(500, {"error": "Copilot stream produced no events."})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Connection", "close")
        self._send_security_headers()
        self._send_cors_headers()
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _emit(ev_name: str, payload: Dict[str, Any]) -> bool:
            chunk = f"event: {ev_name}\ndata: {json.dumps(payload, separators=(',', ':'), allow_nan=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return False

        if not _emit(first_ev, first_payload):
            return
        for ev_name, payload in gen:
            if not _emit(ev_name, payload):
                break

    def _serve_static(self, req_path: str) -> None:
        if "\x00" in req_path:
            self._send_json(404, {"error": "Resource not found."})
            return
        rel = unquote(req_path).lstrip("/")
        if "\x00" in rel:
            self._send_json(404, {"error": "Resource not found."})
            return
        if not rel or rel in ("/", "terminal", "terminal/", "pro", "pro/"):
            rel = "index.html"
        elif rel in ("simple", "simple/", "guided", "guided/"):
            rel = "simple.html"
        target = os.path.abspath(os.path.join(FRONTEND_DIR, rel))
        try:
            in_bounds = os.path.commonpath([FRONTEND_DIR, target]) == FRONTEND_DIR
        except ValueError:
            in_bounds = False
        if not in_bounds or not os.path.isfile(target):
            self._send_json(404, {"error": f"Resource not found: {req_path}"})
            return

        ctype, _ = mimetypes.guess_type(target)
        if rel == "manifest.json":
            ctype = "application/manifest+json; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        elif ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"

        try:
            with open(target, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._send_security_headers()
            self.send_header("Cache-Control", "no-cache")
            if rel == "sw.js":
                self.send_header("Service-Worker-Allowed", "/")
            self.end_headers()
            self.wfile.write(data)
        except OSError as exc:
            self._send_json(500, {"error": f"Failed to read asset: {exc}"})

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length > 20_000_000:
            raise OverflowError("Request payload too large.")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _resolve_workspace(self, min_role: str = "viewer") -> tuple[int, str, str | None]:
        ws_hdr = self.headers.get("X-Workspace-ID")
        key_hdr = self.headers.get("X-API-Key")
        # If signed in with a user session and not explicitly targeting an enterprise API workspace, isolate to user_<id>
        if not ws_hdr and not key_hdr:
            user = api_service.REGISTRY.users.resolve_session(self._extract_session_token())
            if user is not None:
                return 200, str(user["workspace_id"]), None
        status, ws_id, _, err = api_service.REGISTRY.auth.resolve_request_context(
            workspace_header=ws_hdr, api_key_header=key_hdr, min_role=min_role
        )
        return status, ws_id, err

    def _require_authenticated_actor(self, min_role: str = "viewer") -> tuple[int, str, str | None]:
        """Require either a signed-in user session or a valid workspace X-API-Key."""
        ws_hdr = (self.headers.get("X-Workspace-ID") or "").strip()
        key_hdr = (self.headers.get("X-API-Key") or "").strip()
        if key_hdr:
            status, ws_id, _, err = api_service.REGISTRY.auth.resolve_request_context(
                workspace_header=ws_hdr or None, api_key_header=key_hdr, min_role=min_role
            )
            return status, ws_id, err
        user = api_service.REGISTRY.users.resolve_session(self._extract_session_token())
        if user is not None:
            return 200, str(user["workspace_id"]), None
        return 401, "", "Authentication required. Sign in or provide a valid X-API-Key header."

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_security_headers()
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = _query_to_dict(parsed.query)
        if not self._check_rate_limit(path):
            return

        if path in ("/api/health", "/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "version": "13.5",
                    "database": get_database_status(api_service.REGISTRY.db_target),
                },
            )
        elif path == "/api/data/status":
            self._send_json(*api_service.handle_data_status())
        elif path == "/api/quotes/live":
            self._send_json(*api_service.handle_live_quotes(params))
        elif path == "/api/quotes/stream":
            self._serve_quote_sse(params)
        elif path == "/api/market/intelligence":
            self._send_json(*api_service.handle_market_intelligence(params))
        elif path == "/api/macro/fred":
            self._send_json(*api_service.handle_fred_macro(params))
        elif path == "/api/auth/me":
            self._send_json(*api_service.handle_auth_me(self._extract_session_token()))
        elif path == "/api/watchlist":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            allow_net = str(params.get("allow_network", "true")).lower() not in ("0", "false", "no")
            self._send_json(*api_service.handle_watchlist_get(workspace_id=ws_id, allow_network=allow_net))
        elif path == "/api/ticker/context":
            self._send_json(*api_service.handle_ticker_context(params))
        elif path == "/api/simple/pulse":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_simple_pulse(params, workspace_id=ws_id))
        elif path == "/api/openapi.json":
            self._send_json(200, get_openapi_spec())
        elif path in ("/api/docs", "/docs"):
            self._send_html(200, get_api_docs_html())
        elif path in ("/api/datasets", "/datasets"):
            self._send_json(*api_service.handle_datasets())
        elif path == "/api/tickers/search":
            self._send_json(*api_service.handle_ticker_search(params))
        elif path in ("/api/states", "/states"):
            self._send_json(*api_service.handle_states(params))
        elif path in ("/api/matrix", "/matrix"):
            self._send_json(*api_service.handle_matrix(params))
        elif path in ("/api/dashboard", "/dashboard"):
            self._send_json(*api_service.handle_dashboard(params))
        elif path == "/api/experiments":
            self._send_json(*api_service.handle_list_experiments())
        elif path == "/api/alerts":
            self._send_json(*api_service.handle_list_alerts())
        elif path == "/api/paper/portfolios":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_paper_list(workspace_id=ws_id))
        elif path == "/api/portfolio/overview":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_overview(params, workspace_id=ws_id))
        elif path == "/api/portfolio/accounting":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_accounting(params, workspace_id=ws_id))
        elif path == "/api/briefings/preview":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_briefing_preview(params, workspace_id=ws_id))
        elif path == "/api/briefings/channels":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_briefing_channels_list(workspace_id=ws_id))
        elif path == "/api/shares":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_share_list(workspace_id=ws_id))
        elif path.startswith("/api/shares/"):
            token = unquote(path.split("/api/shares/", 1)[1].strip("/"))
            self._send_json(*api_service.handle_share_resolve(token))
        elif path == "/api/workspaces":
            st, ws_id, err = self._require_authenticated_actor("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_list_workspaces(workspace_id=ws_id))
        elif path == "/api/lineage":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_list_lineage(workspace_id=ws_id))
        elif path == "/api/plugins":
            self._send_json(*api_service.handle_list_plugins())
        elif path.startswith("/api/jobs/"):
            job_id = path.split("/api/jobs/", 1)[1].strip("/")
            self._send_json(*api_service.handle_get_job(job_id))
        elif path.startswith("/api/"):
            self._send_json(404, {"error": f"Unknown API endpoint: {path}"})
        else:
            self._serve_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if not self._check_rate_limit(path):
            return
        try:
            body = self._read_json_body()
        except OverflowError as exc:
            self._send_json(413, {"error": str(exc)})
            return
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        if path == "/api/auth/register":
            st, res = api_service.handle_auth_register(body)
            hdrs = {"Set-Cookie": self._session_cookie_header(res["session_token"], max_age=2592000)} if st == 200 else None
            self._send_json(st, res, extra_headers=hdrs)
            return
        elif path == "/api/auth/login":
            st, res = api_service.handle_auth_login(body)
            hdrs = {"Set-Cookie": self._session_cookie_header(res["session_token"], max_age=2592000)} if st == 200 else None
            self._send_json(st, res, extra_headers=hdrs)
            return
        elif path == "/api/auth/logout":
            st, res = api_service.handle_auth_logout(self._extract_session_token())
            self._send_json(st, res, extra_headers={"Set-Cookie": self._session_cookie_header("", max_age=0)})
            return
        elif path == "/api/watchlist":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_watchlist_add(body, workspace_id=ws_id))
            return
        elif path == "/api/watchlist/remove":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_watchlist_remove(str(body.get("symbol") or ""), workspace_id=ws_id))
            return
        elif path == "/api/portfolio/crash-test":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_crash_test(body, workspace_id=ws_id))
            return
        elif path == "/api/portfolio/dca-plan":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_dca_plan(body, workspace_id=ws_id))
            return
        elif path == "/api/portfolio/import-csv":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_import_csv(body, workspace_id=ws_id))
            return
        elif path == "/api/data/refresh":
            self._send_json(*api_service.handle_data_refresh(body))
            return

        if path in ("/api/predict", "/predict"):
            self._send_json(*api_service.handle_predict(body))
        elif path in ("/api/recommend", "/recommend"):
            self._send_json(*api_service.handle_recommend(body))
        elif path in ("/api/montecarlo", "/montecarlo"):
            self._send_json(*api_service.handle_montecarlo(body))
        elif path == "/api/montecarlo/shock":
            self._send_json(*api_service.handle_montecarlo_shock(body))
        elif path in ("/api/backtest", "/backtest"):
            self._send_json(*api_service.handle_backtest(body))
        elif path == "/api/backtest/portfolio":
            self._send_json(*api_service.handle_portfolio_backtest(body))
        elif path == "/api/backtest/robustness":
            self._send_json(*api_service.handle_robustness_audit(body))
        elif path in ("/api/upload", "/upload"):
            self._send_json(*api_service.handle_upload(body))
        elif path == "/api/fetch":
            self._send_json(*api_service.handle_fetch(body))
        elif path == "/api/cross-market":
            self._send_json(*api_service.handle_cross_market(body))
        elif path == "/api/macro-transitions":
            self._send_json(*api_service.handle_macro_transitions(body))
        elif path == "/api/experiments":
            self._send_json(*api_service.handle_save_experiment(body))
        elif path == "/api/alerts":
            self._send_json(*api_service.handle_create_alert(body))
        elif path == "/api/alerts/evaluate":
            self._send_json(*api_service.handle_evaluate_alerts(body))
        elif path == "/api/report/markdown":
            self._send_json(*api_service.handle_report_markdown(body))
        elif path == "/api/jobs":
            self._send_json(*api_service.handle_submit_job(body))
        elif path == "/api/hsmm-bocpd":
            self._send_json(*api_service.handle_hsmm_bocpd(body))
        elif path == "/api/copula-mc":
            self._send_json(*api_service.handle_copula_mc(body))
        elif path == "/api/options/surface":
            self._send_json(*api_service.handle_options_surface(body))
        elif path == "/api/options/hedge":
            self._send_json(*api_service.handle_options_hedge(body))
        elif path == "/api/execution/backtest":
            self._send_json(*api_service.handle_execution_backtest(body))
        elif path == "/api/paper/portfolios":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_paper_create(body, workspace_id=ws_id))
        elif path == "/api/paper/rebalance":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_paper_rebalance(body, workspace_id=ws_id))
        elif path == "/api/paper/reset":
            st, ws_id, err = self._resolve_workspace("admin")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_paper_reset(body, workspace_id=ws_id))
        elif path == "/api/portfolio/create":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_create(body, workspace_id=ws_id))
        elif path == "/api/portfolio/template":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_template(body, workspace_id=ws_id))
        elif path == "/api/portfolio/position":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_upsert_position(body, workspace_id=ws_id))
        elif path == "/api/portfolio/position/delete":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_remove_position(body, workspace_id=ws_id))
        elif path == "/api/portfolio/rebalance":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_rebalance(body, workspace_id=ws_id))
        elif path == "/api/portfolio/transactions":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_add_transaction(body, workspace_id=ws_id))
        elif path == "/api/portfolio/transactions/delete":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_delete_transaction(body, workspace_id=ws_id))
        elif path == "/api/portfolio/sync-dividends":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_sync_dividends(body, workspace_id=ws_id))
        elif path == "/api/briefings/channels":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_briefing_channel_create(body, workspace_id=ws_id))
        elif path == "/api/briefings/run":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_briefing_run(body, workspace_id=ws_id))
        elif path == "/api/shares":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_share_create(body, workspace_id=ws_id))
        elif path == "/api/drift":
            self._send_json(*api_service.handle_drift(body))
        elif path == "/api/factors":
            self._send_json(*api_service.handle_factors(body))
        elif path == "/api/copilot":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_copilot(body, workspace_id=ws_id))
        elif path == "/api/copilot/stream":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._serve_copilot_sse(body, workspace_id=ws_id)
        elif path == "/api/workspaces":
            st, _, err = self._require_authenticated_actor("admin")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_create_workspace(body))
        elif path == "/api/lineage":
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_create_lineage(body, workspace_id=ws_id))
        elif path == "/api/lineage/replay":
            st, ws_id, err = self._resolve_workspace("viewer")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_replay_lineage(body, workspace_id=ws_id))
        else:
            self._send_json(404, {"error": f"Unknown API endpoint: {path}"})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if not self._check_rate_limit(path):
            return
        m_exp = re.match(r"^/api/experiments/(\d+)$", path)
        if m_exp:
            st, _, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_delete_experiment(int(m_exp.group(1))))
            return
        m_alert = re.match(r"^/api/alerts/(\d+)$", path)
        if m_alert:
            st, _, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_delete_alert(int(m_alert.group(1))))
            return
        m_pf = re.match(r"^/api/portfolio/(\d+)$", path)
        if m_pf:
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_portfolio_delete(int(m_pf.group(1)), workspace_id=ws_id))
            return
        m_ch = re.match(r"^/api/briefings/channels/(\d+)$", path)
        if m_ch:
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            self._send_json(*api_service.handle_briefing_channel_delete(int(m_ch.group(1)), workspace_id=ws_id))
            return
        if path.startswith("/api/shares/"):
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            sid = unquote(path.split("/api/shares/", 1)[1].strip("/"))
            self._send_json(*api_service.handle_share_revoke(sid, workspace_id=ws_id))
            return
        if path.startswith("/api/watchlist/"):
            st, ws_id, err = self._resolve_workspace("researcher")
            if st != 200:
                self._send_json(st, {"error": err})
                return
            sym = unquote(path.split("/api/watchlist/", 1)[1].strip("/"))
            self._send_json(*api_service.handle_watchlist_remove(sym, workspace_id=ws_id))
            return
        self._send_json(404, {"error": f"Unknown DELETE endpoint: {path}"})


def run(host: str = "127.0.0.1", port: int | None = None) -> None:
    listen_port = port if port is not None else int(os.environ.get("PORT", "5000"))
    listen_host = os.environ.get("HOST", host)
    # Hydrate real core market series (SP500, QQQ, TLT, GLD, VIX, VIX3M) from Alpaca/Yahoo before serving
    hyd = api_service.REGISTRY.hydrate_live_core_datasets(force_refresh=False)
    db_info = get_database_status(api_service.REGISTRY.db_target)
    print(f"[REGIME v13.5] Database engine: {db_info['engine']} (shared persistent cache enabled)")
    print(f"[REGIME v13.5] Hydrated {hyd.get('count', 0)} live core market series: {hyd.get('hydrated', [])}")
    # Pre-warm FRED Macro Regime Pack (T10Y2Y, BAMLH0A0HYM2, DGS10, DTWEXBGS) asynchronously
    threading.Thread(
        target=lambda: api_service.REGISTRY.realtime.get_fred_macro_snapshot(force_refresh=False, allow_network=True),
        name="fred-macro-warmup",
        daemon=True,
    ).start()
    eod_hour = int(os.environ.get("REGIME_EOD_UTC_HOUR", "21"))
    scheduler = DailyBriefingScheduler(api_service.run_scheduled_eod_briefings, utc_hour=eod_hour)
    scheduler.start()
    httpd = ThreadingHTTPServer((listen_host, listen_port), QuantDashboardHandler)
    print(f"REGIME Quant Terminal v13.5 running at http://{listen_host}:{listen_port} (EOD scheduler @{eod_hour:02d}:00 UTC)")
    print(f"Guided Investor View: http://{listen_host}:{listen_port}/simple")
    print(f"OpenAPI Docs: http://{listen_host}:{listen_port}/api/docs")
    print(f"Serving frontend from: {FRONTEND_DIR}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    run()
