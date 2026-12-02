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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

FRONTEND_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))

import api_service  # noqa: E402
from openapi_spec import get_api_docs_html, get_openapi_spec  # noqa: E402


mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


def _query_to_dict(query_string: str) -> Dict[str, Any]:
    parsed = parse_qs(query_string, keep_blank_values=False)
    return {k: v[-1] for k, v in parsed.items() if v}


class QuantDashboardHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the full REST API, OpenAPI explorer, and static frontend."""

    server_version = "RegimeQuantTerminal/3.0"

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[HTTP] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        # Strict allow_nan=False enforces Global Gate #3 on every single API response
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Workspace-ID, X-API-Key")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_static(self, req_path: str) -> None:
        rel = req_path.lstrip("/")
        if not rel or rel == "/":
            rel = "index.html"
        target = os.path.abspath(os.path.join(FRONTEND_DIR, rel))
        if not target.startswith(FRONTEND_DIR) or not os.path.isfile(target):
            self._send_json(404, {"error": f"Resource not found: {req_path}"})
            return

        ctype, _ = mimetypes.guess_type(target)
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype = f"{ctype}; charset=utf-8"

        try:
            with open(target, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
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
        status, ws_id, _, err = api_service.REGISTRY.auth.resolve_request_context(
            workspace_header=ws_hdr, api_key_header=key_hdr, min_role=min_role
        )
        return status, ws_id, err

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Workspace-ID, X-API-Key")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = _query_to_dict(parsed.query)

        if path in ("/api/health", "/health"):
            self._send_json(200, {"status": "ok", "version": "7.0"})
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
        elif path == "/api/workspaces":
            self._send_json(*api_service.handle_list_workspaces())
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
        try:
            body = self._read_json_body()
        except OverflowError as exc:
            self._send_json(413, {"error": str(exc)})
            return
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body."})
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
        elif path == "/api/drift":
            self._send_json(*api_service.handle_drift(body))
        elif path == "/api/factors":
            self._send_json(*api_service.handle_factors(body))
        elif path == "/api/copilot":
            self._send_json(*api_service.handle_copilot(body))
        elif path == "/api/workspaces":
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
        m_exp = re.match(r"^/api/experiments/(\d+)$", path)
        if m_exp:
            self._send_json(*api_service.handle_delete_experiment(int(m_exp.group(1))))
            return
        m_alert = re.match(r"^/api/alerts/(\d+)$", path)
        if m_alert:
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
        self._send_json(404, {"error": f"Unknown DELETE endpoint: {path}"})


def run(host: str = "127.0.0.1", port: int | None = None) -> None:
    listen_port = port if port is not None else int(os.environ.get("PORT", "5000"))
    listen_host = os.environ.get("HOST", host)
    httpd = ThreadingHTTPServer((listen_host, listen_port), QuantDashboardHandler)
    print(f"REGIME Quant Terminal v3.0 running at http://{listen_host}:{listen_port}")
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
