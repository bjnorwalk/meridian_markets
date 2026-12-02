"""
regime_sdk/client.py
--------------------

Typed Python client for Jupyter notebooks & automated quant pipelines.
Supports both remote HTTP transport (http://127.0.0.1:5000) and direct
in-process execution (`in_process=True`) for zero-overhead local / CI use.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import pandas as pd


class RegimeClient:
    """Client for REGIME Quantitative Markov Terminal API (v7.0)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5000",
        workspace_id: str = "default",
        api_key: str = "",
        in_process: bool = False,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.workspace_id = workspace_id
        self.api_key = api_key
        self.in_process = in_process
        self.timeout = timeout
        self._svc = None
        if in_process:
            backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
            if backend_dir not in sys.path:
                sys.path.insert(0, backend_dir)
            import api_service

            self._svc = api_service

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.workspace_id:
            h["X-Workspace-ID"] = self.workspace_id
        if self.api_key:
            h["X-API-Key"] = self.api_key
        return h

    def _call_get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        if self.in_process and self._svc is not None:
            dispatch = {
                "/api/dashboard": lambda: self._svc.handle_dashboard(params),
                "/api/datasets": lambda: self._svc.handle_datasets(),
                "/api/plugins": lambda: self._svc.handle_list_plugins(),
                "/api/lineage": lambda: self._svc.handle_list_lineage(self.workspace_id),
            }
            if path in dispatch:
                st, payload = dispatch[path]()
                if st >= 400:
                    raise RuntimeError(payload.get("error", f"HTTP {st}"))
                return payload
        qs = urllib.parse.urlencode(params)
        url = f"{self.base_url}{path}{('?' + qs) if qs else ''}"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call_post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if self.in_process and self._svc is not None:
            dispatch = {
                "/api/backtest": lambda: self._svc.handle_backtest(body),
                "/api/montecarlo": lambda: self._svc.handle_montecarlo(body),
                "/api/hsmm-bocpd": lambda: self._svc.handle_hsmm_bocpd(body),
                "/api/options/hedge": lambda: self._svc.handle_options_hedge(body),
                "/api/execution/backtest": lambda: self._svc.handle_execution_backtest(body),
                "/api/factors": lambda: self._svc.handle_factors(body),
                "/api/drift": lambda: self._svc.handle_drift(body),
                "/api/copilot": lambda: self._svc.handle_copilot(body),
                "/api/lineage": lambda: self._svc.handle_create_lineage(body, workspace_id=self.workspace_id),
                "/api/lineage/replay": lambda: self._svc.handle_replay_lineage(body, workspace_id=self.workspace_id),
            }
            if path in dispatch:
                st, payload = dispatch[path]()
                if st >= 400:
                    raise RuntimeError(payload.get("error", f"HTTP {st}"))
                return payload
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body, allow_nan=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    # ---------------- High-Level Research Helpers ----------------

    def dashboard(
        self,
        dataset: str = "sp500",
        regime_mode: str = "t_hmm_3",
        threshold: float = 0.005,
        start_date: str = "",
        end_date: str = "",
    ) -> Dict[str, Any]:
        return self._call_get(
            "/api/dashboard",
            {
                "dataset": dataset,
                "regime_mode": regime_mode,
                "threshold": threshold,
                "start_date": start_date,
                "end_date": end_date,
            },
        )

    def transition_matrix_df(self, dataset: str = "sp500", regime_mode: str = "returns_3") -> pd.DataFrame:
        dash = self.dashboard(dataset=dataset, regime_mode=regime_mode)
        names = [s["name"] for s in dash["states"]]
        return pd.DataFrame(dash["matrix"], index=names, columns=names)

    def regime_stats_df(self, dataset: str = "sp500", regime_mode: str = "returns_3") -> pd.DataFrame:
        dash = self.dashboard(dataset=dataset, regime_mode=regime_mode)
        return pd.DataFrame(dash["regime_stats"])

    def backtest(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/backtest", kwargs)

    def monte_carlo(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/montecarlo", kwargs)

    def hsmm_bocpd(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/hsmm-bocpd", kwargs)

    def options_hedge(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/options/hedge", kwargs)

    def execution_backtest(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/execution/backtest", kwargs)

    def factors(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/factors", kwargs)

    def drift(self, **kwargs: Any) -> Dict[str, Any]:
        return self._call_post("/api/drift", kwargs)

    def copilot(self, query: str, **context: Any) -> Dict[str, Any]:
        return self._call_post("/api/copilot", {"query": query, **context})

    def create_lineage(self, name: str, dataset: str = "sp500", regime_mode: str = "returns_3", seed: int = 2026) -> Dict[str, Any]:
        return self._call_post(
            "/api/lineage",
            {"name": name, "dataset": dataset, "regime_mode": regime_mode, "seed": seed},
        )

    def replay_lineage(self, manifest_id: str) -> Dict[str, Any]:
        return self._call_post("/api/lineage/replay", {"manifest_id": manifest_id})

    def list_plugins(self) -> Dict[str, List[Dict[str, str]]]:
        res = self._call_get("/api/plugins")
        return res.get("plugins", res)
