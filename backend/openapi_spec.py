"""
openapi_spec.py
---------------

Phase 5 OpenAPI 3.1 Specification & Interactive Dark API Docs HTML page
served directly at /api/openapi.json and /api/docs with zero external dependencies.
"""

from __future__ import annotations

from typing import Any, Dict


def get_openapi_spec() -> Dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "REGIME // Quantitative Markov Market Terminal API",
            "version": "7.0.0",
            "description": (
                "Full institutional quantitative regime API (Phases 1–10): discrete Markov chains, "
                "Gaussian & heavy-tailed Student-t HMMs, HSMM duration hazards, causal BOCPD, "
                "MS-GARCH Student-t Copula Monte Carlo, Options/VRP Conditional Tail-Hedge Lab, "
                "Execution Microstructure & Tax-Lot Ledger, Paper Trading & Circuit Breakers, "
                "Model-Drift Brier/PSI Monitor, 5-Factor Regime Attribution, Grounded AI Quant Copilot, "
                "Multi-Tenant Workspaces, SHA-256 Experiment Lineage Replay, and Plugin Hooks."
            ),
        },
        "paths": {
            "/api/health": {"get": {"summary": "Health check", "responses": {"200": {"description": "Healthy"}}}},
            "/api/datasets": {"get": {"summary": "List built-in, companion, fetched, and uploaded datasets", "responses": {"200": {"description": "Dataset list"}}}},
            "/api/dashboard": {
                "get": {
                    "summary": "Compute full Markov / HMM quantitative snapshot",
                    "parameters": [
                        {"name": "dataset", "in": "query", "schema": {"type": "string", "default": "sp500"}},
                        {"name": "regime_mode", "in": "query", "schema": {"type": "string", "enum": ["returns_3", "returns_5", "volatility_4", "hmm_3", "hmm_4"]}},
                        {"name": "threshold", "in": "query", "schema": {"type": "number", "default": 0.005}},
                        {"name": "start_date", "in": "query", "schema": {"type": "string"}},
                        {"name": "end_date", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {"200": {"description": "Dashboard quantitative snapshot"}, "400": {"description": "Invalid parameters"}},
                }
            },
            "/api/upload": {"post": {"summary": "Upload and persist a custom CSV price series", "responses": {"200": {"description": "Dataset registered"}}}},
            "/api/tickers/search": {"get": {"summary": "Live ticker & company-name autocomplete search (Yahoo Finance + curated catalog)", "responses": {"200": {"description": "Matching tickers"}}}},
            "/api/fetch": {"post": {"summary": "Fetch and cache a live market/macro series (Yahoo Finance primary + FRED/Stooq fallback)", "responses": {"200": {"description": "Series fetched"}}}},
            "/api/predict": {"post": {"summary": "Multi-step probability trajectory, simulation & recommendations", "responses": {"200": {"description": "Forecast payload"}}}},
            "/api/montecarlo": {"post": {"summary": "Regime-conditioned Monte Carlo price fan & VaR/CVaR", "responses": {"200": {"description": "Monte Carlo results"}}}},
            "/api/montecarlo/shock": {"post": {"summary": "Scenario shock Monte Carlo vs paired baseline", "responses": {"200": {"description": "Shock comparison"}}}},
            "/api/backtest": {"post": {"summary": "Strict walk-forward single-asset regime backtest", "responses": {"200": {"description": "Backtest results"}}}},
            "/api/backtest/portfolio": {"post": {"summary": "Multi-asset walk-forward regime portfolio backtest", "responses": {"200": {"description": "Portfolio backtest"}}}},
            "/api/backtest/robustness": {"post": {"summary": "2D sensitivity grid, block permutation test & Deflated Sharpe Ratio", "responses": {"200": {"description": "Robustness audit"}}}},
            "/api/cross-market": {"post": {"summary": "Regime-conditioned correlation matrices & lead-lag mutual information", "responses": {"200": {"description": "Cross-market analytics"}}}},
            "/api/macro-transitions": {"post": {"summary": "Exogenous macro-conditioned multinomial logistic transitions", "responses": {"200": {"description": "Macro transition parameters"}}}},
            "/api/experiments": {
                "get": {"summary": "List saved experiments from SQLite", "responses": {"200": {"description": "Experiments list"}}},
                "post": {"summary": "Save a quantitative experiment snapshot to SQLite", "responses": {"200": {"description": "Saved experiment"}}},
            },
            "/api/alerts": {
                "get": {"summary": "List alert rules and triggered alert events", "responses": {"200": {"description": "Alerts state"}}},
                "post": {"summary": "Create a new regime alert rule", "responses": {"200": {"description": "Alert rule created"}}},
            },
            "/api/alerts/evaluate": {"post": {"summary": "Idempotently evaluate enabled alert rules", "responses": {"200": {"description": "Evaluation summary"}}}},
            "/api/report/markdown": {"post": {"summary": "Generate a publication-grade Markdown research tear sheet", "responses": {"200": {"description": "Markdown memo"}}}},
            "/api/jobs": {"post": {"summary": "Submit an async background compute job (montecarlo/robustness/portfolio)", "responses": {"202": {"description": "Job queued"}}}},
            "/api/jobs/{job_id}": {"get": {"summary": "Poll background job status & result", "responses": {"200": {"description": "Job status"}}}},
            "/api/hsmm-bocpd": {"post": {"summary": "Phase 6: HSMM duration hazards, causal BOCPD structural breaks & weekly x daily hierarchy", "responses": {"200": {"description": "HSMM & BOCPD payload"}}}},
            "/api/copula-mc": {"post": {"summary": "Phase 6: Multi-asset MS-GARCH(1,1) + Student-t Copula Monte Carlo", "responses": {"200": {"description": "Copula Monte Carlo"}}}},
            "/api/options/surface": {"post": {"summary": "Phase 7: VIX/VIX3M term structure & Variance Risk Premium surface", "responses": {"200": {"description": "Vol surface analytics"}}}},
            "/api/options/hedge": {"post": {"summary": "Phase 7: Conditional regime tail-hedge backtest & BS Greeks", "responses": {"200": {"description": "Tail-hedge results"}}}},
            "/api/execution/backtest": {"post": {"summary": "Phase 8: Microstructure slippage, square-root impact & FIFO/HIFO tax-lot ledger", "responses": {"200": {"description": "Execution simulation"}}}},
            "/api/paper/portfolios": {
                "get": {"summary": "Phase 8: List workspace paper portfolios, orders & circuit-breaker events", "responses": {"200": {"description": "Portfolios"}}},
                "post": {"summary": "Phase 8: Create a SQLite-persisted paper portfolio", "responses": {"200": {"description": "Created portfolio"}}},
            },
            "/api/paper/rebalance": {"post": {"summary": "Phase 8: Idempotent daily paper rebalance with drawdown circuit breaker", "responses": {"200": {"description": "Rebalance result"}}}},
            "/api/paper/reset": {"post": {"summary": "Phase 8: Admin reset of HALTED circuit breaker", "responses": {"200": {"description": "Reset portfolio"}}}},
            "/api/drift": {"post": {"summary": "Phase 8: Live OOS Brier score, calibration curve & PSI drift monitor", "responses": {"200": {"description": "Drift telemetry"}}}},
            "/api/factors": {"post": {"summary": "Phase 9: Regime-conditioned 5-factor OLS attribution (MKT/SMB/HML/MOM/QUAL)", "responses": {"200": {"description": "Factor attribution"}}}},
            "/api/copilot": {"post": {"summary": "Phase 9: Grounded tool-calling AI Quant Copilot with run IDs & JSON citations", "responses": {"200": {"description": "Grounded copilot brief"}}}},
            "/api/workspaces": {
                "get": {"summary": "Phase 10: List multi-tenant workspaces", "responses": {"200": {"description": "Workspaces"}}},
                "post": {"summary": "Phase 10: Provision a tenant workspace & RBAC API key", "responses": {"200": {"description": "Workspace credentials"}}},
            },
            "/api/lineage": {
                "get": {"summary": "Phase 10: List immutable SHA-256 experiment lineage manifests", "responses": {"200": {"description": "Lineage manifests"}}},
                "post": {"summary": "Phase 10: Mint a reproducible SHA-256 lineage manifest", "responses": {"200": {"description": "Saved manifest"}}},
            },
            "/api/lineage/replay": {"post": {"summary": "Phase 10: Replay a SHA-256 manifest and verify bit-for-bit equality (atol=1e-12)", "responses": {"200": {"description": "Replay audit"}}}},
            "/api/plugins": {"get": {"summary": "Phase 10: List registered custom classifier & allocator plugins", "responses": {"200": {"description": "Plugin registry"}}}},
            "/api/portfolio/overview": {"get": {"summary": "Live Portfolio View: NAV, holdings ledger, component risk, regime stress & rebalance ticket", "responses": {"200": {"description": "Portfolio analytics payload"}}}},
            "/api/portfolio/create": {"post": {"summary": "Create a persisted multi-asset portfolio from template or cash", "responses": {"200": {"description": "Created portfolio"}}}},
            "/api/portfolio/template": {"post": {"summary": "Apply a curated allocation template to the active portfolio", "responses": {"200": {"description": "Updated portfolio"}}}},
            "/api/portfolio/position": {"post": {"summary": "Add/update a holding (shares & avg cost) or adjust cash balance", "responses": {"200": {"description": "Updated portfolio"}}}},
            "/api/portfolio/position/delete": {"post": {"summary": "Close or remove a position from the active portfolio", "responses": {"200": {"description": "Updated portfolio"}}}},
            "/api/portfolio/rebalance": {"post": {"summary": "Execute regime-optimal rebalance orders and log fills to the trade blotter", "responses": {"200": {"description": "Rebalance execution result"}}}},
            "/api/portfolio/crash-test": {"post": {"summary": "Phase 12: Estimate dollar & % drawdown across 5 historical stress scenarios", "responses": {"200": {"description": "Crash test matrix"}}}},
            "/api/portfolio/dca-plan": {"post": {"summary": "Phase 12: Markov regime-switching multi-year DCA & wealth goal Monte Carlo", "responses": {"200": {"description": "DCA projection"}}}},
            "/api/portfolio/import-csv": {"post": {"summary": "Phase 12: Import holdings from Fidelity/Schwab/Robinhood/IBKR/generic CSV", "responses": {"200": {"description": "Imported holdings"}}}},
            "/api/portfolio/accounting": {"get": {"summary": "Phase 13: Exact TWR/XIRR, ETF/Stock Overlap X-Ray & Tax-Loss Harvesting Scanner", "responses": {"200": {"description": "Portfolio accounting payload"}}}},
            "/api/portfolio/transactions": {"post": {"summary": "Phase 13: Log dated DEPOSIT/WITHDRAWAL/BUY/SELL/DIVIDEND cash-flow entry", "responses": {"200": {"description": "Updated accounting report"}}}},
            "/api/portfolio/transactions/delete": {"post": {"summary": "Phase 13: Delete a logged portfolio transaction entry", "responses": {"200": {"description": "Updated accounting report"}}}},
            "/api/briefings/preview": {"get": {"summary": "Phase 14: Live EOD Regime & Portfolio Briefing preview, channels & delivery log", "responses": {"200": {"description": "EOD briefing preview"}}}},
            "/api/briefings/channels": {
                "get": {"summary": "Phase 14: List workspace Discord/Slack/Telegram/Webhook channels", "responses": {"200": {"description": "Channel list"}}},
                "post": {"summary": "Phase 14: Register a Discord/Slack/Telegram/Webhook alert channel", "responses": {"200": {"description": "Created channel"}}},
            },
            "/api/briefings/run": {"post": {"summary": "Phase 14: Dispatch idempotent EOD briefing & alerts to enabled channels", "responses": {"200": {"description": "Dispatch summary"}}}},
            "/api/shares": {
                "get": {"summary": "Phase 14: List workspace signed read-only shareable snapshots", "responses": {"200": {"description": "Shares list"}}},
                "post": {"summary": "Phase 14: Mint HMAC-SHA256 signed read-only portfolio or regime snapshot", "responses": {"200": {"description": "Created share token"}}},
            },
            "/api/shares/{token}": {"get": {"summary": "Phase 14: Public read-only HMAC-verified snapshot resolver", "responses": {"200": {"description": "Frozen snapshot"}}}},
            "/api/auth/register": {"post": {"summary": "Phase 11: Register an isolated user account with salted PBKDF2 password", "responses": {"200": {"description": "User + session"}}}},
            "/api/auth/login": {"post": {"summary": "Phase 11: Sign in and receive an HttpOnly session token", "responses": {"200": {"description": "User + session"}}}},
            "/api/auth/me": {"get": {"summary": "Phase 11: Inspect current authenticated user session", "responses": {"200": {"description": "Auth state"}}}},
            "/api/auth/logout": {"post": {"summary": "Phase 11: Invalidate active user session", "responses": {"200": {"description": "Logged out"}}}},
            "/api/watchlist": {
                "get": {"summary": "Phase 11: Get persistent user watchlist with sparklines & risk tiers", "responses": {"200": {"description": "Watchlist"}}},
                "post": {"summary": "Phase 11: Pin a symbol to the user's persistent watchlist", "responses": {"200": {"description": "Updated watchlist"}}},
            },
            "/api/ticker/context": {"get": {"summary": "Phase 11: 52-week range, risk tier & live Yahoo Finance news headlines", "responses": {"200": {"description": "Ticker context"}}}},
            "/api/simple/pulse": {"get": {"summary": "Phase 12: Guided Everyday Investor Market Weather, outlook & news", "responses": {"200": {"description": "Guided pulse payload"}}}},
            "/api/data/status": {"get": {"summary": "Real-time provider health (Alpaca, Yahoo, FRED, Finnhub) & core dataset provenance", "responses": {"200": {"description": "Data status"}}}},
            "/api/data/refresh": {"post": {"summary": "Force refresh core benchmark & macro series from live Alpaca/Yahoo/FRED feeds", "responses": {"200": {"description": "Hydration summary"}}}},
            "/api/quotes/live": {"get": {"summary": "v12.5: Batch real-time quotes via Alpaca Snapshots, Finnhub, Coinbase & Yahoo with shared TTL cache", "responses": {"200": {"description": "Live batch quotes"}}}},
            "/api/quotes/stream": {"get": {"summary": "v12.5: Server-Sent Events (SSE) real-time quote stream for ticker tape & hero price", "responses": {"200": {"description": "SSE quote stream"}}}},
            "/api/market/intelligence": {"get": {"summary": "v12.5: Finnhub company profile, valuation metrics, upcoming earnings & news", "responses": {"200": {"description": "Market intelligence"}}}},
            "/api/macro/fred": {"get": {"summary": "v12.5: FRED Macro Regime Pack (T10Y2Y, BAMLH0A0HYM2, DGS10, DTWEXBGS + stress score)", "responses": {"200": {"description": "FRED macro regime snapshot"}}}},
            "/api/portfolio/sync-dividends": {"post": {"summary": "v12.5: Idempotently auto-sync real corporate dividends & splits into portfolio ledger", "responses": {"200": {"description": "Dividend sync summary"}}}},
            "/api/copilot/stream": {"post": {"summary": "v13.5: Groq-powered SSE streaming Regime Copilot grounded in live Markov/HMM, FRED, Finnhub & Portfolio telemetry", "responses": {"200": {"description": "SSE Copilot token stream"}}}},
        },
    }


def get_api_docs_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>REGIME API Explorer (OpenAPI 3.1)</title>
<style>
  body { background:#070a0f; color:#eef2f7; font-family:Inter,Segoe UI,sans-serif; margin:0; padding:28px; }
  .wrap { max-width:980px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:20px; letter-spacing:.05em; }
  p { color:#9aa7b8; margin:0 0 20px; font-size:13px; }
  .ep { background:#0d121a; border:1px solid rgba(148,163,184,.16); border-radius:8px; padding:12px 16px; margin-bottom:10px; display:flex; align-items:center; gap:12px; }
  .method { font-family:monospace; font-size:11px; font-weight:700; padding:3px 7px; border-radius:4px; text-transform:uppercase; }
  .get { background:rgba(16,185,129,.18); color:#34d399; }
  .post { background:rgba(59,130,246,.2); color:#60a5fa; }
  .path { font-family:monospace; font-weight:600; color:#f8fafc; }
  .desc { color:#9aa7b8; font-size:12.5px; margin-left:auto; }
  a { color:#38bdf8; }
</style>
</head>
<body>
<div class="wrap">
  <h1>REGIME // OpenAPI 3.1 Specification</h1>
  <p>Machine-readable schema available at <a href="/api/openapi.json">/api/openapi.json</a> &middot; <a href="/">Back to Terminal</a></p>
  <div id="list">Loading schema...</div>
</div>
<script>
fetch('/api/openapi.json').then(r=>r.json()).then(spec=>{
  const el=document.getElementById('list');
  const rows=[];
  for (const [path, methods] of Object.entries(spec.paths)) {
    for (const [m, info] of Object.entries(methods)) {
      rows.push(`<div class="ep"><span class="method ${m}">${m}</span><span class="path">${path}</span><span class="desc">${info.summary||''}</span></div>`);
    }
  }
  el.innerHTML=rows.join('');
});
</script>
</body>
</html>"""
