# REGIME // Minimal Cyber-Sigilism Quantitative Market Terminal (`v7.0`)

An institutional-grade quantitative market regime, portfolio management, and stochastic risk platform implementing **all 10 roadmap phases** ([ROADMAP_SPEC.md](ROADMAP_SPEC.md) + [LONG_TERM_ROADMAP.md](LONG_TERM_ROADMAP.md)) in a Minimal Cyber-Sigilism obsidian-chrome & silverpoint-alabaster interface.

> **Previous Version Backup (Meridian Markets v1):** The original React + Node.js + SQLite + Alpaca **Meridian Markets** dashboard is safely archived on the [`archive/meridian-markets-v1`](https://github.com/bjnorwalk/meridian_markets/tree/archive/meridian-markets-v1) branch and immutable tag [`meridian-markets-v1-backup`](https://github.com/bjnorwalk/meridian_markets/tree/meridian-markets-v1-backup) (`8318e65`).

## Core Highlights

- **First-Class Portfolio View (Tab `2`):** SQLite-persisted multi-asset holdings ledger, live NAV / Day P&L / Unrealized P&L, covariance component risk attribution, Allocation & Risk Budget donut with target drift markers, preset templates (*All-Weather*, *60/40 Classic*, *Growth Tilt*, *Defensive Barbell*), regime-conditioned portfolio stress breakdown, and one-click regime rebalance execution with trade blotter ([portfolio_manager.py](backend/portfolio_manager.py), [portfolioView.js](frontend/js/portfolioView.js)).
- **Instant Live Ticker Lookup (`/`):** Real-time Yahoo Finance autocomplete search by ticker or company name (`NVDA`, `Apple`, `BTC-USD`, `^VIX`, etc.), one-click quick picks, automatic alias resolution, local disk caching, and FRED/Stooq fallbacks ([data_feeds.py](backend/data_feeds.py)).

## Full Feature Matrix (Phases 1–10 · `v7.0`)

| Phase | Capabilities | Key Modules |
| :---: | :--- | :--- |
| **1** | Discrete 3/5-State, 4-State Vol × Trend, Gaussian HMM-3/4, Bootstrap 95% CIs, Chapman–Kolmogorov, AIC/BIC, Rolling 252D Persistence | [model.py](backend/model.py), [hmm.py](backend/hmm.py), [stats_diagnostics.py](backend/stats_diagnostics.py) |
| **2** | Yahoo Finance / FRED / Stooq Live Feeds & Autocomplete Search, Regime-Conditioned Correlations, Lead–Lag Mutual Information, Macro-Conditioned Logistic Transitions | [data_feeds.py](backend/data_feeds.py), [cross_market.py](backend/cross_market.py) |
| **3** | Multi-Asset Walk-Forward Portfolio (Risk Parity & Shrinkage Mean-Variance + Vol Target), Live Holdings & Rebalance Portfolio View, 2D Sensitivity + Permutation/DSR Overfit Audit, Shock Stress Monte Carlo | [portfolio_manager.py](backend/portfolio_manager.py), [portfolio_backtest.py](backend/portfolio_backtest.py), [stress_test.py](backend/stress_test.py) |
| **4** | SQLite Persistence (Datasets, Portfolios, Experiments, Alerts), Chart Brushing, URL Deep-Linking, Markdown Research Tear Sheets | [storage.py](backend/storage.py), [reports.py](backend/reports.py), [check_alerts.py](backend/check_alerts.py) |
| **5** | OpenAPI 3.1 + Interactive Docs, Async Job Queue, Dual Theme (Obsidian Chrome / Silverpoint Alabaster), `Ctrl+K` Command Palette, Docker | [openapi_spec.py](backend/openapi_spec.py), [server.py](backend/server.py), [Dockerfile](Dockerfile) |
| **6** | Heavy-Tailed **Student-$t$ HMM (`t-HMM-3`, `t-HMM-4`)**, **HSMM Age-Dependent Exit Hazards**, Causal **BOCPD** Structural Breaks, **MS-GARCH + Student-$t$ Copula Monte Carlo**, Weekly × Daily Hierarchy | [hmm_student_t.py](backend/hmm_student_t.py), [hsmm.py](backend/hsmm.py) |
| **7** | Exact Black–Scholes Greeks, VIX/VIX3M Term Structure & **Variance Risk Premium**, **Conditional Tail-Hedge Lab** (Put / Collar / Covered Call / VIX Call) | [options_lab.py](backend/options_lab.py) |
| **8** | **Execution Microstructure** (Stress Spreads + Square-Root Market Impact + Exact FIFO/HIFO Tax-Lot Ledger), **SQLite Paper-Trading Desk & Drawdown Circuit Breakers**, **Live Brier/PSI Drift Monitor** | [execution_sim.py](backend/execution_sim.py), [paper_trader.py](backend/paper_trader.py), [drift_monitor.py](backend/drift_monitor.py) |
| **9** | **Regime-Conditioned 5-Factor OLS Attribution** (`MKT/SMB/HML/MOM/QUAL`), **Grounded Tool-Calling AI Quant Copilot** (`Ctrl+J`) with Run-ID Citations | [factors.py](backend/factors.py), [copilot.py](backend/copilot.py) |
| **10** | **Multi-Tenant Workspaces & RBAC**, **Immutable SHA-256 Lineage Manifests & Bit-for-Bit Replay (`1e-12`)**, **Plugin Hook Registry**, **`regime-sdk`** Python Client | [auth_workspaces.py](backend/auth_workspaces.py), [plugins.py](backend/plugins.py), [regime_sdk](regime_sdk/client.py) |

## Quick Start

```bash
python backend/server.py
```

* **Terminal:** http://127.0.0.1:5000
* **Portfolio View:** http://127.0.0.1:5000/?tab=portfolio
* **OpenAPI 3.1 Docs:** http://127.0.0.1:5000/api/docs
* **Shortcuts:** `1`–`7` Tabs · `/` Lookup Ticker · `Ctrl+K` Command Palette · `Ctrl+J` AI Quant Copilot · `U` Upload CSV

## Verification (`43` Automated Tests · Gates `G-01` → `G-16`)

```bash
python -m unittest discover -s backend/tests -v
```

> **Disclaimer:** Educational and quantitative research simulation only; does not constitute financial advice.
