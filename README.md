# REGIME

REGIME is a Python market research terminal for exploring historical price regimes, testing portfolio assumptions, and simulating risk. [Open the live terminal](https://market-data-dashboard-production.up.railway.app/)

## How often does a quiet trading day lead to another?

The repository includes S&P 500 observations from May 2016 to May 2026. In the three-state model, a daily gain above 0.5% is **Bull**, a loss greater than 0.5% is **Bear**, and everything in between is **Sideways**. The model counts how often each state follows another. [Bundled prices](backend/data/SP500.csv) · [Classification and transition model](backend/model.py)

From the repository root, reproduce the result with Python 3.12 and the bundled data.

```sh
python -m pip install -r backend/requirements.txt
cd backend
python -c "from model import create_chain_from_csv; c = create_chain_from_csv('data/SP500.csv', regime_mode='returns_3', threshold=0.005); print(c.transition_matrix.round(3))"
```

Rows give today's state and columns give the next trading day's state. Across 2,514 daily returns, **57.2%** of transitions starting on a Sideways day ended on another Sideways day.

| Today / next trading day | Bear | Sideways | Bull |
| --- | ---: | ---: | ---: |
| Bear | 27.3% | 35.2% | 37.5% |
| Sideways | 18.3% | 57.2% | 24.5% |
| Bull | 21.2% | 50.4% | 28.5% |

These frequencies describe this historical sample. A move from +0.49% to +0.51% changes the label even though the two returns differ by only 0.02 percentage points. Try changing `threshold` to `0.01` to see how sensitive the result is to that choice.

## Quick Start

In a shell at the repository root, run the following commands.

```bash
python -m pip install -r backend/requirements.txt
python backend/server.py
```

* **Terminal:** http://127.0.0.1:5000
* **Portfolio View:** http://127.0.0.1:5000/?tab=portfolio
* **OpenAPI 3.1 Docs:** http://127.0.0.1:5000/api/docs
* **Shortcuts:** `1`–`7` Tabs · `/` Lookup Ticker · `Ctrl+K` Command Palette · `Ctrl+J` AI Quant Copilot · `U` Upload CSV

## Verification

GitHub Actions runs the backend regression suite and checks the frontend JavaScript modules and static assets. Each backend job reports the test count for that revision. [Latest checks on main](https://github.com/bjnorwalk/meridian_markets/actions/workflows/checks.yml?query=branch%3Amain)

With the dependencies installed, run the backend suite from the repository root.

```sh
python -m unittest discover -s backend/tests -v
```

## Core Highlights

- **First-Class Portfolio View (Tab `2`):** SQLite-persisted multi-asset holdings ledger, live NAV / Day P&L / Unrealized P&L, covariance component risk attribution, Allocation & Risk Budget donut with target drift markers, preset templates (*All-Weather*, *60/40 Classic*, *Growth Tilt*, *Defensive Barbell*), regime-conditioned portfolio stress breakdown, and one-click regime rebalance execution with trade blotter ([portfolio_manager.py](backend/portfolio_manager.py), [portfolioView.js](frontend/js/portfolioView.js)).
- **Instant Live Ticker Lookup (`/`):** Real-time Yahoo Finance autocomplete search by ticker or company name (`NVDA`, `Apple`, `BTC-USD`, `^VIX`, etc.), one-click quick picks, automatic alias resolution, local disk caching, and FRED/Stooq fallbacks ([data_feeds.py](backend/data_feeds.py)).

## Implementation guide for phases 1–10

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

## Project history

> **Previous Version Backup (Meridian Markets v1):** The original React + Node.js + SQLite + Alpaca **Meridian Markets** dashboard is safely archived on the [`archive/meridian-markets-v1`](https://github.com/bjnorwalk/meridian_markets/tree/archive/meridian-markets-v1) branch and immutable tag [`meridian-markets-v1-backup`](https://github.com/bjnorwalk/meridian_markets/tree/meridian-markets-v1-backup) (`8318e65`).

[Original roadmap](ROADMAP_SPEC.md) · [Long-term roadmap](LONG_TERM_ROADMAP.md)

> **Disclaimer:** Educational and quantitative research simulation only; does not constitute financial advice.
