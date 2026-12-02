# REGIME // Long-Term Roadmap (`v4.0` → `v7.0` · Phases 6–10)

> **Baseline:** Phases 1–5 (`v3.0`) are complete and verified (`G-01`–`G-08` passing in [ROADMAP_SPEC.md](ROADMAP_SPEC.md)): discrete & Gaussian HMM regime models, bootstrap CIs, Chapman–Kolmogorov & AIC/BIC diagnostics, Stooq/FRED feeds, cross-market correlations & macro-conditioned transitions, multi-asset walk-forward portfolio optimization, overfitting/permutation audits, shock stress testing, SQLite persistence, alerts, tear sheets, OpenAPI 3.1, dual themes, `Ctrl+K`, and Docker packaging.
>
> **Mission (`v4.0` → `v7.0`):** Evolve REGIME from a single-desk quantitative regime workbench into an institutional-grade **econometric modeling, options/volatility hedging, paper-execution, AI research copilot, and multi-tenant cloud quant platform**.

```mermaid
flowchart LR
    V3["v3.0 Baseline\nPhases 1-5 Complete"] --> P6["Phase 6 (v4.0)\nHeavy-Tail & Semi-Markov\nEconometrics"]
    P6 --> P7["Phase 7 (v4.5)\nOptions, Vol Surface &\nTail-Hedge Lab"]
    P7 --> P8["Phase 8 (v5.0)\nMicrostructure, Paper\nTrading & Drift Monitor"]
    P8 --> P9["Phase 9 (v6.0)\nTool-Calling AI Copilot &\nFactor Attribution"]
    P9 --> P10["Phase 10 (v7.0)\nRust/FastAPI Scale,\nMulti-Tenant & SDK"]
```

---

## Phase 6 (`v4.0`) — Frontier Stochastic & Econometric Models

**Why:** Standard Gaussian HMMs assume thin-tailed normal returns and memoryless geometric regime durations—both systematically misprice crisis tails and expansion aging in financial markets.

### Deliverables
1. **Student-$t$ & Skew-$t$ Hidden Markov Models (`backend/hmm_student_t.py`)**:
   - Heavy-tailed multivariate emissions with learned degrees of freedom $\nu_k > 2$ per state so single 5$\sigma$ crash days do not distort covariance or trigger spurious regime flips.
2. **Hidden Semi-Markov Models — HSMM (`backend/hsmm.py`)**:
   - Explicit per-regime duration distributions (Negative Binomial / Poisson) enabling **age-dependent hazard curves**: *"Given 60 consecutive days in Calm Bull, how does exit hazard change?"*
3. **Markov-Switching GARCH & Regime-Copula Monte Carlo (`backend/ms_garch.py`)**:
   - Regime-dependent volatility clustering ($\sigma_{t,k}^2 = \omega_k + \alpha_k \varepsilon_{t-1}^2 + \beta_k \sigma_{t-1,k}^2$).
   - Multi-asset **Student-$t$ / Clayton Copula Monte Carlo** so cross-asset crash correlations dynamically tighten inside Crisis simulations instead of assuming constant Gaussian correlation.
4. **Bayesian Online Changepoint Detection — BOCPD (`backend/bocpd.py`)**:
   - Adams & MacKay run-length posterior $P(r_t \mid y_{1:t})$ for instant structural-break detection with zero rolling-window lag.
5. **Hierarchical Multi-Timeframe Regimes (Weekly Macro × Daily Tactical)**:
   - Couple weekly trend/macro state with daily return/volatility sub-states in a nested transition view.

### Verifiable Exit Gates (`G-09`, `G-10`)
- [ ] **Heavy-Tail Superiority (`G-09`):** On `SP500.csv` (including 2020 COVID shock), Student-$t$ HMM achieves strictly higher out-of-sample log-likelihood and lower BIC than Gaussian HMM with identical $K$, and learned $\nu_{\text{Crisis}} < \nu_{\text{Bull}}$.
- [ ] **HSMM & BOCPD Synthetic Recovery (`G-10`):** On a synthetic dataset with fixed 15-day regime blocks, HSMM predicts peak exit hazard within `±2` days of day 15; on a synthetic step-change in volatility at day $t^*$, BOCPD run-length resets with probability `> 0.80` within 5 trading days of $t^*$ while maintaining strict `1e-9` causal truncation invariance.

---

## Phase 7 (`v4.5`) — Options, Volatility Surface & Tail-Hedge Lab

**Why:** Options markets frequently price regime shifts *ahead* of spot indices via skew, term-structure inversion, and the Variance Risk Premium.

### Deliverables
1. **Volatility-Surface & Term-Structure Regime Features (`backend/vol_surface.py`)**:
   - Ingest `VIX`, `VIX3M`, `VVIX`, and `SKEW` (FRED / CBOE CSV feeds) to compute **VIX Term Slope** ($\text{VIX}/\text{VIX3M}$), **Variance Risk Premium** ($\text{IV}^2 - \text{RV}^2$), and contango/backwardation indicators as first-class HMM features.
2. **Regime-Conditioned Options & Tail-Hedge Simulator (`backend/options_lab.py`)**:
   - Black–Scholes & regime-shifted skew pricing engine supporting rolling **Protective Puts**, **Zero-Cost Collars**, **Covered Calls**, and **VIX Call Tail Hedges**.
   - Backtest **Conditional Hedging** (activate hedges only when causal filtered Crisis probability $\alpha_{t,\text{Crisis}} > \tau$ or entropy $H_t > \eta$) vs. always-on hedging vs. unhedged equity.
3. **Interactive Payoff, Greeks & Carry Dashboard (Tab `6: Vol & Hedges`)**:
   - Visualize net carry drag vs. left-tail drawdown reduction, Greeks exposure across regimes, and optimal hedge-trigger frontier.

### Verifiable Exit Gates (`G-11`)
- [ ] **Pricing & Parity Exactness (`G-11`):** Put–Call parity holds to `atol=1e-8` across all maturities/strikes; Greeks match finite-difference approximations to `1e-5`; conditional tail-hedge backtest preserves strict truncation invariance (`1e-9`) and accounts for bid-ask option roll costs.

---

## Phase 8 (`v5.0`) — Microstructure Realism, Paper Trading & Live Model-Drift Monitor

**Why:** Real-world performance diverges from clean daily-close backtests due to stress-regime liquidity evaporation, dividend/tax drag, and model decay.

### Deliverables
1. **Execution-Realistic Backtest Engine (`backend/execution_sim.py`)**:
   - **Regime-Dependent Liquidity & Slippage**: Widens bid-ask spreads and square-root market impact ($\Delta p \propto \sigma_t \sqrt{Q/\text{ADV}}$) automatically during High-Vol Bear / Crisis states.
   - **Total-Return, Margin & Tax-Lot Accounting**: Supports dividend reinvestment, short-borrow financing, margin-call liquidation checks, and configurable tax-lot rules (FIFO / HIFO / short-term vs. long-term capital gains + wash-sale tracking).
2. **Forward Paper-Trading Engine & Broker Bridges (`backend/paper_trader.py`)**:
   - Persisted paper portfolios in DB with scheduled post-close target weight generation, simulated next-open/VWAP fills, and execution-vs-backtest slippage ledger.
   - Strictly opt-in, **paper-first** broker adapters (Alpaca Paper API, IBKR Paper Gateway) with hard risk circuit breakers (max daily loss, max position weight, kill switch).
3. **Live Model-Drift & Calibration Monitor (`backend/drift_monitor.py`)**:
   - Tracks rolling out-of-sample **Brier Score**, **Calibration Curve** (predicted transition probability vs. realized frequency), and **Population Stability Index (PSI)** on incoming returns/vol—emitting automatic recalibration alerts when drift crosses thresholds.

### Verifiable Exit Gates (`G-12`, `G-13`)
- [ ] **Microstructure & Tax Invariants (`G-12`):** Increasing trade size or switching from flat bps to stress-scaled market impact monotonically reduces net OOS return when turnover `> 0`; tax-lot ledger balances cash + cost basis + realized/unrealized P&L to `$0.01`.
- [ ] **Paper-Trade Idempotency & Circuit Breaker (`G-13`):** Re-running daily rebalance on the same trading date generates `0` duplicate orders; breaching max-drawdown circuit breaker automatically halts new risky orders and logs a `HALTED` event.

---

## Phase 9 (`v6.0`) — Grounded AI Quant Copilot, Factor Attribution & Automated Publishing

**Why:** Quantitative analysts spend most of their time translating research questions into parameter sweeps, attributing alpha across factors, and formatting briefings.

### Deliverables
1. **Tool-Calling AI Quant Copilot (`backend/copilot.py` + Slide-Out Copilot Drawer)**:
   - Grounded natural-language interface backed by strict function-calling over the OpenAPI 3.1 endpoints (`dashboard`, `cross-market`, `portfolio`, `robustness`, `shock`, `options`).
   - Every numerical figure in a copilot response links to its exact API run ID & JSON payload—zero ungrounded number generation.
   - Supports multi-step research queries (*"Compare 2022 bear drawdowns across HMM-4 vs HSMM-4, run a 10% vol-target risk parity basket, and check if permutation p < 0.05"*).
2. **Regime-Conditioned Factor Attribution (`backend/factors.py`)**:
   - Ingest Kenneth French / ETF factor proxies (Market, Size, Value, Momentum, Quality, Low-Vol) to decompose strategy returns into factor exposures *conditioned by regime* (showing which factors carried alpha during stress vs. calm regimes).
3. **Automated Institutional Publishing Pipeline**:
   - Scheduled daily/weekly post-close pipeline generating branded **HTML & Print/PDF Tear Sheets** (embedded SVG graphs + equity/drawdown plots + risk scorecards) delivered via Email, Slack, Discord, or S3/Git archive.

### Verifiable Exit Gates (`G-14`)
- [ ] **Grounded Citation & Factor Identity (`G-14`):** Factor regression residuals + explained factor returns sum exactly to observed portfolio excess returns (`atol=1e-8`); copilot tool-call harness verifies 100% of cited metrics match returned tool JSON with mocked LLM responses in offline CI.

---

## Phase 10 (`v7.0`) — High-Performance Compute, Multi-Tenant Cloud & Ecosystem SDK

**Why:** Scale from single-user local research to a reproducible, team-ready, high-throughput quantitative platform.

### Deliverables
1. **Accelerated Numerical Core + Async Microservices**:
   - Port inner EM/HSMM/Copula Monte Carlo loops to **Numba / Cython / Rust (`PyO3`)** targeting `< 150 ms` for 10,000-path Copula Monte Carlo and `< 300 ms` for Student-$t$ HMM / HSMM fits.
   - Migrate API layer to **FastAPI + WebSockets** (live job progress streaming) with **PostgreSQL / TimescaleDB** for time-series storage and **Redis + Worker Pool** for distributed parameter sweeps.
2. **Multi-Tenant Workspaces, Auth & Reproducible Lineage**:
   - OAuth2/OIDC SSO + Role-Based Access Control (Viewer / Researcher / Admin).
   - **Immutable Experiment Lineage**: Every saved experiment stores a cryptographic manifest (`SHA-256` of dataset slice + model version + hyperparameters + RNG seed) guaranteeing bit-for-bit reproducibility months later.
3. **Developer Ecosystem & External Connectors**:
   - **`regime-sdk` Python Package** (`pip install regime-sdk`) with typed Pandas/Polars helpers for Jupyter research notebooks.
   - **Plugin Hooks**: Sandboxed interface allowing quants to register custom Python regime classifiers or portfolio allocators without modifying core code.
   - **External Bridges**: Webhook triggers for TradingView alerts and live CSV/JSON feeds for Excel / Google Sheets.

### Verifiable Exit Gates (`G-15`, `G-16`)
- [ ] **Performance & Multi-Tenant Isolation (`G-15`):** 100 concurrent API requests achieve `p95 < 500 ms` with `0` errors; cross-tenant authorization tests prove Workspace A cannot read/modify Workspace B's datasets, experiments, or alert rules (HTTP `403`/`404`).
- [ ] **Bit-for-Bit Lineage Replay (`G-16`):** Replaying any archived experiment manifest produces identical equity curves, Sharpe ratios, and transition matrices (`atol=1e-12`); `regime-sdk` integration suite and Playwright E2E suite pass 100% in CI.

---

## Horizon Summary Table

| Version | Phase | Core Theme | Key New Capability | Primary Proof Gate |
| :--- | :---: | :--- | :--- | :--- |
| **`v4.0`** | **6** | Frontier Econometrics | Student-$t$ HMM, HSMM, MS-GARCH, Copula MC, BOCPD | `G-09`, `G-10` |
| **`v4.5`** | **7** | Options & Vol Surface | VIX Term Structure, VRP, Conditional Tail-Hedge Lab | `G-11` |
| **`v5.0`** | **8** | Microstructure & Live Paper | Stress Slippage, Tax Lots, Paper Trader, Drift Monitor | `G-12`, `G-13` |
| **`v6.0`** | **9** | AI Copilot & Attribution | Tool-Calling Quant Copilot, Regime Factor Attribution, PDF Memos | `G-14` |
| **`v7.0`** | **10** | Cloud Scale & Ecosystem | Rust/Numba Core, FastAPI+TimescaleDB, RBAC, Lineage, `regime-sdk` | `G-15`, `G-16` |
