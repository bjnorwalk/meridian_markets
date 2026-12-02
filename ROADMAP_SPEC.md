# REGIME // Quantitative Markov Market Terminal — Roadmap & Agent Criteria for Success

> **Purpose:** This document defines an unambiguous, machine-verifiable **Definition of Done (DoD)** for all 5 roadmap phases of the REGIME Quantitative Markov Market Terminal. An autonomous coding agent can execute this roadmap phase-by-phase and determine with high confidence—via deterministic mathematical invariants, API contracts, automated tests, and browser checks—exactly when each milestone and the overall goal are achieved.

---

## 0. Global Non-Negotiable Quality Gates (Apply to Every Phase)

An agent **must not** mark any phase complete unless **all** global gates pass simultaneously:

1. **Zero Regression on Existing Functionality:**
   - All existing unit tests in `backend/tests/test_quant_engine.py` continue to pass.
   - All existing API routes (`/api/health`, `/api/datasets`, `/api/dashboard`, `/api/predict`, `/api/montecarlo`, `/api/backtest`, `/api/upload`, and legacy unprefixed aliases) remain backward-compatible.
2. **Strict No-Look-Ahead Discipline:**
   - Any model used inside a walk-forward backtest or causal filtered probability output **must** satisfy the *Truncation Invariance Test*:
     > Fitting/filtering on $y_{1:T}$ and reading the signal at day $t \le T-1$ must match fitting/filtering on $y_{1:t}$ within numerical tolerance (`atol=1e-9`).
3. **Numerical & Serialization Safety:**
   - Zero `NaN`, `Infinity`, or `-Infinity` values anywhere in JSON responses (strict `json.dumps(..., allow_nan=False)` must succeed on every API payload).
   - Every stochastic transition matrix $P$ satisfies $P_{ij} \ge 0$ and $\max_i \left|\sum_j P_{ij} - 1\right| < 10^{-6}$.
4. **Offline & Error Resilience:**
   - All core tests pass **without external internet access** (network data fetchers must be mocked in unit tests and fall back gracefully to local cache / built-in `SP500.csv` with a clear non-blocking toast when offline).
   - Invalid parameters return HTTP `400` with `{"error": "<actionable message>"}`—never HTTP `500` tracebacks.
5. **Frontend & Visual Integrity:**
   - `node --check` passes on every `.js` module in `frontend/js/`.
   - Live browser verification at `1440×900` (desktop) and `768×1024` (tablet) confirms:
     - `0` uncaught `console.error` messages and `0` failed network requests (`status >= 400`) during standard flows.
     - No text clipping/overlap on SVG labels or KPI cards, and no unintended horizontal page overflow (`document.documentElement.scrollWidth <= window.innerWidth + 1`).
6. **Latency Budgets (on 2,515-row `SP500.csv`):**
   - `GET /api/dashboard` (cached): `< 50 ms`; cold compute (discrete modes): `< 250 ms`; cold HMM fit: `< 2,500 ms`.
   - `POST /api/montecarlo` (1,000 paths, 60d): `< 400 ms`.
   - `POST /api/backtest`: `< 600 ms`.

---

## Phase 1 — Latent-Regime Modeling (Gaussian HMM) & Statistical Rigor

### 1.1 Deliverables
- **Backend (`backend/hmm.py`, `backend/model.py`, `backend/api_service.py`):**
  - Pure-NumPy (or optional `scipy`) multivariate **Gaussian Hidden Markov Model** supporting `regime_mode="hmm_3"` and `"hmm_4"` on standardized 2D observations `[daily_return, log(rolling_vol_20d)]`.
  - Log-space Forward–Backward algorithm (for numerical stability), Baum–Welch EM training with multi-start initialization (at least 3 deterministic seeds, selecting highest log-likelihood), and Viterbi decoding.
  - Canonical state ordering after fitting: states sorted deterministically by `(mean_return ascending, mean_vol descending)` so labels (`Crisis / High-Vol Bear` → `Calm Expansion / Low-Vol Bull`) never permute randomly across runs.
  - Filtered (causal) state probabilities $\alpha_t = P(S_t \mid y_{1:t})$, smoothed probabilities $\gamma_t = P(S_t \mid y_{1:T})$, and Shannon entropy series $H_t = -\sum_i \alpha_{t,i} \log_2 \alpha_{t,i}$ normalized to $[0, 1]$.
  - **Statistical Diagnostics Module:**
    - Dirichlet / parametric bootstrap 95% confidence intervals `[low, high]` for every cell $P_{ij}$ (`n_boot >= 500`, deterministic seed).
    - **Chapman–Kolmogorov Test** comparing $P^k$ vs. empirical $k$-step transition matrix for $k \in \{2, 5, 10\}$ (L1 / Frobenius divergence + chi-square statistic and p-value).
    - **Model Comparison Table**: Log-likelihood, parameter count $k$, AIC, and BIC comparing 1st-Order Discrete, 2nd-Order Discrete, and HMM.
    - **Rolling 252-Day Persistence & Spectral Gap Time Series** (computed every 5 or 10 trading days for speed).
- **Frontend (`frontend/index.html`, `frontend/js/charts.js`, `frontend/js/matrix.js`, `frontend/js/app.js`):**
  - Add `HMM-3` and `HMM-4` buttons to the Regime Model segmented control (disabling the manual daily threshold slider when an HMM mode is active, with tooltip explaining unsupervised EM fitting).
  - Overview tab: add a **Filtered Regime Probability & Entropy** view toggle on the main chart (stacked area of $\alpha_t$ + overlaid normalized entropy line).
  - Matrix & Chain Theory tab:
    - Display 95% CI ranges (`±X.Xpp`) in Transition Matrix cells & tooltips.
    - Add **Chapman–Kolmogorov & Model Fit (AIC/BIC)** summary panel.
    - Add **Rolling 252D Regime Persistence & Mixing Time** line chart.

### 1.2 Quantitative Verification Criteria (Must Be Tested Automatically)
- [ ] **EM Monotonicity:** Across EM iterations, log-likelihood is non-decreasing (`ll[iter] >= ll[iter-1] - 1e-6`) and converges within `max_iter <= 100`.
- [ ] **Probability Simplex Invariants:** At every trading day $t$, $\sum_i \alpha_{t,i} = 1 \pm 10^{-6}$, $\sum_i \gamma_{t,i} = 1 \pm 10^{-6}$, and normalized entropy $H_t \in [0, 1]$.
- [ ] **Causal Filtering Guarantee:** Passing `df.iloc[:1500]` vs. `df.iloc[:2000]` with fixed HMM parameters produces identical filtered probabilities $\alpha_t$ for all $t < 1500$ (`atol=1e-9`).
- [ ] **Canonical Ordering Determinism:** Running `hmm_3` twice on identical data yields identical state labels, transition matrices (`atol=1e-6`), and Viterbi paths.
- [ ] **Bootstrap CI Validity:** For every observed cell $(i, j)$, `0.0 <= ci_low <= P[i, j] <= ci_high <= 1.0`, and cells with larger row counts have strictly narrower average CI widths than cells with small counts (tested on synthetic 200-day vs. 2,500-day series).
- [ ] **Chapman–Kolmogorov Sanity:** On a synthetic pure 1st-order Markov sequence ($N = 5,000$), the Chapman–Kolmogorov $k=2$ divergence is `< 0.03` and the chi-square test does *not* falsely reject at $p < 0.001$.

### 1.3 Phase 1 Exit Gate
- All new tests in `backend/tests/test_hmm_and_stats.py` pass (`0` failures, runtime `< 5s`).
- Live browser check verifies `HMM-3` and `HMM-4` render across all 4 tabs, filtered probability chart displays cleanly, CIs appear in the matrix, and rolling persistence chart renders with `0` console errors.

---

## Phase 2 — Live Multi-Asset & Cross-Market Intelligence

### 2.1 Deliverables
- **Backend (`backend/data_feeds.py`, `backend/cross_market.py`, `backend/api_service.py`):**
  - Local disk cache under `backend/data/cache/` storing fetched tickers as clean CSV/Parquet with metadata (`fetched_at`, `source`, `symbol`) and TTL (default 12 hours, bypassable via `force_refresh=true`).
  - Public fetcher adapter supporting:
    - Stooq / Yahoo CSV endpoints for equities/ETFs/crypto (`SPY`, `QQQ`, `TLT`, `GLD`, `BTC-USD`, `AAPL`, etc.).
    - FRED CSV endpoint (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=...`) for macro series (`SP500`, `VIXCLS`, `T10Y2Y`, `BAMLH0A0HYM2`).
  - Built-in bundled offline fallback fixtures for at least 3 companion series (or gracefully mocked in tests) so cross-asset features work even offline.
  - **API Endpoints:**
    - `POST /api/fetch` (`{symbol, source, force_refresh}`) → downloads, cleans holidays, caches locally, registers in `DatasetRegistry`, and returns dataset metadata.
    - `POST /api/cross-market` (`{datasets: [id1, id2, ...], reference_dataset, regime_mode, threshold, start_date, end_date}`) → aligns overlapping trading dates (inner join), computes:
      1. **Regime-Conditioned Correlation Matrices** (one $K \times K$ correlation matrix per regime of `reference_dataset`, plus full-sample correlation and correlation shift $\Delta\rho = \rho_{\text{Bear}} - \rho_{\text{Bull}}$).
      2. **Lead–Lag Cross-Markov Lift**: For lags $\ell \in \{1, 2, 3, 5\}$, computes $P(S^{\text{target}}_{t+\ell} \mid S^{\text{driver}}_t)$ vs. unconditional $\pi^{\text{target}}$ and mutual information $I(S^{\text{driver}}_t; S^{\text{target}}_{t+\ell})$.
    - **Macro-Conditioned Transition Model (`POST /api/macro-transitions`)**: Fits a multinomial logistic model for $P(S_{t+1} = j \mid S_t = i, z_t)$ using an exogenous macro state $z_t$ (e.g., VIX z-score or 10Y–2Y spread) and returns transition matrices evaluated at Low ($-1\sigma$), Neutral ($0\sigma$), and Stress ($+2\sigma$) macro levels.
- **Frontend:**
  - Top bar **Quick Ticker Fetch** input (`e.g., QQQ, TLT, VIXCLS`) with loading indicator and cache age badge.
  - New **Cross-Market** workspace tab (`5`) containing:
    - Multi-asset selector checklist.
    - Side-by-side **Regime-Conditioned Correlation Heatmaps** (`Bull` vs. `Bear` vs. `Delta`).
    - **Lead–Lag Predictive Lift** table & lag bar chart.
    - **Macro Stress Transition Slider** ($-1\sigma \to +2.5\sigma$) dynamically updating the conditional transition matrix.

### 2.2 Quantitative Verification Criteria
- [ ] **Date Alignment Integrity:** Cross-market inner join drops non-overlapping dates cleanly; aligned series lengths match identically across all assets and raise HTTP `400` if overlap `< 40` trading days.
- [ ] **Correlation Matrix Validity:** Every regime-conditioned correlation matrix is symmetric ($R = R^T$ within `1e-9`), has diagonal `1.0`, and all off-diagonal entries lie in `[-1.0, 1.0]`.
- [ ] **Lead–Lag Synthetic Recovery:** On a synthetic pair where Asset B deterministically copies Asset A's regime with a 2-day lag, mutual information peaks strictly at lag $\ell = 2$ and exceeds lag $\ell = 1, 5$.
- [ ] **Macro Transition Stochasticity:** For every stress level $z \in [-2, +3]$, the logistic transition matrix rows sum to `1.0 ± 1e-6` with all entries strictly in `(0, 1)`.
- [ ] **Cache & Offline Resilience:** Fetching a cached symbol makes `0` outbound HTTP requests (verified via mock counter); simulated network timeout returns clean HTTP `503`/`400` JSON without crashing the server.

### 2.3 Phase 2 Exit Gate
- `backend/tests/test_cross_market.py` passes offline with mocked network adapters (`0` failures).
- Live browser check verifies Tab `5` (Cross-Market) renders correlation heatmaps, lead–lag table, and macro stress slider smoothly with `0` console errors.

---

## Phase 3 — Institutional Portfolio, Overfitting Guard & Shock Stress Lab

### 3.1 Deliverables
- **Backend (`backend/portfolio_backtest.py`, `backend/stress_test.py`, `backend/api_service.py`):**
  - **Multi-Asset Regime Portfolio Backtester (`POST /api/backtest/portfolio`)**:
    - Supports $M \ge 2$ aligned assets + cash, with allocation engines:
      1. `regime_weights`: User-defined asset weight vector per regime (auto-normalized to sum $\le 1.0$ or configured leverage cap).
      2. `regime_risk_parity`: Inverse-volatility risk parity computed strictly on expanding past regime-conditioned covariance matrices.
      3. `regime_mean_variance`: Regularized shrinkage Markowitz weights blended smoothly by causal filtered regime probabilities $w_t = \sum_i \alpha_{t,i} w^{(i)}$.
    - Optional **Volatility-Targeting Overlay** (scales total risky weight by $\min(\text{max\_lev}, \frac{\sigma_{\text{target}}}{\hat{\sigma}_{20d}})$).
    - Outputs equity curve, asset-weight stacked area series over time, drawdown curve, turnover, transaction-cost drag, and benchmark comparison (Equal-Weight & 60/40).
  - **Overfitting & Robustness Suite (`POST /api/backtest/robustness`)**:
    - **2D Parameter Sensitivity Grid**: Evaluates OOS Sharpe & Max Drawdown over a grid of `(threshold × refit_window)` (e.g., 5×4 = 20 runs) to visualize stability plateaus vs. overfit spikes.
    - **Permutation Test & Deflated Sharpe Ratio (DSR)**: Runs `N >= 200` block-bootstrap / timing permutations of strategy exposure to report empirical p-value (`p_value` of beating random timing with identical average exposure) and Bailey–López de Prado Deflated Sharpe Ratio.
  - **Scenario Shock Monte Carlo (`POST /api/montecarlo/shock`)**:
    - Allows pinning the first $K$ days (`1 <= K <= 30`) to a forced stress regime (e.g., `High-Vol Bear` or `Strong Bear`) before releasing the chain back to stochastic transitions; returns shocked vs. baseline fan bands, drawdown delta, and expected recovery days to initial price.
- **Frontend:**
  - Upgrade **Backtest Lab** (Tab `4`) with mode switcher: `Single-Asset Timing` | `Multi-Asset Portfolio` | `Robustness & Overfit Audit`.
  - Add Volatility-Target toggle + stacked **Historical Allocation Weights** chart.
  - Add **Parameter Sensitivity Heatmap** (Sharpe surface) + **Permutation p-Value & DSR Badge** (color-coded green if `p < 0.05` and `DSR > 0.5`, amber/red otherwise).
  - Upgrade **Forecast & Monte Carlo** (Tab `3`) with a **Shock Scenario Injection** control (`Force K days of [Regime]`) overlaying the shocked median/P10 curve against the unshocked baseline.

### 3.2 Quantitative Verification Criteria
- [ ] **Portfolio Accounting Exactness:** On every OOS day $t$, portfolio weights satisfy $\sum_m |w_{t,m}| \le \text{max\_leverage} + 10^{-6}$, cash weight $w_{t,\text{cash}} = 1 - \sum_m w_{t,m}$, and equity step matches manual calculation $E_{t+1} = E_t (1 + w_t^\top r_{t+1} + w_{t,\text{cash}} r_f - c \cdot \|w_t - w_{t-1}\|_1)$ within `1e-9`.
- [ ] **Zero Look-Ahead Verification:** Truncation invariance test passes for `regime_risk_parity` and `regime_mean_variance` (weights at day $t$ are bit-for-bit identical whether data ends at $t$ or $T$).
- [ ] **Transaction Cost Monotonicity:** Holding all else fixed, increasing `cost_bps` from `0` → `10` → `25` strictly decreases or equals final portfolio value when `rebalances > 0`.
- [ ] **Shock Monotonicity:** Injecting `10` forced days of `Bear` / `High-Vol Bear` produces a strictly lower P50 terminal price (with fixed seed) than the unshocked baseline.
- [ ] **Permutation p-Value Bounds:** `0.0 <= p_value <= 1.0`, `0.0 <= dsr <= 1.0`, and sensitivity grid contains zero `NaN` cells.

### 3.3 Phase 3 Exit Gate
- `backend/tests/test_portfolio_and_robustness.py` passes (`0` failures, runtime `< 8s`).
- Live browser check verifies Multi-Asset Portfolio stacked weights chart, Sensitivity Heatmap, Permutation p-value badge, and Shock Monte Carlo overlay render with `0` console errors.

---

## Phase 4 — Interactive Research UX, Persistence, Tear Sheets & Alerts

### 4.1 Deliverables
- **Persistence Layer (`backend/storage.py` — SQLite):**
  - Schema storing:
    - `datasets` (persisted uploaded CSVs + fetched ticker metadata).
    - `experiments` (named snapshots of model params + backtest config + summary metrics).
    - `alert_rules` (dataset, regime_mode, trigger condition: `regime_flip`, `streak_gte`, `entropy_gte`, `drawdown_lte`).
    - `alert_events` (evaluated alert log with timestamps).
  - Data persists cleanly across full server restarts.
- **Direct Chart Brushing & Shareable URL State (`frontend/js/`):**
  - Drag-to-select a date range directly on the Price History chart (with a clear `Reset Zoom` pill) that synchronizes `start_date` / `end_date` and recomputes the entire terminal live.
  - Bidirectional URL query synchronization (`?dataset=sp500&mode=hmm_3&thr=0.005&start=...&end=...&tab=forecast`) so reloading or sharing the URL restores the exact workspace state.
- **Publication-Grade Tear Sheet Export (`POST /api/report/markdown` + print-styled HTML tear sheet):**
  - One-click **Export Research Memo (Markdown / Print PDF)** generating a formatted quantitative brief containing KPI summary, regime diagnostics table, transition matrix, 2nd-order findings, Monte Carlo VaR/CVaR, and walk-forward scorecard.
- **Alert Evaluator (`POST /api/alerts/evaluate` + optional CLI script `backend/check_alerts.py`):**
  - Evaluates all saved `alert_rules` against latest data, records triggered events in SQLite, and optionally dispatches a formatted JSON webhook payload (tested via mock endpoint).

### 4.2 Verification Criteria
- [ ] **Persistence Across Restart:** Creating an experiment, uploading a CSV, and adding an alert rule, then re-instantiating `Storage` / `DatasetRegistry` against the same SQLite path restores 100% of records identically.
- [ ] **URL State Round-Trip:** Navigating directly to `http://127.0.0.1:5000/?mode=returns_5&thr=0.008&tab=matrix` opens directly on Tab `2` (`Matrix & Chain Theory`) with `5-State` active and threshold slider set to `±0.80%`.
- [ ] **Brushing Synchronization:** Programmatic/mouse brush selection on the Price chart updates `start-date-input`, `end-date-input`, `kpi-num-obs`, and the transition matrix counts to reflect only the brushed window.
- [ ] **Tear Sheet Completeness:** Generated Markdown memo parses cleanly and contains non-empty sections for KPIs, Transition Matrix, Monte Carlo Risk, and Backtest Scorecard (verified via regex/section assertions).
- [ ] **Alert Determinism:** An alert rule `streak_gte: 1` triggers deterministically and logs an `alert_events` row without duplicating the same `(rule_id, latest_date)` event on repeat evaluation (idempotency check).

### 4.3 Phase 4 Exit Gate
- `backend/tests/test_persistence_and_alerts.py` passes using an isolated temp SQLite DB (`0` failures).
- Live browser check verifies URL deep-linking, saved experiments drawer, Markdown/Print tear sheet trigger, and chart range brushing with `0` console errors.

---

## Phase 5 — Production Engineering, Architecture & Deployment Readiness

### 5.1 Deliverables
- **Typed API & Async Execution (`backend/fastapi_app.py` or upgraded ASGI layer + Pydantic v2 schemas):**
  - Full OpenAPI schema exposed at `/api/openapi.json` and `/api/docs`.
  - Background job runner (`POST /api/jobs/...` + `GET /api/jobs/{id}`) for heavy compute (e.g., 10,000-path Monte Carlo, 50-point sensitivity grids, multi-start HMM) so the server stays responsive under concurrent users.
  - Keep `backend/server.py` (stdlib fallback) working OR clearly document single-command launcher (`uvicorn` / `python backend/server.py`).
- **UI Polish & Accessibility:**
  - Dual-theme toggle (**Obsidian Dark Terminal** ↔ **Editorial Light Desk**) persisted in `localStorage` with WCAG AA contrast ($\ge 4.5:1$ body text, $\ge 3:1$ UI controls) in both themes.
  - Command Palette (`Ctrl+K` / `Cmd+K`) to jump tabs, switch tickers, toggle regime modes, or trigger exports from the keyboard.
  - Mobile-friendly tab navigation & horizontal scroll indicators at `390×844` and `768×1024`.
- **Comprehensive CI & Packaging:**
  - Property-based math test suite (e.g. random synthetic positive price paths tested for invariant compliance across all regime modes).
  - Automated browser E2E test script (Playwright or headless check) covering all tabs, upload flow, backtest run, and theme toggle.
  - `Dockerfile` + `docker-compose.yml` + pinned `requirements.txt` so `docker compose up` launches the full production app on port `5000` with persistent SQLite volume.

### 5.2 Verification Criteria
- [ ] **OpenAPI & Schema Strictness:** Every endpoint has request/response schemas; sending malformed types returns HTTP `422`/`400` with structured field errors.
- [ ] **Concurrency Load Test:** 20 concurrent requests across `/api/dashboard`, `/api/montecarlo`, and `/api/backtest` complete with `100%` HTTP 200 responses, `0` race conditions, and `p95` latency `< 1,500 ms`.
- [ ] **Property-Based Fuzzing:** 50 randomized synthetic price paths (including flat periods, extreme ±15% crash days, and 10% missing holiday rows) pass through all regime modes, Monte Carlo, and backtester with `0` uncaught exceptions or NaNs.
- [ ] **Accessibility & Dual Theme Check:** Both Dark and Light themes render with readable chart axes/tooltips (no white-on-white or dark-on-dark labels), keyboard focus rings visible, and `Ctrl+K` command palette operable via keyboard alone.
- [ ] **Clean Container / Fresh-Env Boot:** Fresh startup against an empty SQLite DB cleanly initializes schema, loads `SP500.csv`, and passes `GET /api/health` within 3 seconds.

### 5.3 Phase 5 Exit Gate
- Full test suite (`python -m unittest discover -s backend/tests -v` or `pytest -v`) passes 100% with `0` skips on core invariants.
- E2E browser suite passes across desktop (`1440×900`) and mobile (`390×844`) viewports in both Dark and Light themes.

---

## Master Sign-Off Checklist (Agent Self-Verification Protocol)

Before reporting final roadmap completion to the user, the implementing agent **must execute and record pass/fail evidence** for every row below:

| Gate ID | Verification Command / Check | Pass Condition |
| :--- | :--- | :--- |
| `G-01` | `python -m unittest discover -s markov_investment_app/backend/tests -v` | Exit code `0`; all Phase 1–5 tests green |
| `G-02` | Strict JSON NaN audit across every `/api/*` response (`allow_nan=False`) | `0` serialization errors |
| `G-03` | Truncation Invariance Test (HMM filter & walk-forward backtests) | `max_abs_diff < 1e-9` (zero look-ahead) |
| `G-04` | `node --check markov_investment_app/frontend/js/*.js` | Exit code `0` for every module |
| `G-05` | Live browser E2E check across Tabs 1–5 at `1440×900` & `768×1024` | `0` console errors, `0` failed requests, `0` clipped SVG/KPI text |
| `G-06` | Offline resilience check (network disabled / mocked timeout) | App loads `SP500.csv` & cached series cleanly; graceful error toast on fetch |
| `G-07` | Restart persistence check (SQLite) | Uploaded CSVs, saved experiments, and alert rules survive server restart |
| `G-08` | Latency & concurrency benchmark (20 concurrent calls) | `100%` HTTP 200, `p95 < 1.5s` |

When **G-01 through G-08** all report **PASS** with fresh command output and host-verified browser screenshots, the roadmap implementation is **objectively complete**.
