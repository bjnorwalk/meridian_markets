# REGIME // Product Roadmap v8.0 → v10.0
## Dual-Surface Architecture (Option 2) & Critical Production Capabilities

> **Strategic Architecture (Option 2):** One unified quantitative Python backend engine powering **two distinct, purpose-built frontend surfaces**:
> - **Guided Investor Surface (`/simple`)** — Calm, jargon-free market weather, portfolio health scoring, crash tests, DCA goal projection, watchlist sparklines, and plain-English news & AI guidance for everyday investors.
> - **Quant Pro Terminal (`/` & `/terminal`)** — Full institutional 7-tab Markov, Gaussian/Student-$t$ HMM, HSMM/BOCPD, Options/VRP, Microstructure/Tax, 5-Factor OLS, SHA-256 Lineage, and Copilot workbench.
> - Both surfaces share a **single REST API, authentication layer, persistent database, live Yahoo/FRED/Stooq feed cache, and instant `Guided ↔ Quant Pro` switcher**.

---

## Architecture Blueprint

```
                        ┌──────────────────────────────────────────────┐
                        │        Unified Fast/Stdlib HTTP Server       │
                        │    (Rate Limiter · Auth Sessions · CORS)     │
                        └───────────────┬──────────────────────────────┘
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼                                                               ▼
┌──────────────────────────────┐                        ┌──────────────────────────────┐
│  Guided Surface (/simple)    │                        │  Quant Pro Terminal (/)      │
│  4 Clean Tabs · Zero Jargon  │◄─── Shared api.js ────►│  7 Institutional Tabs        │
│  • Market Weather Pulse      │    & Mode Switcher     │  • Regimes, HMM & t-HMM      │
│  • Portfolio Health & Crash  │                        │  • Live Portfolio & Risk     │
│  • DCA Wealth Goal Planner   │                        │  • Matrix, HSMM & BOCPD      │
│  • Watchlist, News & Lookup  │                        │  • Forecast, Backtest, Vol   │
└──────────────┬───────────────┘                        └──────────────┬───────────────┘
               └───────────────────────────┬───────────────────────────┘
                                           ▼
        ┌──────────────────────────────────────────────────────────────────────┐
        │                  Shared Quantitative & Persistence Core              │
        │  user_auth · market_context · investor_insights · portfolio_manager  │
        │  model · hmm · hmm_student_t · hsmm · options_lab · execution_sim    │
        └──────────────────────────────────────────────────────────────────────┘
```

---

## Phased Delivery Roadmap & Success Gates (`G-17` → `G-24`)

### Phase 11 (`v8.0`) — Auth, Watchlist, Market Context, Rate Limiting & Railway Hardening *(Implementing Now)*
- **User Accounts & Isolation (`backend/user_auth.py`):**
  - Salted PBKDF2-HMAC-SHA256 password hashing, cryptographically random session tokens (`X-Session-Token` + `HttpOnly` cookie), per-user isolated workspace (`user_<id>`), plus zero-friction guest demo mode (`default`).
- **Live Market Pulse Tape, Persistent Watchlist & News Context (`backend/market_context.py`):**
  - Per-user SQLite watchlist pre-seeded with `SPY`, `QQQ`, `NVDA`, `AAPL`, `TLT`, `GLD`, `BTC-USD`, `^VIX`.
  - Live ticker context endpoint (`/api/ticker/context`): current price, 1D %, 52-week high/low range bar, 20D annualized vol, simple Risk Tier (`Calm / Moderate / High / Extreme`), sparkline, and **live clickable Yahoo Finance news headlines**.
- **Production Hardening (`server.py`, `railway.json`, `Dockerfile`):**
  - Per-IP sliding-window token-bucket rate limiter on compute/fetch routes (`HTTP 429` + `X-RateLimit-Remaining`).
  - Dynamic `$PORT`-aware `Dockerfile` healthcheck + restored `railway.json` deployment manifest.
- **Gates:**
  - **G-17 (Auth & Isolation):** Register/login/logout roundtrip passes; User A cannot read or mutate User B's portfolio or watchlist; bad credentials return `401`.
  - **G-18 (Watchlist, Context & Rate Limit):** Watchlist CRUD persists across reloads; ticker context returns finite 52W metrics & news schema (`allow_nan=False`); rate limiter enforces burst cap cleanly.

### Phase 12 (`v8.5`) — Guided Investor Surface (`/simple`), Portfolio Health, Crash Test, DCA Planner & Brokerage CSV Import *(Implementing Now)*
- **Portfolio Health Score & Plain-English Diagnostics (`backend/investor_insights.py`):**
  - Deterministic `0–100` score + letter grade (`A+` → `D`) across Diversification, Concentration, Risk Balance, Drawdown Control, and Cash Cushion, with actionable plain-English checklist items.
- **Interactive Historical Crash Test (`POST /api/portfolio/crash-test`):**
  - Estimates exact dollar and % drawdown of the user's current holdings across 5 named stress events (*COVID-19 Shock*, *2022 Rate-Hike Bear*, *Tech -25% Selloff*, *Stagflation Spike*, *Flash Crash*).
- **Markov-Regime DCA Wealth Goal Simulator (`POST /api/portfolio/dca-plan`):**
  - Multi-year monthly contribution simulation (`5`–`30` yrs) with Markov regime-switching returns, outputting P10 / P50 / P90 wealth curves, total contributed vs. compounding gain, and probability of reaching a user target.
- **Brokerage CSV Importer (`POST /api/portfolio/import-csv`):**
  - Auto-detects `Symbol/Ticker`, `Shares/Quantity`, `Avg Cost/Cost Basis` columns from Robinhood, Fidelity, Schwab, IBKR, or generic CSVs and imports holdings directly into the active portfolio.
- **Guided Surface (`/simple`):**
  - Dedicated 4-tab everyday investor UI (`Pulse`, `My Portfolio`, `Goal Planner`, `Watchlist & News`) sharing the Minimal Cyber-Sigilism dark/light palette, with instant `Guided ↔ Quant Pro` switching.
- **Gates:**
  - **G-19 (Health, Crash Test & DCA Math):** Health score strictly bounded `[0, 100]`; DCA P10 ≤ P50 ≤ P90 at every year; zero-contribution sanity check matches compounding; CSV importer accurately parses multi-broker formats.
  - **G-20 (Dual-Surface Browser E2E):** Both `/simple` and `/` load with `0` console errors, `0` failed requests (`>= 400`), `0` horizontal overflow, live mode switching, working Auth modal, Crash Test, and DCA Goal Planner.

### Phase 13 (`v9.0`) — True Cash-Flow Portfolio Accounting & Overlap X-Ray
- Transaction-ledger **Time-Weighted Return (TWR)** and **Money-Weighted Return (XIRR)** from dated buys/sells/deposits/dividends.
- **Sector, Factor & ETF Overlap X-Ray** (detecting hidden mega-cap duplication across `SPY`, `QQQ`, `VTI`, and single stocks).
- Tax-loss harvesting opportunity scanner with wash-sale 30-day window warnings.
- **Gates:** **G-21** — TWR matches cash-flow-neutral benchmark to `< 1e-6`; XIRR NPV residual `< 1e-6`.

### Phase 14 (`v9.5`) — Automated Daily Alerts, EOD Briefings & Shareable Snapshots
- Background scheduled evaluator checking regime flips, drawdown breaches, and portfolio drift daily after market close with **Email / Discord / Slack / Telegram** delivery.
- Read-only signed snapshot links (`?share=<token>`) for sharing portfolio stress tests or regime briefs safely.
- **Gates:** **G-22** — Scheduled alert delivery idempotent per `(user_id, rule_id, date)`; shared snapshot cannot mutate source workspace.

### Phase 15 (`v10.0`) — Managed Postgres, Shared Cache & Mobile PWA
- Dual database adapter (`SQLite` local dev + `PostgreSQL` via `DATABASE_URL` on Railway) so user data persists seamlessly across container deploys without manual volumes.
- Shared DB/Redis quote cache to prevent upstream Yahoo Finance rate-limiting under multi-user traffic.
- Installable mobile-first PWA manifest + bottom tab bar for `/simple` on phones.
- **Gates:** **G-23** — Zero data loss across container restart with `DATABASE_URL`; **G-24** — Mobile `390×844` layout passes with `0` overflow.
