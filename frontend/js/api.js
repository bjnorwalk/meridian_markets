/**
 * api.js
 * ------
 * Complete API client for Phases 1–5, formatting utilities, and non-blocking toasts.
 */

const API_BASE =
    window.location.protocol === "file:"
        ? "http://127.0.0.1:5000"
        : window.location.origin;

let dashboardAbortController = null;

function buildQuery(params = {}) {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([key, val]) => {
        if (val !== undefined && val !== null && val !== "") {
            qs.set(key, String(val));
        }
    });
    const str = qs.toString();
    return str ? `?${str}` : "";
}

async function requestJson(path, options = {}) {
    const res = await fetch(`${API_BASE}${path}`, { credentials: "same-origin", ...options });
    let data = null;
    try {
        data = await res.json();
    } catch {
        data = null;
    }
    if (!res.ok) {
        const msg = (data && data.error) || `HTTP ${res.status} error`;
        throw new Error(msg);
    }
    return data;
}

const postJson = (path, payload) =>
    requestJson(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload || {}),
    });

export async function fetchDashboard(params) {
    if (dashboardAbortController) {
        dashboardAbortController.abort();
    }
    dashboardAbortController = new AbortController();
    return requestJson(`/api/dashboard${buildQuery(params)}`, {
        signal: dashboardAbortController.signal,
    });
}

export const fetchPredict = (payload) => postJson("/api/predict", payload);
export const fetchMonteCarlo = (payload) => postJson("/api/montecarlo", payload);
export const fetchShockMonteCarlo = (payload) => postJson("/api/montecarlo/shock", payload);
export const fetchBacktest = (payload) => postJson("/api/backtest", payload);
export const fetchPortfolioBacktest = (payload) => postJson("/api/backtest/portfolio", payload);
export const fetchRobustnessAudit = (payload) => postJson("/api/backtest/robustness", payload);
export const fetchCrossMarket = (payload) => postJson("/api/cross-market", payload);
export const fetchMacroTransitions = (payload) => postJson("/api/macro-transitions", payload);
export const uploadCsvDataset = (filename, csvText, name = "") =>
    postJson("/api/upload", { filename, csv_text: csvText, name });
export const searchTickers = (query = "", limit = 10) =>
    requestJson(`/api/tickers/search${buildQuery({ q: query, limit })}`);
export const fetchLiveTicker = (symbol, source = "auto", forceRefresh = false) =>
    postJson("/api/fetch", { symbol, source, force_refresh: forceRefresh });

// Persistence, Alerts & Reports (Phase 4)
export const fetchExperiments = () => requestJson("/api/experiments");
export const saveExperiment = (payload) => postJson("/api/experiments", payload);
export const deleteExperiment = (id) => requestJson(`/api/experiments/${id}`, { method: "DELETE" });

export const fetchAlerts = () => requestJson("/api/alerts");
export const createAlertRule = (payload) => postJson("/api/alerts", payload);
export const deleteAlertRule = (id) => requestJson(`/api/alerts/${id}`, { method: "DELETE" });
export const evaluateAlerts = () => postJson("/api/alerts/evaluate", {});

export const fetchMarkdownReport = (payload) => postJson("/api/report/markdown", payload);

// Phases 6–10 APIs
export const fetchHsmmBocpd = (payload) => postJson("/api/hsmm-bocpd", payload);
export const fetchCopulaMc = (payload) => postJson("/api/copula-mc", payload);
export const fetchVolSurface = (payload) => postJson("/api/options/surface", payload);
export const fetchOptionsHedge = (payload) => postJson("/api/options/hedge", payload);
export const fetchExecutionBacktest = (payload) => postJson("/api/execution/backtest", payload);
export const fetchPaperPortfolios = () => requestJson("/api/paper/portfolios");
export const createPaperPortfolio = (payload) => postJson("/api/paper/portfolios", payload);
export const rebalancePaperPortfolio = (payload) => postJson("/api/paper/rebalance", payload);
export const resetPaperPortfolio = (payload) => postJson("/api/paper/reset", payload);
export const fetchDrift = (payload) => postJson("/api/drift", payload);
export const fetchFactors = (payload) => postJson("/api/factors", payload);
export const askCopilot = (payload) => postJson("/api/copilot", payload);
export const fetchLineage = () => requestJson("/api/lineage");
export const createLineage = (payload) => postJson("/api/lineage", payload);
export const replayLineage = (manifestId) => postJson("/api/lineage/replay", { manifest_id: manifestId });
export const fetchPlugins = () => requestJson("/api/plugins");

// Live Portfolio View APIs
export const fetchPortfolioOverview = (params) => requestJson(`/api/portfolio/overview${buildQuery(params)}`);
export const createUserPortfolio = (payload) => postJson("/api/portfolio/create", payload);
export const deleteUserPortfolio = (id) => requestJson(`/api/portfolio/${id}`, { method: "DELETE" });
export const applyPortfolioTemplate = (payload) => postJson("/api/portfolio/template", payload);
export const upsertPortfolioPosition = (payload) => postJson("/api/portfolio/position", payload);
export const removePortfolioPosition = (payload) => postJson("/api/portfolio/position/delete", payload);
export const executePortfolioRebalance = (payload) => postJson("/api/portfolio/rebalance", payload);

// Phase 11 & 12: Auth, Watchlist, Live Context, Crash Test, DCA & Guided Surface
export const fetchAuthMe = () => requestJson("/api/auth/me");
export const registerUser = (payload) => postJson("/api/auth/register", payload);
export const loginUser = (payload) => postJson("/api/auth/login", payload);
export const logoutUser = () => postJson("/api/auth/logout", {});
export const fetchWatchlist = () => requestJson("/api/watchlist");
export const addWatchlistSymbol = (payload) => postJson("/api/watchlist", payload);
export const removeWatchlistSymbol = (symbol) => postJson("/api/watchlist/remove", { symbol });
export const fetchTickerContext = (params) => requestJson(`/api/ticker/context${buildQuery(params)}`);
export const fetchSimplePulse = (params) => requestJson(`/api/simple/pulse${buildQuery(params)}`);
export const fetchPortfolioCrashTest = (payload) => postJson("/api/portfolio/crash-test", payload);
export const fetchPortfolioDcaPlan = (payload) => postJson("/api/portfolio/dca-plan", payload);
export const importPortfolioCsv = (payload) => postJson("/api/portfolio/import-csv", payload);
export const fetchDataStatus = () => requestJson("/api/data/status");
export const refreshLiveData = (forceRefresh = true) => postJson("/api/data/refresh", { force_refresh: forceRefresh });

// Phase 13 (v11.0): Cash-Flow TWR/XIRR Accounting, ETF Overlap X-Ray & Tax-Loss Harvesting
export const fetchPortfolioAccounting = (params) => requestJson(`/api/portfolio/accounting${buildQuery(params)}`);
export const addPortfolioTransaction = (payload) => postJson("/api/portfolio/transactions", payload);
export const deletePortfolioTransaction = (payload) => postJson("/api/portfolio/transactions/delete", payload);

// Phase 14 (v12.0): Automated Daily EOD Briefings, Multi-Channel Alerts & Signed Read-Only Share Snapshots
export const fetchBriefingPreview = (params) => requestJson(`/api/briefings/preview${buildQuery(params)}`);
export const createBriefingChannel = (payload) => postJson("/api/briefings/channels", payload);
export const deleteBriefingChannel = (id) => requestJson(`/api/briefings/channels/${id}`, { method: "DELETE" });
export const runEodBriefing = (payload) => postJson("/api/briefings/run", payload);
export const fetchShares = () => requestJson("/api/shares");
export const createShareSnapshot = (payload) => postJson("/api/shares", payload);
export const resolveShareSnapshot = (token) => requestJson(`/api/shares/${encodeURIComponent(token)}`);
export const revokeShareSnapshot = (id) => requestJson(`/api/shares/${encodeURIComponent(id)}`, { method: "DELETE" });

// v12.5 Real-Time Quotes (SSE), Finnhub Market Intelligence, FRED Macro Pack & Corporate Dividend Sync
export const fetchLiveQuotes = (symbols = []) =>
    requestJson(`/api/quotes/live${buildQuery({ symbols: Array.isArray(symbols) ? symbols.join(",") : symbols })}`);
export const getQuoteStreamUrl = (symbols = [], interval = 15) =>
    `${API_BASE}/api/quotes/stream${buildQuery({ symbols: Array.isArray(symbols) ? symbols.join(",") : symbols, interval })}`;
export const fetchMarketIntelligence = (params) => requestJson(`/api/market/intelligence${buildQuery(params)}`);
export const fetchFredMacro = (refresh = false) =>
    requestJson(`/api/macro/fred${buildQuery({ refresh: refresh ? "true" : "" })}`);
export const syncPortfolioDividends = (payload) => postJson("/api/portfolio/sync-dividends", payload);

export function fmtPct(val, decimals = 2, signed = false) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const pct = Number(val) * 100;
    const prefix = signed && pct > 0 ? "+" : "";
    return `${prefix}${pct.toFixed(decimals)}%`;
}

export function fmtNum(val, decimals = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
    });
}

export function fmtCurrency(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return `$${Number(val).toLocaleString("en-US", {
        minimumFractionDigits: 0,
        maximumFractionDigits: 0,
    })}`;
}

export function hexToRgba(hex, alpha = 1) {
    const clean = (hex || "#38bdf8").replace("#", "");
    const num = parseInt(clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function showToast(message, type = "info", duration = 3600) {
    const stack = document.getElementById("toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast toast-${type}`;
    el.textContent = message;
    stack.appendChild(el);
    window.setTimeout(() => {
        el.style.opacity = "0";
        el.style.transition = "opacity 0.2s ease";
        window.setTimeout(() => el.remove(), 220);
    }, duration);
}
