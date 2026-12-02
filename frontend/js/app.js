/**
 * app.js
 * ------
 * Main controller for REGIME // Quantitative Markov Market Terminal v3.0.
 * Coordinates Phases 1–5:
 *  - Discrete 3/5-State, Vol x Trend, and Gaussian HMM-3 / HMM-4 models
 *  - Interactive Price Chart Brushing -> live recompute
 *  - Bidirectional URL state synchronization (?dataset=&mode=&thr=&start=&end=&tab=)
 *  - Cross-Market Correlations, Lead-Lag Lift & Real-Time Macro Stress Slider
 *  - Multi-Asset Walk-Forward Portfolio, Robustness & Overfitting Audit, Shock Stress
 *  - SQLite Saved Experiments, Alert Rules, Markdown Research Memo Export
 *  - Dual Theme (Dark Terminal / Editorial Light Desk) + Ctrl+K Command Palette
 */

import {
    addPortfolioTransaction,
    applyPortfolioTemplate,
    askCopilot,
    createAlertRule,
    createLineage,
    createPaperPortfolio,
    createUserPortfolio,
    deleteAlertRule,
    deleteExperiment,
    deletePortfolioTransaction,
    deleteUserPortfolio,
    evaluateAlerts,
    executePortfolioRebalance,
    fetchAlerts,
    fetchAuthMe,
    fetchBacktest,
    fetchCrossMarket,
    fetchDashboard,
    fetchDrift,
    fetchExecutionBacktest,
    fetchExperiments,
    fetchFactors,
    fetchHsmmBocpd,
    fetchLineage,
    fetchLiveTicker,
    fetchMacroTransitions,
    fetchMarkdownReport,
    fetchMonteCarlo,
    fetchOptionsHedge,
    fetchPaperPortfolios,
    fetchPlugins,
    fetchPortfolioAccounting,
    fetchPortfolioBacktest,
    fetchPortfolioOverview,
    fetchPredict,
    fetchRobustnessAudit,
    fetchShockMonteCarlo,
    fetchVolSurface,
    fetchWatchlist,
    fmtCurrency,
    fmtNum,
    fmtPct,
    hexToRgba,
    importPortfolioCsv,
    loginUser,
    logoutUser,
    rebalancePaperPortfolio,
    refreshLiveData,
    registerUser,
    removePortfolioPosition,
    replayLineage,
    resetPaperPortfolio,
    saveExperiment,
    searchTickers,
    showToast,
    syncPortfolioDividends,
    uploadCsvDataset,
    upsertPortfolioPosition,
} from "./api.js";
import { runStreamingCopilotTurn } from "./copilotStream.js";
import {
    hydrateFredMacroStrip,
    hydrateMarketIntelStrip,
    startLiveQuoteStream,
} from "./liveQuotes.js";
import { initPwa } from "./pwa.js";
import {
    appendCopilotTurn,
    renderDriftPanel,
    renderExecutionAndTax,
    renderFactorAttribution,
    renderHsmmBocpd,
    renderLineageList,
    renderPaperDesk,
    renderVolAndHedges,
} from "./advancedLabs.js";
import {
    getPriceChartInstance,
    renderBacktestCharts,
    renderConvergenceChart,
    renderMonteCarloCharts,
    renderPriceHistoryChart,
    renderRegimeProfileChart,
    renderRollingPersistenceChart,
} from "./charts.js";
import {
    renderCorrelationHeatmap,
    renderLeadLagTable,
    renderMacroTransitionMatrix,
} from "./crossMarket.js";
import {
    renderMfptMatrix,
    renderRegimeStatsTable,
    renderSecondOrderTable,
    renderStatisticalDiagnostics,
    renderTransitionMatrix,
} from "./matrix.js";
import {
    renderPortfolioResults,
    renderRobustnessResults,
    renderShockResults,
} from "./portfolioAndStress.js";
import {
    renderFullPortfolioView,
    renderPortfolioAccounting,
    renderPortfolioAllocationDonut,
    renderPortfolioAssetOptions,
    renderPortfolioEquityChart,
} from "./portfolioView.js";
import { renderStateGraph } from "./stateGraph.js";
import { checkAndRenderSharedSnapshot, openBriefingsModal } from "./briefingsModal.js";
import { isLightweightAvailable, renderLightweightHero } from "./heroChart.js";
import { RegimeFluidShader } from "./regimeShader.js";
import {
    isSfxEnabled,
    mountRotaryEncoder,
    playDetentClick,
    playSwitchClick,
    setOdometerText,
    setSfxEnabled,
} from "./tactileDeck.js";

let proShader = null;
let thrRotary = null;

const state = {
    dataset: "sp500",
    regimeMode: "returns_3",
    threshold: 0.005,
    startDate: "",
    endDate: "",
    era: "all",
    priceView: "price",
    matrixMode: "prob",
    activeTab: "overview",
    btSubmode: "single",
    dashboard: null,
    lastForecast: null,
    lastMonteCarlo: null,
    lastShock: null,
    lastBacktest: null,
    lastPortfolio: null,
    lastRobustness: null,
    lastCrossMarket: null,
    lastMacro: null,
    lastHsmmBocpd: null,
    lastDrift: null,
    lastVolSurface: null,
    lastHedge: null,
    lastExec: null,
    lastFactors: null,
    lastPortfolioView: null,
    activePortfolioId: null,
    pvEquityView: "equity",
    pvAllocView: "weight",
    pvTargetEngine: "",
    btWeights: {},
    selectedCmAssets: ["sp500", "qqq_macro", "tlt_macro", "gld_macro"],
    selectedPortAssets: ["sp500", "qqq_macro", "tlt_macro", "gld_macro"],
    macroDataset: "vix_macro",
    pendingUpload: null,
    splitView: false,
};

let sliderTimer = null;

function setStatus(text, variant = "ok") {
    const pill = document.getElementById("live-status-pill");
    const label = document.getElementById("status-text");
    if (!pill || !label) return;
    pill.classList.remove("loading", "error");
    if (variant === "loading") pill.classList.add("loading");
    if (variant === "error") pill.classList.add("error");
    label.textContent = text;
}

function getModelParams() {
    return {
        dataset: state.dataset,
        regime_mode: state.regimeMode,
        threshold: state.threshold,
        start_date: state.startDate,
        end_date: state.endDate,
    };
}

// ---------------- Phase 4: Bidirectional URL State Sync ----------------
function hydrateFromUrl() {
    const qs = new URLSearchParams(window.location.search);
    if (qs.get("dataset")) state.dataset = qs.get("dataset");
    const mode = qs.get("mode");
    if (["returns_3", "returns_5", "volatility_4", "hmm_3", "hmm_4", "t_hmm_3", "t_hmm_4"].includes(mode)) {
        state.regimeMode = mode;
    }
    const thr = parseFloat(qs.get("thr"));
    if (!Number.isNaN(thr) && thr >= 0.001 && thr <= 0.05) {
        state.threshold = thr;
    }
    if (qs.get("start")) {
        state.startDate = qs.get("start");
        state.era = "";
    }
    if (qs.get("end")) {
        state.endDate = qs.get("end");
        state.era = "";
    }
    const tab = qs.get("tab");
    if (["overview", "portfolio", "matrix", "forecast", "backtest", "crossmarket", "volhedges"].includes(tab)) {
        state.activeTab = tab;
    }

    // Apply hydrated UI controls
    document.querySelectorAll("#regime-mode-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b.getAttribute("data-mode") === state.regimeMode)
    );
    const slider = document.getElementById("threshold-slider");
    const readout = document.getElementById("threshold-readout");
    if (slider) slider.value = (state.threshold * 100).toFixed(2);
    if (readout) readout.textContent = `±${(state.threshold * 100).toFixed(2)}%`;
    switchTab(state.activeTab, false);
}

function syncToUrl() {
    const qs = new URLSearchParams();
    qs.set("dataset", state.dataset);
    qs.set("mode", state.regimeMode);
    qs.set("thr", state.threshold.toFixed(4));
    if (state.startDate) qs.set("start", state.startDate);
    if (state.endDate) qs.set("end", state.endDate);
    if (state.activeTab !== "overview") qs.set("tab", state.activeTab);
    const nextUrl = `${window.location.pathname}?${qs.toString()}`;
    window.history.replaceState(null, "", nextUrl);
}

// ---------------- Phase 5: Dual Theme Toggle ----------------
function applyTheme(themeName, rerender = true) {
    const isLight = themeName === "light";
    document.body.classList.toggle("theme-light", isLight);
    localStorage.setItem("regime_theme", isLight ? "light" : "dark");
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) {
        const span = btn.querySelector("span");
        if (span) span.textContent = isLight ? "Obsidian Horology Dark" : "Swiss Monograph Light";
        else btn.textContent = isLight ? "Dark" : "Light";
    }

    if (rerender && state.dashboard) {
        renderHeroStage(state.dashboard);
        renderStateGraph(
            document.getElementById("state-graph-container"),
            document.getElementById("graph-inspector"),
            document.getElementById("graph-selected-badge"),
            state.dashboard,
            onGraphStateSelect
        );
        renderRegimeProfileChart(state.dashboard);
        renderRollingPersistenceChart(state.dashboard);
        if (state.lastForecast) renderConvergenceChart(state.lastForecast.trajectory, state.dashboard.states);
        if (state.lastMonteCarlo) renderMonteCarloCharts(state.lastMonteCarlo);
        if (state.lastShock) renderShockResults(state.lastShock);
        if (state.lastBacktest) renderBacktestCharts(state.lastBacktest);
        if (state.lastPortfolio) renderPortfolioResults(state.lastPortfolio);
        if (state.lastHsmmBocpd) renderHsmmBocpd(state.lastHsmmBocpd);
        if (state.lastDrift) renderDriftPanel(state.lastDrift);
        if (state.lastHedge) renderVolAndHedges(state.lastVolSurface, state.lastHedge);
        if (state.lastExec) renderExecutionAndTax(state.lastExec);
        if (state.lastPortfolioView) {
            renderFullPortfolioView(
                state.lastPortfolioView,
                { equityView: state.pvEquityView, allocView: state.pvAllocView },
                getPortfolioViewCallbacks()
            );
        }
    }
}

function computeEraRange(era, minDateStr, maxDateStr) {
    if (!maxDateStr) return { start: "", end: "" };
    const maxD = new Date(`${maxDateStr}T00:00:00`);
    const minD = minDateStr ? new Date(`${minDateStr}T00:00:00`) : null;
    const fmt = (d) => d.toISOString().slice(0, 10);
    const clampStart = (candidate) => (!minD ? fmt(candidate) : fmt(candidate < minD ? minD : candidate));

    if (era === "all") return { start: "", end: "" };
    if (era === "1y") { const d = new Date(maxD); d.setFullYear(d.getFullYear() - 1); return { start: clampStart(d), end: maxDateStr }; }
    if (era === "3y") { const d = new Date(maxD); d.setFullYear(d.getFullYear() - 3); return { start: clampStart(d), end: maxDateStr }; }
    if (era === "5y") { const d = new Date(maxD); d.setFullYear(d.getFullYear() - 5); return { start: clampStart(d), end: maxDateStr }; }
    if (era === "covid") return { start: "2020-01-01", end: "2020-12-31" };
    if (era === "bear22") return { start: "2022-01-01", end: "2022-12-31" };
    if (era === "rally23") return { start: "2023-01-01", end: maxDateStr };
    return { start: "", end: "" };
}

function onGraphStateSelect(selectedStateName) {
    const sel = document.getElementById("forecast-state-select");
    if (sel) {
        sel.value = selectedStateName;
        runForecastAndMonteCarlo(false);
    }
}

function renderDatasetSelectors(datasets) {
    if (!Array.isArray(datasets)) return;
    const sel = document.getElementById("dataset-select");
    if (sel) {
        sel.innerHTML = datasets
            .map((ds) => `<option value="${ds.id}" ${ds.id === state.dataset ? "selected" : ""}>${ds.name} (${ds.rows.toLocaleString()}d)</option>`)
            .join("");
    }

    // Macro driver selector
    const macroSel = document.getElementById("cm-macro-select");
    if (macroSel) {
        const prev = macroSel.value || state.macroDataset;
        macroSel.innerHTML = datasets
            .map((ds) => `<option value="${ds.id}" ${ds.id === prev ? "selected" : ""}>${ds.name}</option>`)
            .join("");
        state.macroDataset = macroSel.value;
    }

    // Cross-market & Portfolio checklists
    const renderChecklist = (elId, selectedArr, onChange) => {
        const box = document.getElementById(elId);
        if (!box) return;
        const validIds = new Set(datasets.map((d) => d.id));
        const activeSet = new Set(selectedArr.filter((id) => validIds.has(id)));
        if (activeSet.size < 2) {
            datasets.slice(0, 4).forEach((d) => activeSet.add(d.id));
        }
        box.innerHTML = datasets
            .filter((d) => d.id !== "vix_macro" || elId === "cm-asset-checklist")
            .map(
                (ds) =>
                    `<label class="asset-check-pill"><input type="checkbox" value="${ds.id}" ${activeSet.has(ds.id) ? "checked" : ""} /><span>${ds.name}</span></label>`
            )
            .join("");
        box.querySelectorAll("input[type=checkbox]").forEach((cb) => {
            cb.addEventListener("change", () => {
                const checked = Array.from(box.querySelectorAll("input:checked")).map((i) => i.value);
                onChange(checked);
            });
        });
    };

    renderChecklist("cm-asset-checklist", state.selectedCmAssets, (arr) => {
        state.selectedCmAssets = arr;
    });
    renderChecklist("port-asset-checklist", state.selectedPortAssets, (arr) => {
        state.selectedPortAssets = arr;
    });
    renderPortfolioAssetOptions(datasets);
}

function renderKpis(data) {
    const meta = data.metadata || {};
    const stats = data.stats || {};
    const spectral = data.spectral || {};
    const states = data.states || [];
    const curStateObj = states.find((s) => s.name === meta.current_state);

    document.getElementById("kpi-latest-date").textContent = meta.latest_date || "--";
    setOdometerText(document.getElementById("kpi-latest-close"), fmtNum(meta.latest_close, 2));

    const deltaEl = document.getElementById("kpi-latest-delta");
    const lr = meta.latest_return ?? 0;
    deltaEl.textContent = `${fmtPct(lr, 2, true)} last session`;
    deltaEl.className = `kpi-sub mono ${lr >= 0 ? "pos" : "neg"}`;

    const curEl = document.getElementById("kpi-current-state");
    curEl.textContent = meta.current_state || "--";
    curEl.style.color = curStateObj ? curStateObj.color : "var(--text-primary)";

    // Sync Living Regime Horizon Aura (Direction 4) with current active regime
    const stateIdx = states.findIndex((s) => s.name === meta.current_state);
    const tone =
        states.length <= 1
            ? "neutral"
            : stateIdx <= 0
              ? "bear"
              : stateIdx >= states.length - 1
                ? "bull"
                : "neutral";
    document.body.setAttribute("data-regime-tone", tone);

    document.getElementById("kpi-streak-badge").textContent = meta.current_streak ? `${meta.current_streak}d streak` : "--";

    const curStat = (data.regime_stats || []).find((r) => r.name === meta.current_state);
    document.getElementById("kpi-state-share").textContent = curStat
        ? `Steady-state π: ${fmtPct(curStat.stationary_share, 1)} · Stay: ${fmtPct(curStat.self_persistence, 1)}`
        : "--";

    const cagrEl = document.getElementById("kpi-cagr");
    cagrEl.textContent = `${fmtPct(stats.cagr, 1, true)} / ${fmtPct(stats.annualized_volatility, 1)}`;
    cagrEl.className = `kpi-value mono ${(stats.cagr ?? 0) >= 0 ? "pos" : "neg"}`;
    document.getElementById("kpi-sharpe").textContent = `Sharpe ${fmtNum(stats.sharpe_ratio, 2)}`;
    document.getElementById("kpi-vol-dd").textContent = `DD ${fmtPct(stats.max_drawdown, 1)} · Tot ${fmtPct(stats.total_return, 0, true)}`;

    const dom = meta.dominant_transition;
    if (dom) {
        const fromObj = states.find((s) => s.name === dom.from);
        const toObj = states.find((s) => s.name === dom.to);
        const domEl = document.getElementById("kpi-dom-transition");
        domEl.textContent = `${fromObj ? fromObj.short_name : dom.from} → ${toObj ? toObj.short_name : dom.to}`;
        domEl.title = `${dom.from} → ${dom.to}`;
        document.getElementById("kpi-dom-prob").textContent = `P=${fmtPct(dom.prob, 1)}`;
        document.getElementById("kpi-dom-count").textContent = `${dom.count.toLocaleString()} occurrences`;
    }

    document.getElementById("kpi-mixing-steps").textContent = `${spectral.mixing_steps_1pct ?? "--"} days`;
    document.getElementById("kpi-spectral-gap").textContent = `Gap ${fmtNum(spectral.spectral_gap, 3)}`;

    document.getElementById("kpi-num-obs").textContent = (meta.num_observations || 0).toLocaleString();
    document.getElementById("kpi-20d-vol").textContent = `20D Vol ${fmtPct(stats.current_vol_20d, 1)}`;
    document.getElementById("kpi-best-worst").textContent = `Best ${fmtPct(stats.best_day, 1, true)} · Worst ${fmtPct(stats.worst_day, 1, true)}`;

    if (proShader) {
        proShader.setState({ vol: stats.current_vol_20d ?? 0.16, tone });
    }
}

function renderHeroStage(data) {
    if (!data) return;
    const meta = data.metadata || {};
    const states = data.states || [];
    const curStateObj = states.find((s) => s.name === meta.current_state);
    const accentColor = curStateObj?.color || "#2dd4a0";

    const tickerEl = document.getElementById("hero-float-ticker");
    const dateEl = document.getElementById("hero-float-date");
    const priceEl = document.getElementById("hero-float-price");
    const deltaEl = document.getElementById("hero-float-delta");
    const regimeEl = document.getElementById("hero-float-regime");
    const subEl = document.getElementById("price-chart-subtitle");
    const engineBadge = document.getElementById("hero-engine-badge");

    const latestPriceStr = fmtNum(meta.latest_close, 2);
    const latestDateStr = meta.latest_date || "LIVE";
    const lr = meta.latest_return ?? 0;

    if (tickerEl) tickerEl.textContent = (meta.dataset_name || state.dataset || "ASSET").toUpperCase();
    if (dateEl) dateEl.textContent = latestDateStr;
    setOdometerText(priceEl, latestPriceStr);
    if (deltaEl) {
        deltaEl.textContent = `${fmtPct(lr, 2, true)} 1D`;
        deltaEl.className = `hero-delta-pill ${lr >= 0 ? "pos" : "neg"}`;
    }
    if (regimeEl) {
        regimeEl.textContent = meta.current_state ? `${meta.current_state} · ${meta.current_streak || 1}d` : "REGIME --";
        regimeEl.style.borderColor = accentColor;
        regimeEl.style.color = accentColor;
    }

    const lwWrap = document.getElementById("hero-lw-container");
    const brushWrap = document.getElementById("price-brush-wrap");
    const useLw = state.priceView === "price" && isLightweightAvailable() && (data.history?.dates?.length || 0) > 1;

    if (useLw && lwWrap && brushWrap) {
        lwWrap.classList.remove("hidden");
        brushWrap.classList.add("hidden");
        if (subEl) subEl.textContent = "60fps pan & zoom · hover crosshair to scrub · switch to Brush Regimes to drag-zoom window";
        if (engineBadge) engineBadge.textContent = "LIGHTWEIGHT 60FPS · WEBGL SHADER";
        renderLightweightHero("hero-lw-container", {
            dates: data.history.dates,
            prices: data.history.prices,
            accentColor,
            onCrosshair: (pt) => {
                if (!priceEl || !dateEl) return;
                if (pt) {
                    priceEl.textContent = fmtNum(pt.price, 2);
                    dateEl.textContent = pt.date;
                } else {
                    priceEl.textContent = latestPriceStr;
                    dateEl.textContent = latestDateStr;
                }
            },
        });
    } else if (lwWrap && brushWrap) {
        lwWrap.classList.add("hidden");
        brushWrap.classList.remove("hidden");
        if (subEl) subEl.textContent = "Drag across chart to brush date range & recompute the entire terminal live";
        if (engineBadge) engineBadge.textContent = "CHART.JS BRUSH ENGINE · REGIME OVERLAY";
        const chartView = state.priceView === "brush" ? "price" : state.priceView;
        renderPriceHistoryChart(data, chartView);
    } else {
        renderPriceHistoryChart(data, state.priceView === "brush" ? "price" : state.priceView);
    }
}

function renderLegendAndMethodology(data) {
    const legendEl = document.getElementById("regime-legend");
    if (legendEl) {
        legendEl.innerHTML = (data.states || [])
            .map((s) => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span><span>${s.name}</span></span>`)
            .join("");
    }

    const methBox = document.getElementById("methodology-box");
    if (methBox) {
        const pct = (state.threshold * 100).toFixed(2);
        const pct2 = (state.threshold * 200).toFixed(2);
        const volMed = ((data.metadata?.vol_median || 0.15) * 100).toFixed(1);
        if (state.regimeMode === "returns_3") {
            methBox.innerHTML =
                `<strong>3-State Daily Return Model:</strong> Holiday rows are cleaned prior to computing consecutive trading-day returns. ` +
                `<strong>Bull</strong> (&gt; +${pct}%), <strong>Sideways</strong> (&minus;${pct}% to +${pct}%), <strong>Bear</strong> (&lt; &minus;${pct}%).`;
        } else if (state.regimeMode === "returns_5") {
            methBox.innerHTML =
                `<strong>5-State Granular Return Model:</strong> <strong>Strong Bear</strong> (&le; &minus;${pct2}%), ` +
                `<strong>Mild Bear</strong> (&minus;${pct2}% to &minus;${pct}%), <strong>Sideways</strong> (&plusmn;${pct}%), ` +
                `<strong>Mild Bull</strong> (+${pct}% to +${pct2}%), <strong>Strong Bull</strong> (&ge; +${pct2}%).`;
        } else if (state.regimeMode === "volatility_4") {
            methBox.innerHTML =
                `<strong>4-State Volatility &times; Trend Model:</strong> 20-day rolling annualized volatility ` +
                `(split at window median <strong>${volMed}%</strong>) crossed with 20-day momentum sign.`;
        } else {
            const k = state.regimeMode === "hmm_4" ? 4 : 3;
            const hmmInfo = data.hmm || {};
            const entPct = hmmInfo.current_entropy !== undefined ? `${(hmmInfo.current_entropy * 100).toFixed(1)}%` : "--";
            methBox.innerHTML =
                `<strong>${k}-State Gaussian Hidden Markov Model (EM + Viterbi):</strong> Discovers latent regimes from joint ` +
                `<code>[daily_return, log(20D_vol)]</code> emissions via multi-start Baum&ndash;Welch ` +
                `(LL=${hmmInfo.log_likelihood ?? "--"}, ${hmmInfo.n_iter ?? "--"} iters). Current causal entropy: <strong>${entPct}</strong>.`;
        }
    }
}

function syncForecastAndShockControls(data) {
    const states = data.states || [];
    const fillSelect = (id, preferred) => {
        const el = document.getElementById(id);
        if (!el) return;
        const prev = el.value;
        el.innerHTML = states.map((s) => `<option value="${s.name}">${s.name}</option>`).join("");
        const valid = new Set(states.map((s) => s.name));
        if (valid.has(prev)) el.value = prev;
        else if (preferred && valid.has(preferred)) el.value = preferred;
    };
    fillSelect("forecast-state-select", data.metadata?.current_state);
    fillSelect("shock-state-select", states[0]?.name);
}

function syncBacktestSliders(data) {
    const container = document.getElementById("bt-weight-sliders");
    if (!container) return;
    const defaults = data.default_backtest_weights || {};
    const states = data.states || [];

    const nextWeights = {};
    states.forEach((st) => {
        nextWeights[st.name] = typeof state.btWeights[st.name] === "number" ? state.btWeights[st.name] : defaults[st.name] ?? 0.5;
    });
    state.btWeights = nextWeights;

    const presets = [0, 25, 50, 75, 100];
    container.innerHTML = states
        .map((st) => {
            const pctVal = Math.round((state.btWeights[st.name] ?? 0.5) * 100);
            const padHtml = presets
                .map(
                    (p) =>
                        `<button type="button" class="te-pad-btn ${pctVal === p ? "active" : ""}" data-wp-state="${st.name}" data-wp-val="${p}">${p}%</button>`
                )
                .join("");
            return `<div class="weight-slider-row" data-weight-row="${st.name}">
                <div class="weight-slider-head">
                    <span class="regime-chip"><span class="regime-dot" style="background:${st.color}"></span>${st.name}</span>
                    <div class="te-stepper">
                        <button type="button" class="te-step-btn" data-ws-state="${st.name}" data-ws-delta="-5" aria-label="Decrease ${st.name} weight">&minus;</button>
                        <span class="mono" data-weight-readout="${st.name}" style="padding:0 5px;font-size:11px">${pctVal}%</span>
                        <button type="button" class="te-step-btn" data-ws-state="${st.name}" data-ws-delta="5" aria-label="Increase ${st.name} weight">+</button>
                    </div>
                </div>
                <div class="te-pad-row">${padHtml}</div>
                <div class="te-level-bar"><div class="te-level-fill" data-weight-bar="${st.name}" style="width:${pctVal}%;background:${st.color}"></div></div>
            </div>`;
        })
        .join("");

    const updateWeight = (name, nextPct) => {
        const clamped = Math.max(0, Math.min(100, Math.round(nextPct)));
        state.btWeights[name] = clamped / 100;
        const esc = CSS.escape(name);
        const readout = container.querySelector(`[data-weight-readout="${esc}"]`);
        const bar = container.querySelector(`[data-weight-bar="${esc}"]`);
        if (readout) readout.textContent = `${clamped}%`;
        if (bar) bar.style.width = `${clamped}%`;
        container.querySelectorAll(`[data-wp-state="${esc}"]`).forEach((b) => {
            b.classList.toggle("active", Number(b.getAttribute("data-wp-val")) === clamped);
        });
        playDetentClick(1350 + clamped * 5);
    };

    container.querySelectorAll("[data-wp-state]").forEach((btn) => {
        btn.addEventListener("click", () => {
            updateWeight(btn.getAttribute("data-wp-state"), Number(btn.getAttribute("data-wp-val")));
        });
    });
    container.querySelectorAll("[data-ws-state]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const name = btn.getAttribute("data-ws-state");
            const delta = Number(btn.getAttribute("data-ws-delta"));
            updateWeight(name, Math.round((state.btWeights[name] ?? 0.5) * 100) + delta);
        });
    });
}

function renderRecommendations(stateName, recommendations) {
    const listEl = document.getElementById("overview-recommendations");
    const labelEl = document.getElementById("playbook-state-label");
    if (labelEl) labelEl.textContent = `Research guidance conditioned on: ${stateName}`;
    if (listEl) listEl.innerHTML = (recommendations || []).map((item) => `<li>${item}</li>`).join("");
}

function renderForecastResults(pred) {
    state.lastForecast = pred;
    const states = state.dashboard?.states || [];
    const colorMap = Object.fromEntries(states.map((s) => [s.name, s.color]));
    const shortMap = Object.fromEntries(states.map((s) => [s.name, s.short_name]));

    document.getElementById("forecast-step-badge").textContent = `${pred.state} → t+${pred.steps}`;
    document.getElementById("target-step-subtitle").textContent =
        `Distribution ${pred.steps} trading day${pred.steps > 1 ? "s" : ""} ahead from ${pred.state}`;

    document.getElementById("step-prob-bars").innerHTML = (pred.probabilities || [])
        .map((entry) => {
            const color = colorMap[entry.state] || "#38bdf8";
            const pct = (entry.prob * 100).toFixed(1);
            return `<div class="prob-row">
                <div class="prob-row-head">
                    <span class="regime-chip"><span class="regime-dot" style="background:${color}"></span>${entry.state}</span>
                    <span class="mono" style="font-weight:700">${pct}%</span>
                </div>
                <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${color}"></div></div>
            </div>`;
        })
        .join("");

    const sim = pred.simulation || [];
    document.getElementById("sim-path-meta").textContent = `${sim.length - 1} transitions`;
    document.getElementById("sim-path-ribbon").innerHTML = sim
        .map((name, i) => {
            const color = colorMap[name] || "#38bdf8";
            const short = shortMap[name] || name;
            return `<span class="path-node" style="background:${hexToRgba(color, 0.25)};border-color:${hexToRgba(color, 0.65)}" title="Step t+${i}: ${name}">${i === 0 ? "t0" : `+${i}`} ${short}</span>`;
        })
        .join("");

    renderConvergenceChart(pred.trajectory, states);
    renderRecommendations(pred.state, pred.recommendations);
}

function renderMonteCarloResults(mc) {
    state.lastMonteCarlo = mc;
    const s = mc.summary || {};
    document.getElementById("mc-median-price").textContent = fmtNum(s.median_price, 2);
    const medRetEl = document.getElementById("mc-median-ret");
    medRetEl.textContent = `${fmtPct(s.median_return, 2, true)} vs ${fmtNum(mc.initial_price, 2)}`;
    medRetEl.className = `mini-sub mono ${(s.median_return ?? 0) >= 0 ? "pos" : "neg"}`;

    const probPosEl = document.getElementById("mc-prob-pos");
    probPosEl.textContent = fmtPct(s.prob_positive, 1);
    probPosEl.className = `mini-val mono ${(s.prob_positive ?? 0.5) >= 0.5 ? "pos" : "neg"}`;
    document.getElementById("mc-exp-ret").textContent = `Mean ${fmtPct(s.expected_return, 2, true)} (${mc.n_paths} paths)`;

    document.getElementById("mc-p10-p90").textContent = `${fmtNum(s.p10_price, 0)} – ${fmtNum(s.p90_price, 0)}`;
    document.getElementById("mc-var-cvar").textContent = `${fmtPct(s.var_95, 1)} / ${fmtPct(s.cvar_95, 1)}`;
    document.getElementById("mc-med-dd").textContent = fmtPct(s.median_max_drawdown, 1);
    renderMonteCarloCharts(mc);
}

function renderBacktestResults(bt) {
    state.lastBacktest = bt;
    const cfg = bt.config || {};
    const m = bt.metrics || {};
    const strat = m.strategy || {};
    const bench = m.benchmark || {};

    document.getElementById("bt-oos-window-label").textContent =
        `Out-of-sample window: ${cfg.oos_start} → ${cfg.oos_end} (${cfg.oos_days} trading days; trained on first ${cfg.train_days}d)`;
    document.getElementById("bt-exposure-badge").textContent =
        `Avg Exposure ${fmtPct(m.avg_exposure, 1)} · ${m.rebalances} rebalances`;
    renderBacktestCharts(bt);

    const rows = [
        { label: "Ending Portfolio ($10k)", s: fmtCurrency(strat.final_value), b: fmtCurrency(bench.final_value), delta: strat.final_value - bench.final_value, fmtDelta: (d) => `${d >= 0 ? "+" : "-"}${fmtCurrency(Math.abs(d))}`, higherBetter: true },
        { label: "Total OOS Return", s: fmtPct(strat.total_return, 2, true), b: fmtPct(bench.total_return, 2, true), delta: strat.total_return - bench.total_return, fmtDelta: (d) => fmtPct(d, 2, true), higherBetter: true },
        { label: "CAGR (Annualized)", s: fmtPct(strat.cagr, 2, true), b: fmtPct(bench.cagr, 2, true), delta: strat.cagr - bench.cagr, fmtDelta: (d) => fmtPct(d, 2, true), higherBetter: true },
        { label: "Annualized Volatility", s: fmtPct(strat.annualized_volatility, 2), b: fmtPct(bench.annualized_volatility, 2), delta: strat.annualized_volatility - bench.annualized_volatility, fmtDelta: (d) => fmtPct(d, 2, true), higherBetter: false },
        { label: "Sharpe Ratio", s: fmtNum(strat.sharpe, 2), b: fmtNum(bench.sharpe, 2), delta: strat.sharpe - bench.sharpe, fmtDelta: (d) => `${d >= 0 ? "+" : ""}${d.toFixed(2)}`, higherBetter: true },
        { label: "Sortino Ratio", s: fmtNum(strat.sortino, 2), b: fmtNum(bench.sortino, 2), delta: strat.sortino - bench.sortino, fmtDelta: (d) => `${d >= 0 ? "+" : ""}${d.toFixed(2)}`, higherBetter: true },
        { label: "Max Drawdown", s: fmtPct(strat.max_drawdown, 2), b: fmtPct(bench.max_drawdown, 2), delta: strat.max_drawdown - bench.max_drawdown, fmtDelta: (d) => fmtPct(d, 2, true), higherBetter: true },
        { label: "Calmar Ratio", s: fmtNum(strat.calmar, 2), b: fmtNum(bench.calmar, 2), delta: strat.calmar - bench.calmar, fmtDelta: (d) => `${d >= 0 ? "+" : ""}${d.toFixed(2)}`, higherBetter: true },
        { label: "Daily Win Rate", s: fmtPct(strat.win_rate, 1), b: fmtPct(bench.win_rate, 1), delta: strat.win_rate - bench.win_rate, fmtDelta: (d) => fmtPct(d, 1, true), higherBetter: true },
    ];
    const tbody = document.querySelector("#backtest-scorecard-table tbody");
    if (tbody) {
        tbody.innerHTML = rows
            .map((r) => {
                const isGood = r.higherBetter ? r.delta >= 0 : r.delta <= 0;
                const cls = Math.abs(r.delta) < 1e-6 ? "" : isGood ? "pos" : "neg";
                return `<tr><td>${r.label}</td><td class="num" style="font-weight:700">${r.s}</td><td class="num">${r.b}</td><td class="num ${cls}">${r.fmtDelta(r.delta)}</td></tr>`;
            })
            .join("");
    }
}

// ---------------- Sub-model Runners ----------------
async function runForecastAndMonteCarlo(onlyPath = false) {
    if (!state.dashboard) return;
    const startState = document.getElementById("forecast-state-select").value || state.dashboard.metadata?.current_state;
    const steps = Math.max(1, Math.min(60, parseInt(document.getElementById("forecast-steps-input").value, 10) || 10));
    const horizon = Math.max(5, Math.min(126, parseInt(document.getElementById("mc-horizon-input").value, 10) || 30));
    const nPaths = parseInt(document.getElementById("mc-paths-select").value, 10) || 500;

    try {
        const baseParams = getModelParams();
        const predPromise = fetchPredict({ ...baseParams, state: startState, steps });
        if (onlyPath) {
            renderForecastResults(await predPromise);
            return;
        }
        const [pred, mc] = await Promise.all([
            predPromise,
            fetchMonteCarlo({ ...baseParams, state: startState, horizon, n_paths: nPaths }),
        ]);
        renderForecastResults(pred);
        renderMonteCarloResults(mc);
    } catch (err) {
        showToast(`Forecast error: ${err.message}`, "error");
    }
}

async function runShockStress() {
    if (!state.dashboard) return;
    const shockState = document.getElementById("shock-state-select")?.value;
    const shockDays = Math.max(1, Math.min(30, parseInt(document.getElementById("shock-days-input")?.value, 10) || 10));
    const horizon = Math.max(shockDays + 10, parseInt(document.getElementById("mc-horizon-input")?.value, 10) || 45);
    try {
        const res = await fetchShockMonteCarlo({
            ...getModelParams(),
            shock_state: shockState,
            shock_days: shockDays,
            horizon,
            n_paths: 500,
            seed: 2026,
        });
        state.lastShock = res;
        renderShockResults(res);
    } catch (err) {
        showToast(`Shock stress error: ${err.message}`, "error");
    }
}

async function runBacktest() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-backtest-btn");
    btn.disabled = true;
    btn.textContent = "Running Walk-Forward...";
    try {
        const bt = await fetchBacktest({
            ...getModelParams(),
            strategy_type: document.getElementById("bt-strategy-type").value,
            state_weights: state.btWeights,
            train_ratio: parseFloat(document.getElementById("bt-train-ratio").value) || 0.6,
            refit_window: parseInt(document.getElementById("bt-refit-window").value, 10) || 63,
            cost_bps: parseFloat(document.getElementById("bt-cost-bps").value) || 0,
            cash_rate: (parseFloat(document.getElementById("bt-cash-rate").value) || 0) / 100,
        });
        renderBacktestResults(bt);
    } catch (err) {
        showToast(`Backtest error: ${err.message}`, "error");
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Walk-Forward Backtest";
    }
}

async function runPortfolio() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-portfolio-btn");
    const vtRaw = parseFloat(document.getElementById("port-vol-target").value);
    const volTarget = !Number.isNaN(vtRaw) && vtRaw > 0 ? vtRaw / 100 : null;
    btn.disabled = true;
    btn.textContent = "Optimizing Portfolio...";
    try {
        const res = await fetchPortfolioBacktest({
            ...getModelParams(),
            datasets: state.selectedPortAssets,
            reference_dataset: state.dataset,
            engine: document.getElementById("port-engine-select").value,
            vol_target: volTarget,
            cost_bps: parseFloat(document.getElementById("port-cost-bps").value) || 5,
        });
        state.lastPortfolio = res;
        renderPortfolioResults(res);
    } catch (err) {
        showToast(`Portfolio error: ${err.message}`, "error");
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Multi-Asset Portfolio";
    }
}

async function runRobustness() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-robustness-btn");
    btn.disabled = true;
    btn.textContent = "Auditing...";
    try {
        const res = await fetchRobustnessAudit({
            ...getModelParams(),
            strategy_type: document.getElementById("bt-strategy-type").value,
            state_weights: state.btWeights,
            train_ratio: parseFloat(document.getElementById("bt-train-ratio").value) || 0.6,
            cost_bps: parseFloat(document.getElementById("bt-cost-bps").value) || 5,
            cash_rate: (parseFloat(document.getElementById("bt-cash-rate").value) || 4) / 100,
            n_perm: 250,
        });
        state.lastRobustness = res;
        renderRobustnessResults(res);
    } catch (err) {
        showToast(`Robustness audit error: ${err.message}`, "error");
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Audit";
    }
}

async function runCrossMarket() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-crossmarket-btn");
    if (btn) btn.disabled = true;
    try {
        const [cm, macro] = await Promise.all([
            fetchCrossMarket({
                ...getModelParams(),
                datasets: state.selectedCmAssets,
                reference_dataset: state.dataset,
            }),
            fetchMacroTransitions({
                ...getModelParams(),
                macro_dataset: state.macroDataset,
            }),
        ]);
        state.lastCrossMarket = cm;
        state.lastMacro = macro;

        const bearName = cm.corr_delta?.from_regime;
        const bullName = cm.corr_delta?.to_regime;
        document.getElementById("cm-bull-label").textContent = `${bullName} (n=${cm.regime_corrs?.[bullName]?.count ?? 0}d)`;
        document.getElementById("cm-bear-label").textContent = `${bearName} (n=${cm.regime_corrs?.[bearName]?.count ?? 0}d)`;

        renderCorrelationHeatmap(document.getElementById("cm-corr-bull"), cm.assets, cm.regime_corrs?.[bullName]?.matrix, "corr");
        renderCorrelationHeatmap(document.getElementById("cm-corr-bear"), cm.assets, cm.regime_corrs?.[bearName]?.matrix, "corr");
        renderCorrelationHeatmap(document.getElementById("cm-corr-delta"), cm.assets, cm.corr_delta?.matrix, "delta");
        renderLeadLagTable(document.getElementById("cm-leadlag-table"), cm.lead_lag);

        const zVal = parseFloat(document.getElementById("cm-macro-slider").value) || 0.0;
        renderMacroTransitionMatrix(
            document.getElementById("cm-macro-matrix"),
            document.getElementById("cm-macro-readout"),
            macro,
            zVal
        );
    } catch (err) {
        showToast(`Cross-market error: ${err.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

// ---------------- Main Dashboard Refresh ----------------
async function refreshDashboard(triggerSubModels = true) {
    syncToUrl();
    setStatus("Computing chain...", "loading");
    try {
        const data = await fetchDashboard(getModelParams());
        state.dashboard = data;

        renderDatasetSelectors(data.datasets);
        const startInput = document.getElementById("start-date-input");
        const endInput = document.getElementById("end-date-input");
        if (data.metadata?.dataset_min_date) {
            startInput.min = data.metadata.dataset_min_date;
            endInput.min = data.metadata.dataset_min_date;
        }
        if (data.metadata?.dataset_max_date) {
            startInput.max = data.metadata.dataset_max_date;
            endInput.max = data.metadata.dataset_max_date;
        }
        startInput.value = state.startDate || data.metadata?.start_date || "";
        endInput.value = state.endDate || data.metadata?.latest_date || "";

        const resetBrushBtn = document.getElementById("reset-brush-btn");
        if (resetBrushBtn) resetBrushBtn.classList.toggle("hidden", !state.startDate && !state.endDate);

        const isHmmMode = ["hmm_3", "hmm_4", "t_hmm_3", "t_hmm_4"].includes(state.regimeMode);
        const thrDisabled = state.regimeMode === "volatility_4" || isHmmMode;
        const thrGroup = document.getElementById("threshold-control-group");
        const thrReadout = document.getElementById("threshold-readout");
        if (thrGroup) thrGroup.classList.toggle("disabled-group", thrDisabled);
        if (thrRotary) {
            thrRotary.setDisabled(thrDisabled);
            thrRotary.setValue(state.threshold * 100);
        }
        if (thrReadout) {
            const isTHmm = state.regimeMode.startsWith("t_hmm_");
            thrReadout.textContent = isTHmm
                ? "Student-t EM"
                : isHmmMode
                  ? "Unsupervised EM"
                  : state.regimeMode === "volatility_4"
                    ? "Median 20D Vol"
                    : `±${(state.threshold * 100).toFixed(2)}%`;
        }

        const hmmViewBtn = document.getElementById("btn-view-hmm");
        if (hmmViewBtn) {
            hmmViewBtn.classList.toggle("hidden", !isHmmMode);
            if (!isHmmMode && state.priceView === "hmm_probs") {
                state.priceView = "price";
                document.querySelectorAll("#price-view-toggle .seg-btn").forEach((b) =>
                    b.classList.toggle("active", b.getAttribute("data-view") === "price")
                );
            }
        }

        renderKpis(data);
        renderLegendAndMethodology(data);
        renderHeroStage(data);
        hydrateMarketIntelStrip("pro-intel-strip", { dataset: state.dataset });
        renderStateGraph(
            document.getElementById("state-graph-container"),
            document.getElementById("graph-inspector"),
            document.getElementById("graph-selected-badge"),
            data,
            onGraphStateSelect
        );
        renderRegimeStatsTable(document.getElementById("regime-stats-table"), data);
        renderTransitionMatrix(
            document.getElementById("matrix-heatmap-container"),
            document.getElementById("matrix-footnote"),
            data,
            state.matrixMode
        );
        renderMfptMatrix(document.getElementById("mfpt-table-container"), data);
        renderRegimeProfileChart(data);
        renderSecondOrderTable(
            document.getElementById("second-order-table"),
            document.getElementById("second-order-divergence"),
            data
        );
        renderStatisticalDiagnostics(
            document.getElementById("ck-test-table"),
            document.getElementById("model-comp-table"),
            data
        );
        renderRollingPersistenceChart(data);

        syncForecastAndShockControls(data);
        syncBacktestSliders(data);

        setStatus(`${data.metadata?.num_observations?.toLocaleString() || 0}d · ${data.metadata?.latest_date || ""}`, "ok");

        if (triggerSubModels) {
            const jobs = [runForecastAndMonteCarlo(false), runShockStress(), runBacktest(), runHsmmAndDrift()];
            if (state.activeTab === "portfolio" || state.splitView) jobs.push(runPortfolioView());
            if (state.activeTab === "crossmarket") jobs.push(runCrossMarket());
            if (state.activeTab === "volhedges") jobs.push(runVolHedgesAndPaper());
            if (state.activeTab === "backtest" && state.btSubmode === "portfolio") jobs.push(runPortfolio());
            if (state.activeTab === "backtest" && state.btSubmode === "execution") jobs.push(runExecutionSim());
            if (state.activeTab === "backtest" && state.btSubmode === "factors") jobs.push(runFactorAttribution());
            await Promise.all(jobs);
        }
    } catch (err) {
        if (err.name === "AbortError") return;
        setStatus("API Error", "error");
        showToast(err.message || "Failed to load dashboard data.", "error");
    }
}

async function runHsmmAndDrift() {
    if (!state.dashboard) return;
    try {
        const [hb, dr] = await Promise.all([
            fetchHsmmBocpd(getModelParams()),
            fetchDrift(getModelParams()),
        ]);
        state.lastHsmmBocpd = hb;
        state.lastDrift = dr;
        renderHsmmBocpd(hb);
        renderDriftPanel(dr);
    } catch (err) {
        showToast(`HSMM/Drift error: ${err.message}`, "error");
    }
}

async function runExecutionSim() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-exec-btn");
    if (btn) btn.disabled = true;
    try {
        const res = await fetchExecutionBacktest({
            ...getModelParams(),
            initial_capital: parseFloat(document.getElementById("exec-capital")?.value) || 100000,
            tax_lot_method: document.getElementById("exec-tax-method")?.value || "fifo",
            base_spread_bps: parseFloat(document.getElementById("exec-spread")?.value) || 2,
            stress_spread_mult: parseFloat(document.getElementById("exec-stress-mult")?.value) || 3,
            state_weights: state.btWeights,
        });
        state.lastExec = res;
        renderExecutionAndTax(res);
    } catch (err) {
        showToast(`Execution sim error: ${err.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function runFactorAttribution() {
    if (!state.dashboard) return;
    try {
        const res = await fetchFactors({ ...getModelParams(), state_weights: state.btWeights });
        state.lastFactors = res;
        renderFactorAttribution(res);
    } catch (err) {
        showToast(`Factor attribution error: ${err.message}`, "error");
    }
}

async function refreshPaperAndLineage() {
    try {
        const [paperRes, linRes, plugRes] = await Promise.all([
            fetchPaperPortfolios(),
            fetchLineage(),
            fetchPlugins(),
        ]);
        renderPaperDesk(
            paperRes.portfolios || [],
            async (pid) => {
                const res = await rebalancePaperPortfolio({ portfolio_id: pid });
                showToast(
                    res.halted ? res.reason : res.idempotent_skip ? res.reason : `Paper fill: ${res.side} ${res.shares} @ ${res.fill_price}`,
                    res.halted ? "error" : "success"
                );
                await refreshPaperAndLineage();
            },
            async (pid) => {
                await resetPaperPortfolio({ portfolio_id: pid });
                showToast("Circuit breaker reset to ACTIVE.", "info");
                await refreshPaperAndLineage();
            }
        );
        renderLineageList(linRes.manifests || [], plugRes.plugins || {}, async (mid) => {
            const rep = await replayLineage(mid);
            showToast(
                rep.verified_exact
                    ? `Bit-exact replay VERIFIED (max Δ = ${rep.max_abs_diff.toExponential(1)})`
                    : `Replay mismatch: ${rep.max_abs_diff}`,
                rep.verified_exact ? "success" : "error"
            );
        });
    } catch (err) {
        showToast(`Paper/Lineage error: ${err.message}`, "error");
    }
}

async function runVolHedgesAndPaper() {
    if (!state.dashboard) return;
    const btn = document.getElementById("run-options-btn");
    if (btn) btn.disabled = true;
    try {
        const [surf, hedge] = await Promise.all([
            fetchVolSurface(getModelParams()),
            fetchOptionsHedge({
                ...getModelParams(),
                hedge_type: document.getElementById("opt-hedge-type")?.value || "protective_put",
                otm_pct: (parseFloat(document.getElementById("opt-otm-pct")?.value) || 5) / 100,
                trigger_prob: (parseFloat(document.getElementById("opt-trigger")?.value) || 35) / 100,
            }),
        ]);
        state.lastVolSurface = surf;
        state.lastHedge = hedge;
        renderVolAndHedges(surf, hedge);
        await refreshPaperAndLineage();
    } catch (err) {
        showToast(`Options lab error: ${err.message}`, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

function getPortfolioViewCallbacks() {
    return {
        onEdit: (holding) => {
            const symIn = document.getElementById("pv-pos-symbol");
            const shIn = document.getElementById("pv-pos-shares");
            const costIn = document.getElementById("pv-pos-cost");
            const clsSel = document.getElementById("pv-pos-class");
            if (symIn) symIn.value = holding.dataset_id;
            if (shIn) {
                shIn.value = holding.shares;
                shIn.focus();
            }
            if (costIn) costIn.value = holding.avg_cost;
            if (clsSel) {
                clsSel.value = Array.from(clsSel.options).some((o) => o.value === holding.asset_class)
                    ? holding.asset_class
                    : "";
            }
            showToast(`Editing ${holding.name} — adjust shares/cost and click Add / Update Holding.`, "info");
        },
        onRemove: async (datasetId, creditCash = true) => {
            try {
                const res = await removePortfolioPosition({
                    ...getModelParams(),
                    portfolio_id: state.activePortfolioId,
                    dataset_id: datasetId,
                    target_engine: state.pvTargetEngine,
                    credit_cash: creditCash,
                });
                state.lastPortfolioView = res;
                state.activePortfolioId = res.portfolio?.id ?? state.activePortfolioId;
                renderFullPortfolioView(
                    res,
                    { equityView: state.pvEquityView, allocView: state.pvAllocView },
                    getPortfolioViewCallbacks()
                );
                await refreshPortfolioAccounting();
                showToast(
                    creditCash
                        ? `Sold ${datasetId.toUpperCase()} and credited proceeds to cash.`
                        : `Deleted ${datasetId.toUpperCase()} from portfolio.`,
                    "success"
                );
            } catch (err) {
                showToast(`Remove position failed: ${err.message}`, "error");
            }
        },
    };
}

async function refreshPortfolioAccounting() {
    try {
        const rep = await fetchPortfolioAccounting({
            ...getModelParams(),
            portfolio_id: state.activePortfolioId || "",
            target_engine: state.pvTargetEngine || "",
        });
        renderPortfolioAccounting(rep, async (txId) => {
            try {
                const updated = await deletePortfolioTransaction({
                    ...getModelParams(),
                    portfolio_id: state.activePortfolioId || "",
                    transaction_id: txId,
                });
                renderPortfolioAccounting(updated, null);
                await refreshPortfolioAccounting();
                showToast("Removed cash-flow transaction and recomputed XIRR.", "info");
            } catch (err) {
                showToast(`Delete transaction failed: ${err.message}`, "error");
            }
        });
    } catch (err) {
        showToast(`Accounting X-Ray error: ${err.message}`, "error");
    }
}

async function runPortfolioView() {
    try {
        const res = await fetchPortfolioOverview({
            ...getModelParams(),
            portfolio_id: state.activePortfolioId || "",
            target_engine: state.pvTargetEngine || "",
        });
        state.lastPortfolioView = res;
        state.activePortfolioId = res.portfolio?.id ?? state.activePortfolioId;
        renderFullPortfolioView(
            res,
            { equityView: state.pvEquityView, allocView: state.pvAllocView },
            getPortfolioViewCallbacks()
        );
        await refreshPortfolioAccounting();
    } catch (err) {
        showToast(`Portfolio view error: ${err.message}`, "error");
    }
}

function setSplitView(enabled) {
    state.splitView = Boolean(enabled);
    const ws = document.getElementById("pro-workspace");
    const pfPanel = document.getElementById("panel-portfolio");
    const dockBtn = document.getElementById("dock-split-btn");
    const railBtn = document.getElementById("rail-split-btn");

    if (state.splitView && state.activeTab === "portfolio") {
        switchTab("overview", false);
    }

    ws?.classList.toggle("split-active", state.splitView);
    pfPanel?.classList.toggle("split-pinned", state.splitView);
    dockBtn?.classList.toggle("active", state.splitView);
    railBtn?.classList.toggle("is-on", state.splitView);
    document.getElementById("split-ratio-group")?.classList.toggle("hidden", !state.splitView);

    if (state.splitView && state.dashboard && !state.lastPortfolioView) {
        runPortfolioView();
    }
    if (state.dashboard && state.activeTab === "overview") {
        window.requestAnimationFrame(() => renderHeroStage(state.dashboard));
    }
}

function switchTab(tabName, shouldSync = true) {
    if (state.splitView && tabName === "portfolio") {
        setSplitView(false);
    }
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
        const active = btn.getAttribute("data-tab") === tabName;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `panel-${tabName}`);
    });
    if (shouldSync) {
        playSwitchClick();
        syncToUrl();
    }
    if (tabName === "overview" && state.dashboard) {
        window.requestAnimationFrame(() => renderHeroStage(state.dashboard));
    }
    if (tabName === "portfolio" && state.dashboard) {
        runPortfolioView();
    }
    if (tabName === "crossmarket" && !state.lastCrossMarket && state.dashboard) {
        runCrossMarket();
    }
    if (tabName === "volhedges" && !state.lastHedge && state.dashboard) {
        runVolHedgesAndPaper();
    }
}

function switchBtSubmode(submode) {
    state.btSubmode = submode;
    document.querySelectorAll("#bt-submode-toggle .seg-btn").forEach((b) =>
        b.classList.toggle("active", b.getAttribute("data-btmode") === submode)
    );
    document.querySelectorAll(".bt-subpanel").forEach((p) =>
        p.classList.toggle("active", p.id === `bt-panel-${submode}`)
    );
    if (submode === "portfolio" && !state.lastPortfolio && state.dashboard) runPortfolio();
    if (submode === "robustness" && !state.lastRobustness && state.dashboard) runRobustness();
    if (submode === "execution" && !state.lastExec && state.dashboard) runExecutionSim();
    if (submode === "factors" && !state.lastFactors && state.dashboard) runFactorAttribution();
}

// ---------------- Phase 4: Direct Chart Brushing ----------------
function wirePriceChartBrushing() {
    const wrap = document.getElementById("price-brush-wrap");
    const box = document.getElementById("brush-selection-box");
    const resetBtn = document.getElementById("reset-brush-btn");
    if (!wrap || !box) return;

    let dragging = false;
    let startX = 0;

    wrap.addEventListener("mousedown", (e) => {
        if (e.button !== 0 || !state.dashboard?.history?.dates?.length) return;
        const rect = wrap.getBoundingClientRect();
        dragging = true;
        startX = e.clientX - rect.left;
        box.style.left = `${startX}px`;
        box.style.width = "0px";
        box.classList.remove("hidden");
    });

    window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const rect = wrap.getBoundingClientRect();
        const curX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        const left = Math.min(startX, curX);
        const width = Math.abs(curX - startX);
        box.style.left = `${left}px`;
        box.style.width = `${width}px`;
    });

    window.addEventListener("mouseup", (e) => {
        if (!dragging) return;
        dragging = false;
        box.classList.add("hidden");
        const rect = wrap.getBoundingClientRect();
        const endX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        if (Math.abs(endX - startX) < 18) return;

        const chart = getPriceChartInstance();
        const dates = state.dashboard?.history?.dates || [];
        if (!chart || !dates.length) return;

        const xScale = chart.scales.x;
        const pxMin = Math.min(startX, endX);
        const pxMax = Math.max(startX, endX);
        const idxA = Math.max(0, Math.min(dates.length - 1, Math.round(xScale.getValueForPixel(pxMin))));
        const idxB = Math.max(0, Math.min(dates.length - 1, Math.round(xScale.getValueForPixel(pxMax))));
        if (idxB - idxA < 8) {
            showToast("Brush a wider range (at least ~25 trading days).", "info");
            return;
        }

        state.era = "";
        document.querySelectorAll(".era-pill").forEach((p) => p.classList.remove("active"));
        state.startDate = dates[idxA];
        state.endDate = dates[idxB];
        showToast(`Brushed window: ${state.startDate} → ${state.endDate}`, "success");
        refreshDashboard(true);
    });

    if (resetBtn) {
        resetBtn.addEventListener("click", () => {
            state.era = "all";
            state.startDate = "";
            state.endDate = "";
            document.querySelectorAll(".era-pill").forEach((p) => p.classList.toggle("active", p.dataset.era === "all"));
            refreshDashboard(true);
        });
    }
}

// ---------------- Modals: Upload, Runs & Alerts, Ctrl+K Command Palette ----------------
function wireUploadModal() {
    const modal = document.getElementById("upload-modal");
    const dropzone = document.getElementById("csv-dropzone");
    const fileInput = document.getElementById("csv-file-input");
    const statusBox = document.getElementById("upload-file-status");
    const nameInput = document.getElementById("upload-display-name");
    const confirmBtn = document.getElementById("confirm-upload-btn");

    const openModal = () => modal.classList.remove("hidden");
    const closeModal = () => {
        modal.classList.add("hidden");
        state.pendingUpload = null;
        fileInput.value = "";
        nameInput.value = "";
        statusBox.classList.add("hidden");
        confirmBtn.disabled = true;
    };

    const readFile = (file) => {
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
            state.pendingUpload = { filename: file.name, csvText: String(reader.result || "") };
            statusBox.textContent = `Ready: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            statusBox.classList.remove("hidden");
            if (!nameInput.value) nameInput.value = file.name.replace(/\.csv$/i, "").replace(/[_-]+/g, " ").toUpperCase();
            confirmBtn.disabled = false;
        };
        reader.readAsText(file);
    };

    document.getElementById("open-upload-btn").addEventListener("click", openModal);
    document.getElementById("close-upload-modal").addEventListener("click", closeModal);
    document.getElementById("cancel-upload-btn").addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => { if (e.target === modal) closeModal(); });

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => readFile(e.target.files?.[0]));
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag-over"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => { e.preventDefault(); dropzone.classList.remove("drag-over"); readFile(e.dataTransfer?.files?.[0]); });

    confirmBtn.addEventListener("click", async () => {
        if (!state.pendingUpload) return;
        confirmBtn.disabled = true;
        confirmBtn.textContent = "Analyzing...";
        try {
            const res = await uploadCsvDataset(state.pendingUpload.filename, state.pendingUpload.csvText, nameInput.value.trim());
            state.dataset = res.dataset.id;
            state.era = "all";
            state.startDate = "";
            state.endDate = "";
            closeModal();
            showToast(`Loaded & persisted ${res.dataset.name} (${res.dataset.rows.toLocaleString()}d).`, "success");
            await refreshDashboard(true);
        } catch (err) {
            showToast(err.message || "CSV upload failed.", "error");
            confirmBtn.disabled = false;
        } finally {
            confirmBtn.textContent = "Analyze Series";
        }
    });

    return { openUpload: openModal };
}

function wireRunsAndAlertsModal() {
    const modal = document.getElementById("runs-modal");
    const expList = document.getElementById("experiments-list");
    const rulesList = document.getElementById("alerts-rules-list");
    const eventsList = document.getElementById("alerts-events-list");

    const loadRecords = async () => {
        try {
            const [expRes, alertRes] = await Promise.all([fetchExperiments(), fetchAlerts()]);
            renderExperiments(expRes.experiments || []);
            renderAlerts(alertRes.rules || [], alertRes.events || []);
        } catch (err) {
            showToast(`Failed loading saved runs: ${err.message}`, "error");
        }
    };

    const renderExperiments = (items) => {
        if (!items.length) {
            expList.innerHTML = `<div class="muted-sm">No saved experiments yet. Save your active configuration above.</div>`;
            return;
        }
        expList.innerHTML = items
            .map(
                (ex) => `<div class="record-item">
                    <div>
                        <strong>${ex.name}</strong>
                        <div class="mono muted-sm">${ex.params.dataset || "sp500"} · ${ex.params.regime_mode || "returns_3"} · Sharpe ${ex.metrics.sharpe ?? "--"}</div>
                    </div>
                    <div class="inline-form-tight">
                        <button type="button" class="btn btn-secondary btn-xs" data-load-exp="${ex.id}">Load</button>
                        <button type="button" class="btn btn-ghost btn-xs" data-del-exp="${ex.id}">Delete</button>
                    </div>
                </div>`
            )
            .join("");

        expList.querySelectorAll("[data-load-exp]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const ex = items.find((i) => String(i.id) === btn.getAttribute("data-load-exp"));
                if (!ex) return;
                state.dataset = ex.params.dataset || "sp500";
                state.regimeMode = ex.params.regime_mode || "returns_3";
                state.threshold = ex.params.threshold || 0.005;
                state.startDate = ex.params.start_date || "";
                state.endDate = ex.params.end_date || "";
                document.querySelectorAll("#regime-mode-group .seg-btn").forEach((b) =>
                    b.classList.toggle("active", b.getAttribute("data-mode") === state.regimeMode)
                );
                modal.classList.add("hidden");
                showToast(`Loaded experiment: ${ex.name}`, "success");
                refreshDashboard(true);
            });
        });

        expList.querySelectorAll("[data-del-exp]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                await deleteExperiment(btn.getAttribute("data-del-exp"));
                await loadRecords();
            });
        });
    };

    const renderAlerts = (rules, events) => {
        rulesList.innerHTML = rules.length
            ? rules
                  .map(
                      (r) => `<div class="record-item">
                          <div><strong>${r.name}</strong> <span class="mono muted-sm">(${r.dataset_id} · ${r.regime_mode} · ${r.condition_type} ${r.threshold_value})</span></div>
                          <button type="button" class="btn btn-ghost btn-xs" data-del-rule="${r.id}">Remove</button>
                      </div>`
                  )
                  .join("")
            : `<div class="muted-sm">No alert rules configured.</div>`;

        rulesList.querySelectorAll("[data-del-rule]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                await deleteAlertRule(btn.getAttribute("data-del-rule"));
                await loadRecords();
            });
        });

        eventsList.innerHTML = events.length
            ? events
                  .map(
                      (e) => `<div class="record-item">
                          <div><span class="mono neu">[${e.eval_date}]</span> ${e.message}</div>
                      </div>`
                  )
                  .join("")
            : `<div class="muted-sm">No alert events triggered yet.</div>`;
    };

    const openRuns = async () => {
        modal.classList.remove("hidden");
        await loadRecords();
    };

    const doSaveCurrentRun = async (customName = "") => {
        const name = customName || document.getElementById("exp-name-input").value.trim() || `${state.dataset.toUpperCase()} ${state.regimeMode}`;
        const metrics = {
            cagr: state.dashboard?.stats?.cagr,
            sharpe: state.lastBacktest?.metrics?.strategy?.sharpe ?? state.dashboard?.stats?.sharpe_ratio,
            max_dd: state.lastBacktest?.metrics?.strategy?.max_drawdown ?? state.dashboard?.stats?.max_drawdown,
        };
        const res = await saveExperiment({ name, params: getModelParams(), metrics });
        renderExperiments(res.experiments || []);
        document.getElementById("exp-name-input").value = "";
        showToast(`Saved "${name}" to SQLite.`, "success");
    };

    document.getElementById("open-runs-btn").addEventListener("click", openRuns);
    document.getElementById("close-runs-modal").addEventListener("click", () => modal.classList.add("hidden"));
    modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });
    document.getElementById("save-exp-btn").addEventListener("click", () => doSaveCurrentRun());
    document.getElementById("quick-save-run-btn").addEventListener("click", () => doSaveCurrentRun());

    document.getElementById("alert-rule-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
            await createAlertRule({
                name: document.getElementById("alert-name-input").value.trim() || `${state.dataset} alert`,
                dataset_id: state.dataset,
                regime_mode: state.regimeMode,
                condition_type: document.getElementById("alert-cond-select").value,
                threshold_value: parseFloat(document.getElementById("alert-thr-input").value) || 1,
            });
            document.getElementById("alert-name-input").value = "";
            showToast("Alert rule saved to SQLite.", "success");
            await loadRecords();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("eval-alerts-btn").addEventListener("click", async () => {
        const res = await evaluateAlerts();
        showToast(`Evaluated ${res.evaluated} rule(s); ${res.newly_triggered.length} new trigger(s).`, "info");
        await loadRecords();
    });

    return { openRuns };
}

function wireCommandPalette(actions) {
    const modal = document.getElementById("cmd-modal");
    const input = document.getElementById("cmd-search-input");
    const list = document.getElementById("cmd-results-list");
    let filtered = [];
    let activeIdx = 0;

    const commands = [
        { label: "Tab: Overview & Regimes", hint: "1", run: () => switchTab("overview") },
        { label: "Tab: Live Portfolio View (Holdings, Risk & Rebalance)", hint: "2", run: () => switchTab("portfolio") },
        { label: "Tab: Matrix & Chain Theory", hint: "3", run: () => switchTab("matrix") },
        { label: "Tab: Forecast & Stress", hint: "4", run: () => switchTab("forecast") },
        { label: "Tab: Backtest Lab", hint: "5", run: () => switchTab("backtest") },
        { label: "Tab: Cross-Market Intelligence", hint: "6", run: () => switchTab("crossmarket") },
        { label: "Tab: Vol Surface, Hedges & Paper Desk", hint: "7", run: () => switchTab("volhedges") },
        { label: "Model: 3-State Returns", hint: "Discrete", run: () => selectRegimeMode("returns_3") },
        { label: "Model: 5-State Returns", hint: "Discrete", run: () => selectRegimeMode("returns_5") },
        { label: "Model: 4-State Vol × Trend", hint: "Volatility", run: () => selectRegimeMode("volatility_4") },
        { label: "Model: Gaussian HMM-3 (EM + Viterbi)", hint: "Latent", run: () => selectRegimeMode("hmm_3") },
        { label: "Model: Gaussian HMM-4 (EM + Viterbi)", hint: "Latent", run: () => selectRegimeMode("hmm_4") },
        { label: "Model: Student-t HMM-3 (Heavy-Tail EM)", hint: "v4.0", run: () => selectRegimeMode("t_hmm_3") },
        { label: "Model: Student-t HMM-4 (Heavy-Tail EM)", hint: "v4.0", run: () => selectRegimeMode("t_hmm_4") },
        { label: "Open Grounded AI Quant Copilot", hint: "Ctrl+J", run: () => actions.openCopilot() },
        { label: "Switch to Simplified Guided Investor View", hint: "/simple", run: () => { window.location.href = "/simple"; } },
        { label: "Lookup / Fetch Live Ticker (NVDA, AAPL, BTC...)", hint: "/", run: () => actions.openTickerLookup() },
        { label: "Toggle Dark / Light Theme", hint: "Theme", run: () => applyTheme(document.body.classList.contains("theme-light") ? "dark" : "light") },
        { label: "Open Saved Runs & Alerts (SQLite)", hint: "Modal", run: () => actions.openRuns() },
        { label: "Upload Custom CSV Dataset", hint: "U", run: () => actions.openUpload() },
        { label: "Export Markdown Research Memo (.md)", hint: "Report", run: () => actions.exportMemo() },
        { label: "Export Full JSON Snapshot", hint: "JSON", run: () => actions.exportJson() },
    ];

    const renderList = () => {
        const q = input.value.trim().toLowerCase();
        filtered = commands.filter((c) => c.label.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q));
        activeIdx = Math.min(activeIdx, Math.max(0, filtered.length - 1));
        list.innerHTML = filtered
            .map(
                (c, i) =>
                    `<button type="button" class="cmd-item ${i === activeIdx ? "selected" : ""}" data-cmd-idx="${i}"><span>${c.label}</span><span class="mono muted-sm">${c.hint}</span></button>`
            )
            .join("");
        list.querySelectorAll(".cmd-item").forEach((btn) => {
            btn.addEventListener("click", () => execute(Number(btn.getAttribute("data-cmd-idx"))));
        });
    };

    const close = () => modal.classList.add("hidden");
    const open = () => {
        modal.classList.remove("hidden");
        input.value = "";
        activeIdx = 0;
        renderList();
        input.focus();
    };
    const execute = (idx) => {
        const cmd = filtered[idx];
        close();
        if (cmd) cmd.run();
    };

    document.getElementById("open-cmd-btn").addEventListener("click", open);
    modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
    input.addEventListener("input", () => { activeIdx = 0; renderList(); });
    input.addEventListener("keydown", (e) => {
        if (e.key === "Escape") close();
        else if (e.key === "ArrowDown") { e.preventDefault(); activeIdx = (activeIdx + 1) % Math.max(1, filtered.length); renderList(); }
        else if (e.key === "ArrowUp") { e.preventDefault(); activeIdx = (activeIdx - 1 + filtered.length) % Math.max(1, filtered.length); renderList(); }
        else if (e.key === "Enter") { e.preventDefault(); execute(activeIdx); }
    });

    return { openCmd: open };
}

function selectRegimeMode(mode) {
    if (mode === state.regimeMode) return;
    state.regimeMode = mode;
    state.btWeights = {};
    state.lastCrossMarket = null;
    state.lastPortfolio = null;
    state.lastRobustness = null;
    state.lastHedge = null;
    state.lastExec = null;
    state.lastFactors = null;
    document.querySelectorAll("#regime-mode-group .seg-btn").forEach((b) =>
        b.classList.toggle("active", b.getAttribute("data-mode") === mode)
    );
    refreshDashboard(true);
}

function wireEvents() {
    document.getElementById("dataset-select").addEventListener("change", (e) => {
        state.dataset = e.target.value;
        state.era = "all";
        state.startDate = "";
        state.endDate = "";
        state.lastCrossMarket = null;
        document.querySelectorAll(".era-pill").forEach((p) => p.classList.toggle("active", p.dataset.era === "all"));
        refreshDashboard(true);
    });

    // Effortless Live Ticker Lookup & Autocomplete (Yahoo Finance + Curated Catalog)
    const tickerWrap = document.getElementById("ticker-search-wrap");
    const tickerInput = document.getElementById("ticker-fetch-input");
    const tickerBtn = document.getElementById("ticker-fetch-btn");
    const tickerDrop = document.getElementById("ticker-search-dropdown");
    const tickerResBox = document.getElementById("ticker-search-results");
    let tickerItems = [];
    let tickerActiveIdx = 0;
    let tickerSearchTimer = null;
    let tickerQuerySeq = 0;

    const closeTickerDropdown = () => tickerDrop?.classList.add("hidden");

    const renderTickerResults = () => {
        if (!tickerResBox) return;
        if (!tickerItems.length) {
            tickerResBox.innerHTML = `<div class="muted-sm" style="padding:10px 12px">Type any symbol (NVDA, SPY, BTC-USD) or company name...</div>`;
            return;
        }
        tickerResBox.innerHTML = tickerItems
            .map((it, idx) => {
                const actionLabel = it.loaded ? "Loaded ↵" : "Fetch ↵";
                const actionCls = it.loaded ? "ticker-res-action loaded" : "ticker-res-action";
                return `<button type="button" class="ticker-result-item ${idx === tickerActiveIdx ? "active" : ""}" data-tidx="${idx}" role="option">
                    <div class="ticker-res-left">
                        <div class="ticker-res-top">
                            <span class="ticker-res-sym">${it.symbol}</span>
                            <span class="ticker-res-type">${it.type || "TICKER"}</span>
                        </div>
                        <div class="ticker-res-name">${it.name || it.symbol}</div>
                    </div>
                    <div class="ticker-res-right">
                        <span class="${actionCls}">${actionLabel}</span>
                        <span class="mono muted-sm" style="font-size:9.5px">${it.exchange || ""}</span>
                    </div>
                </button>`;
            })
            .join("");

        tickerResBox.querySelectorAll(".ticker-result-item").forEach((el) => {
            el.addEventListener("mousedown", (ev) => {
                ev.preventDefault();
                const idx = Number(el.getAttribute("data-tidx"));
                const chosen = tickerItems[idx];
                if (chosen) executeTickerFetch(chosen.symbol);
            });
        });
    };

    const runTickerSearch = async (q = "") => {
        const seq = ++tickerQuerySeq;
        try {
            const res = await searchTickers(q, 10);
            if (seq !== tickerQuerySeq) return;
            tickerItems = res.results || [];
            tickerActiveIdx = 0;
            renderTickerResults();
            tickerDrop?.classList.remove("hidden");
        } catch {
            // Keep silent on transient search issues
        }
    };

    const openTickerLookup = () => {
        if (!tickerInput) return;
        tickerInput.focus();
        tickerInput.select();
        runTickerSearch(tickerInput.value.trim());
    };

    const executeTickerFetch = async (rawSymbol) => {
        const symbol = (rawSymbol || tickerInput?.value || "").trim();
        if (!symbol) return;
        closeTickerDropdown();
        if (tickerBtn) {
            tickerBtn.disabled = true;
            tickerBtn.textContent = "...";
        }
        try {
            const res = await fetchLiveTicker(symbol, "auto", false);
            if (tickerInput) tickerInput.value = "";
            const ds = res.dataset;
            showToast(
                `Loaded ${ds.name} (${ds.rows.toLocaleString()}d · last ${fmtNum(ds.latest_close, 2)}${ds.from_cache ? ", cached" : ""}).`,
                "success"
            );
            if (state.activeTab === "portfolio") {
                renderDatasetSelectors(res.datasets || []);
                const pvSel = document.getElementById("pv-pos-dataset");
                const pvCost = document.getElementById("pv-pos-cost");
                const pvShares = document.getElementById("pv-pos-shares");
                if (pvSel) pvSel.value = ds.id;
                if (pvCost) pvCost.placeholder = `${fmtNum(ds.latest_close, 2)} (latest)`;
                if (pvShares) pvShares.focus();
            } else {
                state.dataset = ds.id;
                state.era = "all";
                state.startDate = "";
                state.endDate = "";
                await refreshDashboard(true);
            }
        } catch (err) {
            showToast(err.message || "Live fetch failed for symbol.", "error");
        } finally {
            if (tickerBtn) {
                tickerBtn.disabled = false;
                tickerBtn.textContent = "Fetch";
            }
        }
    };

    document.getElementById("ticker-fetch-form")?.addEventListener("submit", (e) => {
        e.preventDefault();
        const raw = (tickerInput?.value || "").trim();
        if (!raw) {
            openTickerLookup();
            return;
        }
        const activeItem = tickerDrop && !tickerDrop.classList.contains("hidden") ? tickerItems[tickerActiveIdx] : null;
        const targetSym =
            activeItem && (raw.includes(" ") || raw.toLowerCase() === activeItem.symbol.toLowerCase() || activeItem.name.toLowerCase().includes(raw.toLowerCase()))
                ? activeItem.symbol
                : raw;
        executeTickerFetch(targetSym);
    });

    tickerInput?.addEventListener("focus", () => runTickerSearch(tickerInput.value.trim()));
    tickerInput?.addEventListener("input", () => {
        window.clearTimeout(tickerSearchTimer);
        tickerSearchTimer = window.setTimeout(() => runTickerSearch(tickerInput.value.trim()), 150);
    });
    tickerInput?.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeTickerDropdown();
            tickerInput.blur();
        } else if (e.key === "ArrowDown" && tickerItems.length) {
            e.preventDefault();
            tickerActiveIdx = (tickerActiveIdx + 1) % tickerItems.length;
            renderTickerResults();
        } else if (e.key === "ArrowUp" && tickerItems.length) {
            e.preventDefault();
            tickerActiveIdx = (tickerActiveIdx - 1 + tickerItems.length) % tickerItems.length;
            renderTickerResults();
        }
    });

    document.querySelectorAll("#ticker-quick-bar [data-quick-sym]").forEach((chip) => {
        chip.addEventListener("mousedown", (ev) => {
            ev.preventDefault();
            executeTickerFetch(chip.getAttribute("data-quick-sym"));
        });
    });

    document.addEventListener("click", (e) => {
        if (tickerWrap && !tickerWrap.contains(e.target)) {
            closeTickerDropdown();
        }
    });

    document.getElementById("pv-lookup-ticker-btn")?.addEventListener("click", () => {
        window.scrollTo({ top: 0, behavior: "smooth" });
        openTickerLookup();
    });

    // Phase 11 & 12: Live Market Pulse Tape, Account Auth Modal & Brokerage CSV Import
    const refreshProPulseTape = async () => {
        const tape = document.getElementById("pro-pulse-tape");
        if (!tape) return;
        try {
            const res = await fetchWatchlist();
            const items = res.watchlist || [];
            tape.innerHTML = items
                .map((it) => {
                    const cls = (it.day_change_pct ?? 0) >= 0 ? "pos" : "neg";
                    return `<button type="button" class="tape-pill" data-pt-sym="${it.symbol}" data-pt-ds="${it.dataset_id || ""}">
                        <span class="mono tape-sym">${it.symbol}</span>
                        <span class="mono tape-px">${it.price > 0 ? fmtNum(it.price, 2) : "--"}</span>
                        <span class="mono ${cls}">${fmtPct(it.day_change_pct, 2, true)}</span>
                    </button>`;
                })
                .join("");
            tape.querySelectorAll(".tape-pill").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const dsId = btn.getAttribute("data-pt-ds");
                    const sym = btn.getAttribute("data-pt-sym");
                    if (dsId) {
                        state.dataset = dsId;
                        state.era = "all";
                        state.startDate = "";
                        state.endDate = "";
                        refreshDashboard(true);
                    } else if (sym) {
                        executeTickerFetch(sym);
                    }
                });
            });
            // Subscribe to live SSE quote ticks for all watchlist symbols
            startLiveQuoteStream({
                tapeContainerId: "pro-pulse-tape",
                symbolAttr: "data-pt-sym",
                symbols: items.map((it) => it.symbol),
                interval: 15,
            });
        } catch {
            // Keep non-blocking
        }
    };

    const proAuthModal = document.getElementById("pro-auth-modal");
    const openAccountBtn = document.getElementById("open-account-btn");
    let proAuthMode = "login";

    const syncProAuthUi = async () => {
        try {
            const me = await fetchAuthMe();
            const u = me.user || null;
            if (u) {
                if (openAccountBtn) openAccountBtn.textContent = u.display_name;
                document.getElementById("pro-auth-signed-in")?.classList.remove("hidden");
                document.getElementById("pro-auth-form")?.classList.add("hidden");
                document.getElementById("pro-auth-name").textContent = u.display_name;
                document.getElementById("pro-auth-email").textContent = u.email;
                document.getElementById("pro-auth-ws").textContent = u.workspace_id;
            } else {
                if (openAccountBtn) openAccountBtn.textContent = "Account";
                document.getElementById("pro-auth-signed-in")?.classList.add("hidden");
                document.getElementById("pro-auth-form")?.classList.remove("hidden");
            }
        } catch {
            // ignore
        }
    };

    openAccountBtn?.addEventListener("click", () => proAuthModal?.classList.remove("hidden"));
    document.getElementById("close-pro-auth")?.addEventListener("click", () => proAuthModal?.classList.add("hidden"));
    proAuthModal?.addEventListener("click", (e) => { if (e.target === proAuthModal) proAuthModal.classList.add("hidden"); });

    document.querySelectorAll("#pro-auth-tabs .seg-btn").forEach((b) => {
        b.addEventListener("click", () => {
            proAuthMode = b.getAttribute("data-pamode");
            document.querySelectorAll("#pro-auth-tabs .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
            document.getElementById("pro-auth-name-field")?.classList.toggle("hidden", proAuthMode !== "register");
            const sub = document.getElementById("pro-auth-submit");
            if (sub) sub.textContent = proAuthMode === "register" ? "Create Private Account" : "Sign In";
        });
    });

    document.getElementById("pro-auth-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const email = document.getElementById("pro-auth-email-in").value.trim();
        const password = document.getElementById("pro-auth-pass-in").value;
        const display_name = document.getElementById("pro-auth-name-in").value.trim();
        try {
            if (proAuthMode === "register") {
                await registerUser({ email, password, display_name });
                showToast("Private account created! Portfolios & watchlist isolated.", "success");
            } else {
                await loginUser({ email, password });
                showToast("Signed in to your private workspace.", "success");
            }
            proAuthModal?.classList.add("hidden");
            state.activePortfolioId = null;
            await syncProAuthUi();
            await refreshProPulseTape();
            if (state.activeTab === "portfolio") await runPortfolioView();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("pro-auth-logout-btn")?.addEventListener("click", async () => {
        await logoutUser();
        proAuthModal?.classList.add("hidden");
        state.activePortfolioId = null;
        showToast("Signed out — switched to default workspace.", "info");
        await syncProAuthUi();
        await refreshProPulseTape();
        if (state.activeTab === "portfolio") await runPortfolioView();
    });

    const proBrokerModal = document.getElementById("pro-broker-modal");
    document.getElementById("pv-import-broker-btn")?.addEventListener("click", () => proBrokerModal?.classList.remove("hidden"));
    document.getElementById("close-pro-broker")?.addEventListener("click", () => proBrokerModal?.classList.add("hidden"));
    document.getElementById("cancel-pro-broker")?.addEventListener("click", () => proBrokerModal?.classList.add("hidden"));
    document.getElementById("confirm-pro-broker")?.addEventListener("click", async () => {
        const txt = document.getElementById("pro-broker-csv")?.value.trim();
        if (!txt) return;
        try {
            const res = await importPortfolioCsv({
                ...getModelParams(),
                portfolio_id: state.activePortfolioId,
                csv_text: txt,
                target_engine: state.pvTargetEngine,
            });
            proBrokerModal?.classList.add("hidden");
            document.getElementById("pro-broker-csv").value = "";
            state.lastPortfolioView = res;
            renderFullPortfolioView(
                res,
                { equityView: state.pvEquityView, allocView: state.pvAllocView },
                getPortfolioViewCallbacks()
            );
            showToast(`Imported ${res.imported_count} positions (${res.imported_symbols.join(", ")}).`, "success");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    syncProAuthUi();
    refreshProPulseTape();
    hydrateFredMacroStrip("pro-fred-strip");

    // Direction 1 & 4: Tools Popover, Living Regime Aura Toggle, Live Data Refresh & Specular Hover
    const toolsWrap = document.getElementById("tools-menu-wrap");
    const toolsPop = document.getElementById("tools-popover");
    document.getElementById("open-tools-btn")?.addEventListener("click", (e) => {
        e.stopPropagation();
        toolsPop?.classList.toggle("hidden");
    });
    toolsPop?.addEventListener("click", () => toolsPop.classList.add("hidden"));
    document.addEventListener("click", (e) => {
        if (toolsWrap && !toolsWrap.contains(e.target)) toolsPop?.classList.add("hidden");
    });

    // Track Alpha v10.0: WebGL Fluid Market-Weather Shader, Rotary Encoder, SFX, Dates Popover & Split-View
    proShader = new RegimeFluidShader("pro-regime-shader");

    const auraBtn = document.getElementById("aura-toggle-btn");
    const applyAura = (enabled) => {
        document.body.classList.toggle("regime-aura", enabled);
        auraBtn?.classList.toggle("active", enabled);
        proShader?.setEnabled(enabled);
        localStorage.setItem("regime_aura", enabled ? "on" : "off");
    };
    applyAura(localStorage.getItem("regime_aura") !== "off");
    auraBtn?.addEventListener("click", () => {
        playSwitchClick();
        applyAura(!document.body.classList.contains("regime-aura"));
    });

    const syncSfxButtons = () => {
        const on = isSfxEnabled();
        document.getElementById("sfx-toggle-btn")?.classList.toggle("active", on);
        document.getElementById("rail-sfx-btn")?.classList.toggle("is-on", on);
    };
    const toggleSfx = () => {
        const next = setSfxEnabled(!isSfxEnabled());
        syncSfxButtons();
        showToast(next ? "Tactile encoder click SFX enabled." : "Tactile encoder click SFX muted.", "info", 1800);
    };
    syncSfxButtons();
    document.getElementById("sfx-toggle-btn")?.addEventListener("click", toggleSfx);
    document.getElementById("rail-sfx-btn")?.addEventListener("click", toggleSfx);

    const toggleSplit = () => {
        playSwitchClick();
        setSplitView(!state.splitView);
    };
    document.getElementById("dock-split-btn")?.addEventListener("click", toggleSplit);
    document.getElementById("rail-split-btn")?.addEventListener("click", toggleSplit);

    // Split-View Architectural Snap Layout Ratio Pads (50:50 / 60:40 / 40:60 — zero drag bars)
    const splitGrid = document.getElementById("workspace-panels");
    document.querySelectorAll("#split-ratio-group .te-ratio-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            playSwitchClick();
            const ratio = btn.getAttribute("data-split-ratio") || "50%";
            document.querySelectorAll("#split-ratio-group .te-ratio-btn").forEach((b) => b.classList.toggle("active", b === btn));
            if (splitGrid) splitGrid.style.setProperty("--split-left", ratio);
            if (state.dashboard && state.activeTab === "overview") {
                window.requestAnimationFrame(() => renderHeroStage(state.dashboard));
            }
        });
    });

    // Dock Custom Dates Popover
    const dateWrap = document.getElementById("dock-date-wrap");
    const datePop = document.getElementById("dock-date-popover");
    document.getElementById("dock-date-btn")?.addEventListener("click", (e) => {
        e.stopPropagation();
        playSwitchClick();
        datePop?.classList.toggle("hidden");
    });
    document.addEventListener("click", (e) => {
        if (dateWrap && !dateWrap.contains(e.target)) datePop?.classList.add("hidden");
    });

    // v10.2 Adaptive Instrument Deck Controller:
    // Fullscreen (>= 1360px): Floating Bottom Glass Dock (collapsible to pill or switchable to Left Side Pane)
    // Dual Chrome Window (< 1360px): Auto-morphs into Collapsible Left-Side Hardware Pane (collapsed by default)
    const WIDE_BP = 1360;
    let preferredDeckMode = localStorage.getItem("regime_deck_mode") || "bottom";
    let sideDrawerOpen = false;
    let bottomCollapsed = false;

    const updateMiniPill = () => {
        const lbl = document.getElementById("te-dock-mini-label");
        if (!lbl) return;
        const modeMap = {
            returns_3: "3S",
            returns_5: "5S",
            volatility_4: "V×T",
            hmm_3: "H3",
            hmm_4: "H4",
            t_hmm_3: "tH3",
            t_hmm_4: "tH4",
        };
        const thrTxt = document.getElementById("threshold-readout")?.textContent || `±${(state.threshold * 100).toFixed(2)}%`;
        lbl.textContent = `DIAL ${thrTxt} · ${modeMap[state.regimeMode] || "3S"}`;
    };

    const applyDeckMode = (rerenderHero = false) => {
        const isWide = window.innerWidth >= WIDE_BP;
        const effectiveMode = isWide ? preferredDeckMode : "side";
        const isSide = effectiveMode === "side";

        document.body.classList.toggle("deck-mode-bottom", !isSide);
        document.body.classList.toggle("deck-mode-side", isSide);
        document.body.classList.toggle("deck-open", isSide && sideDrawerOpen);
        document.body.classList.toggle("deck-collapsed", !isSide && bottomCollapsed);

        const railDeckBtn = document.getElementById("rail-deck-btn");
        railDeckBtn?.classList.toggle("is-on", isSide ? sideDrawerOpen : !bottomCollapsed);
        updateMiniPill();

        if (rerenderHero && state.dashboard && state.activeTab === "overview") {
            window.setTimeout(() => renderHeroStage(state.dashboard), 220);
        }
    };

    const toggleDeckControl = () => {
        playSwitchClick();
        const isWide = window.innerWidth >= WIDE_BP;
        if (!isWide) {
            sideDrawerOpen = !sideDrawerOpen;
        } else if (preferredDeckMode === "bottom") {
            preferredDeckMode = "side";
            localStorage.setItem("regime_deck_mode", "side");
            sideDrawerOpen = true;
        } else {
            sideDrawerOpen = !sideDrawerOpen;
        }
        applyDeckMode(true);
    };

    document.getElementById("rail-deck-btn")?.addEventListener("click", toggleDeckControl);
    document.getElementById("dock-mode-btn")?.addEventListener("click", () => {
        playSwitchClick();
        preferredDeckMode = "side";
        localStorage.setItem("regime_deck_mode", "side");
        sideDrawerOpen = true;
        applyDeckMode(true);
    });
    document.getElementById("dock-to-bottom-btn")?.addEventListener("click", () => {
        playSwitchClick();
        preferredDeckMode = "bottom";
        localStorage.setItem("regime_deck_mode", "bottom");
        sideDrawerOpen = false;
        bottomCollapsed = false;
        applyDeckMode(true);
    });
    document.getElementById("dock-close-btn")?.addEventListener("click", () => {
        playSwitchClick();
        sideDrawerOpen = false;
        applyDeckMode(true);
    });
    document.getElementById("te-drawer-backdrop")?.addEventListener("click", () => {
        sideDrawerOpen = false;
        applyDeckMode(false);
    });
    document.getElementById("dock-collapse-btn")?.addEventListener("click", () => {
        playSwitchClick();
        bottomCollapsed = true;
        applyDeckMode(false);
    });
    document.getElementById("te-dock-mini-pill")?.addEventListener("click", () => {
        playSwitchClick();
        bottomCollapsed = false;
        applyDeckMode(false);
    });

    let lastWasWide = window.innerWidth >= WIDE_BP;
    window.addEventListener("resize", () => {
        const nowWide = window.innerWidth >= WIDE_BP;
        if (nowWide !== lastWasWide) {
            lastWasWide = nowWide;
            if (!nowWide) sideDrawerOpen = false;
            applyDeckMode(true);
        }
    });
    applyDeckMode(false);

    document.getElementById("open-briefings-btn")?.addEventListener("click", () => {
        openBriefingsModal({
            dataset: state.dataset,
            portfolioId: state.activePortfolioId || "",
            surface: "pro",
            initialTab: "briefings",
        });
    });
    const openProShare = () =>
        openBriefingsModal({
            dataset: state.dataset,
            portfolioId: state.activePortfolioId || "",
            surface: "pro",
            initialTab: "shares",
        });
    document.getElementById("open-share-btn")?.addEventListener("click", openProShare);
    document.getElementById("pv-share-btn")?.addEventListener("click", openProShare);

    document.getElementById("refresh-live-data-btn")?.addEventListener("click", async () => {
        showToast("Refreshing live Alpaca / Yahoo core series...", "info", 2200);
        try {
            const res = await refreshLiveData(true);
            showToast(`Refreshed ${res.count || 0} live series as of ${res.as_of_date || "latest"}.`, "success");
            await Promise.all([refreshDashboard(true), refreshProPulseTape()]);
        } catch (err) {
            showToast(`Refresh failed: ${err.message}`, "error");
        }
    });

    // Subtle cursor-tracked specular glow on Obsidian Horology panels
    document.addEventListener("pointermove", (e) => {
        const card = e.target.closest?.(".panel, .kpi-card");
        if (!card) return;
        const r = card.getBoundingClientRect();
        card.style.setProperty("--mx", `${(e.clientX - r.left).toFixed(0)}px`);
        card.style.setProperty("--my", `${(e.clientY - r.top).toFixed(0)}px`);
    });

    document.querySelectorAll("#regime-mode-group .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            playSwitchClick();
            selectRegimeMode(btn.getAttribute("data-mode"));
        });
    });

    const thrSlider = document.getElementById("threshold-slider");
    const thrReadout = document.getElementById("threshold-readout");
    const onThresholdPct = (pct) => {
        if (thrSlider) thrSlider.value = pct.toFixed(2);
        if (thrReadout) thrReadout.textContent = `±${pct.toFixed(2)}%`;
        state.threshold = pct / 100;
        window.clearTimeout(sliderTimer);
        sliderTimer = window.setTimeout(() => refreshDashboard(true), 160);
    };
    thrRotary = mountRotaryEncoder("te-threshold-knob", {
        min: 0.1,
        max: 2.0,
        step: 0.05,
        value: Number((state.threshold * 100).toFixed(2)),
        label: "Daily Return Threshold Rotary Dial",
        onChange: onThresholdPct,
    });
    thrSlider?.addEventListener("input", () => {
        const pct = parseFloat(thrSlider.value);
        thrRotary?.setValue(pct);
        onThresholdPct(pct);
    });

    document.querySelectorAll(".era-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
            playSwitchClick();
            state.era = pill.getAttribute("data-era");
            document.querySelectorAll(".era-pill").forEach((p) => p.classList.toggle("active", p === pill));
            const { start, end } = computeEraRange(
                state.era,
                state.dashboard?.metadata?.dataset_min_date,
                state.dashboard?.metadata?.dataset_max_date
            );
            state.startDate = start;
            state.endDate = end;
            refreshDashboard(true);
        });
    });

    const onDateChange = () => {
        state.era = "";
        document.querySelectorAll(".era-pill").forEach((p) => p.classList.remove("active"));
        state.startDate = document.getElementById("start-date-input").value;
        state.endDate = document.getElementById("end-date-input").value;
        refreshDashboard(true);
    };
    document.getElementById("start-date-input").addEventListener("change", onDateChange);
    document.getElementById("end-date-input").addEventListener("change", onDateChange);

    document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    document.querySelectorAll("#bt-submode-toggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchBtSubmode(btn.getAttribute("data-btmode")));
    });

    document.querySelectorAll("#price-view-toggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            playSwitchClick();
            state.priceView = btn.getAttribute("data-view");
            document.querySelectorAll("#price-view-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
            if (state.dashboard) renderHeroStage(state.dashboard);
        });
    });

    document.querySelectorAll("#matrix-mode-toggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.matrixMode = btn.getAttribute("data-mmode");
            document.querySelectorAll("#matrix-mode-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
            if (state.dashboard) {
                renderTransitionMatrix(
                    document.getElementById("matrix-heatmap-container"),
                    document.getElementById("matrix-footnote"),
                    state.dashboard,
                    state.matrixMode
                );
            }
        });
    });

    document.getElementById("forecast-form").addEventListener("submit", (e) => { e.preventDefault(); runForecastAndMonteCarlo(false); });
    document.getElementById("resimulate-path-btn").addEventListener("click", () => runForecastAndMonteCarlo(true));
    document.getElementById("shock-form").addEventListener("submit", (e) => { e.preventDefault(); runShockStress(); });

    const btType = document.getElementById("bt-strategy-type");
    const btWeightsBox = document.getElementById("bt-weights-container");
    btType.addEventListener("change", () => btWeightsBox.classList.toggle("hidden", btType.value !== "signal_map"));
    document.getElementById("backtest-form").addEventListener("submit", (e) => { e.preventDefault(); runBacktest(); });
    document.getElementById("portfolio-form").addEventListener("submit", (e) => { e.preventDefault(); runPortfolio(); });
    document.getElementById("run-robustness-btn").addEventListener("click", runRobustness);
    document.getElementById("execution-form").addEventListener("submit", (e) => { e.preventDefault(); runExecutionSim(); });
    document.getElementById("options-hedge-form").addEventListener("submit", (e) => { e.preventDefault(); runVolHedgesAndPaper(); });

    // First-Class Portfolio View Controls
    document.getElementById("pv-portfolio-select")?.addEventListener("change", (e) => {
        state.activePortfolioId = parseInt(e.target.value, 10) || null;
        state.pvTargetEngine = "";
        runPortfolioView();
    });

    document.getElementById("pv-new-portfolio-btn")?.addEventListener("click", async () => {
        const count = (state.lastPortfolioView?.portfolios?.length || 1) + 1;
        const name = `Regime Sleeve #${count}`;
        try {
            const res = await createUserPortfolio({
                name,
                initial_capital: 100000,
                template_id: "core_all_weather",
            });
            state.activePortfolioId = res.portfolio?.id || null;
            showToast(`Created portfolio "${name}" ($100,000).`, "success");
            await runPortfolioView();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("pv-blank-portfolio-btn")?.addEventListener("click", async () => {
        const count = (state.lastPortfolioView?.portfolios?.length || 1) + 1;
        const name = `Custom Portfolio #${count}`;
        try {
            const res = await createUserPortfolio({
                name,
                initial_capital: 25000,
                template_id: "empty",
            });
            state.activePortfolioId = res.portfolio?.id || null;
            showToast(`Created blank portfolio "${name}" ($25,000 cash) — add any ticker below!`, "success");
            await runPortfolioView();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("pv-delete-portfolio-btn")?.addEventListener("click", async () => {
        if (!state.activePortfolioId) return;
        try {
            await deleteUserPortfolio(state.activePortfolioId);
            state.activePortfolioId = null;
            showToast("Deleted active portfolio.", "info");
            await runPortfolioView();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.querySelectorAll("#pv-template-pills [data-pv-tpl]").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const tplId = btn.getAttribute("data-pv-tpl");
            document.querySelectorAll("#pv-template-pills .era-pill").forEach((p) => p.classList.toggle("active", p === btn));
            try {
                const res = await applyPortfolioTemplate({
                    ...getModelParams(),
                    portfolio_id: state.activePortfolioId,
                    template_id: tplId,
                    target_engine: state.pvTargetEngine,
                });
                state.lastPortfolioView = res;
                state.activePortfolioId = res.portfolio?.id ?? state.activePortfolioId;
                renderFullPortfolioView(
                    res,
                    { equityView: state.pvEquityView, allocView: state.pvAllocView },
                    getPortfolioViewCallbacks()
                );
                await refreshPortfolioAccounting();
                showToast(`Applied "${btn.textContent.trim()}" allocation template.`, "success");
            } catch (err) {
                showToast(`Template error: ${err.message}`, "error");
            }
        });
    });

    document.getElementById("pv-engine-select")?.addEventListener("change", (e) => {
        state.pvTargetEngine = e.target.value;
        runPortfolioView();
    });

    document.getElementById("pv-cash-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const cashVal = parseFloat(document.getElementById("pv-cash-input")?.value);
        if (Number.isNaN(cashVal) || cashVal < 0) return;
        try {
            const res = await upsertPortfolioPosition({
                ...getModelParams(),
                portfolio_id: state.activePortfolioId,
                cash: cashVal,
                target_engine: state.pvTargetEngine,
            });
            state.lastPortfolioView = res;
            renderFullPortfolioView(
                res,
                { equityView: state.pvEquityView, allocView: state.pvAllocView },
                getPortfolioViewCallbacks()
            );
            await refreshPortfolioAccounting();
            showToast(`Updated cash reserve to $${cashVal.toLocaleString("en-US", { minimumFractionDigits: 2 })}.`, "success");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    // Live Ticker Autocomplete for Quant Pro Add/Update Holding
    const pvSymWrap = document.getElementById("pv-symbol-wrap");
    const pvSymIn = document.getElementById("pv-pos-symbol");
    const pvSymDrop = document.getElementById("pv-symbol-dropdown");
    const pvSymRes = document.getElementById("pv-symbol-results");
    let pvSymTimer = null;
    const doPvTickerSearch = async (q = "") => {
        if (!pvSymDrop || !pvSymRes) return;
        try {
            const res = await searchTickers(q, 8);
            const items = res.results || [];
            pvSymRes.innerHTML = items
                .map(
                    (it) => `<button type="button" class="ticker-result-item" data-pv-pick="${it.symbol}">
                        <div class="ticker-res-left">
                            <div class="ticker-res-top"><span class="ticker-res-sym">${it.symbol}</span><span class="ticker-res-type">${it.type}</span></div>
                            <div class="ticker-res-name">${it.name}</div>
                        </div>
                        <span class="ticker-res-action">Select</span>
                    </button>`
                )
                .join("");
            pvSymRes.querySelectorAll("[data-pv-pick]").forEach((el) => {
                el.addEventListener("mousedown", (e) => {
                    e.preventDefault();
                    if (pvSymIn) pvSymIn.value = el.getAttribute("data-pv-pick");
                    pvSymDrop.classList.add("hidden");
                    document.getElementById("pv-pos-shares")?.focus();
                });
            });
            pvSymDrop.classList.remove("hidden");
        } catch {
            // ignore search failures
        }
    };
    pvSymIn?.addEventListener("focus", () => doPvTickerSearch(pvSymIn.value.trim()));
    pvSymIn?.addEventListener("input", () => {
        window.clearTimeout(pvSymTimer);
        pvSymTimer = window.setTimeout(() => doPvTickerSearch(pvSymIn.value.trim()), 150);
    });
    document.querySelectorAll("[data-pv-quick]").forEach((chip) => {
        chip.addEventListener("mousedown", (e) => {
            e.preventDefault();
            if (pvSymIn) pvSymIn.value = chip.getAttribute("data-pv-quick");
            pvSymDrop?.classList.add("hidden");
            document.getElementById("pv-pos-shares")?.focus();
        });
    });
    document.addEventListener("click", (e) => {
        if (pvSymWrap && !pvSymWrap.contains(e.target)) pvSymDrop?.classList.add("hidden");
    });

    document.getElementById("pv-position-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const rawSym = (pvSymIn?.value || "").trim();
        const shares = parseFloat(document.getElementById("pv-pos-shares")?.value);
        const costRaw = document.getElementById("pv-pos-cost")?.value;
        const avgCost = costRaw ? parseFloat(costRaw) : null;
        const assetClass = document.getElementById("pv-pos-class")?.value || "";
        if (!rawSym || Number.isNaN(shares) || shares <= 0) {
            showToast("Enter a ticker symbol and positive share quantity.", "error");
            return;
        }
        const saveBtn = document.getElementById("pv-save-pos-btn");
        if (saveBtn) {
            saveBtn.disabled = true;
            saveBtn.textContent = "Fetching & Saving...";
        }
        try {
            const res = await upsertPortfolioPosition({
                ...getModelParams(),
                portfolio_id: state.activePortfolioId,
                symbol: rawSym,
                shares,
                avg_cost: avgCost,
                asset_class: assetClass,
                target_engine: state.pvTargetEngine,
            });
            state.lastPortfolioView = res;
            renderFullPortfolioView(
                res,
                { equityView: state.pvEquityView, allocView: state.pvAllocView },
                getPortfolioViewCallbacks()
            );
            await refreshPortfolioAccounting();
            if (pvSymIn) pvSymIn.value = "";
            document.getElementById("pv-pos-shares").value = "";
            document.getElementById("pv-pos-cost").value = "";
            pvSymDrop?.classList.add("hidden");
            showToast(`Saved ${rawSym.toUpperCase()} (${shares} sh) to portfolio.`, "success");
        } catch (err) {
            showToast(err.message, "error");
        } finally {
            if (saveBtn) {
                saveBtn.disabled = false;
                saveBtn.textContent = "+ Add / Update Holding";
            }
        }
    });

    document.querySelectorAll("#pv-equity-view-toggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.pvEquityView = btn.getAttribute("data-pveq");
            document.querySelectorAll("#pv-equity-view-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
            if (state.lastPortfolioView) renderPortfolioEquityChart(state.lastPortfolioView, state.pvEquityView);
        });
    });

    document.querySelectorAll("#pv-alloc-view-toggle .seg-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.pvAllocView = btn.getAttribute("data-pvalloc");
            document.querySelectorAll("#pv-alloc-view-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
            if (state.lastPortfolioView) renderPortfolioAllocationDonut(state.lastPortfolioView, state.pvAllocView);
        });
    });

    document.getElementById("pv-exec-rebalance-btn")?.addEventListener("click", async () => {
        const btn = document.getElementById("pv-exec-rebalance-btn");
        if (btn) btn.disabled = true;
        try {
            const res = await executePortfolioRebalance({
                ...getModelParams(),
                portfolio_id: state.activePortfolioId,
                target_engine: state.pvTargetEngine,
            });
            if (res.analysis) {
                state.lastPortfolioView = { portfolios: res.portfolios || [], ...res.analysis };
                renderFullPortfolioView(
                    state.lastPortfolioView,
                    { equityView: state.pvEquityView, allocView: state.pvAllocView },
                    getPortfolioViewCallbacks()
                );
            }
            showToast(
                res.executed
                    ? `Executed ${res.orders_filled} rebalance leg(s) · Slippage $${res.slippage_dollars.toFixed(2)}`
                    : res.reason || "Portfolio already aligned.",
                res.executed ? "success" : "info"
            );
        } catch (err) {
            showToast(`Rebalance failed: ${err.message}`, "error");
        } finally {
            if (btn && state.lastPortfolioView) {
                btn.disabled = (state.lastPortfolioView.rebalance_ticket?.order_count || 0) === 0;
            }
            await refreshPortfolioAccounting();
        }
    });

    // v12.5 One-Click Real Corporate Dividend Auto-Sync
    document.getElementById("pv-sync-div-btn")?.addEventListener("click", async () => {
        const btn = document.getElementById("pv-sync-div-btn");
        if (btn) {
            btn.disabled = true;
            btn.textContent = "Syncing...";
        }
        try {
            const res = await syncPortfolioDividends({
                portfolio_id: state.activePortfolioId || "",
                lookback_days: 365,
            });
            await refreshPortfolioAccounting();
            const msg = res.synced_count
                ? `Synced ${res.synced_count} real dividend payouts (${fmtCurrency(res.total_dividend_cash)}).`
                : `Dividends up to date (${res.skipped_duplicates || 0} already logged).`;
            showToast(msg, "success");
        } catch (err) {
            showToast(`Dividend sync failed: ${err.message}`, "error");
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.textContent = "Sync Real Dividends";
            }
        }
    });

    // Phase 13: Cash-Flow Transaction Ledger Form (live XIRR + Wash-Sale recompute)
    document.getElementById("pv-tx-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const side = document.getElementById("pv-tx-side")?.value || "DEPOSIT";
        const tradeDate = document.getElementById("pv-tx-date")?.value || "";
        const amount = parseFloat(document.getElementById("pv-tx-amount")?.value || "0");
        const note = document.getElementById("pv-tx-note")?.value.trim() || "";
        if (!tradeDate || Number.isNaN(amount) || amount <= 0) {
            showToast("Enter a valid date and positive dollar amount.", "error");
            return;
        }
        try {
            const dsGuess = side === "BUY" || side === "SELL" ? state.dataset : "CASH";
            await addPortfolioTransaction({
                ...getModelParams(),
                portfolio_id: state.activePortfolioId || "",
                side,
                trade_date: tradeDate,
                amount,
                dataset_id: dsGuess,
                note,
            });
            document.getElementById("pv-tx-amount").value = "";
            document.getElementById("pv-tx-note").value = "";
            await refreshPortfolioAccounting();
            showToast(`Logged ${side} (${fmtCurrency(amount)}) on ${tradeDate} — XIRR & Wash-Sale updated.`, "success");
        } catch (err) {
            showToast(`Log transaction failed: ${err.message}`, "error");
        }
    });

    document.getElementById("create-paper-btn").addEventListener("click", async () => {
        try {
            await createPaperPortfolio({
                name: `${state.dataset.toUpperCase()} ${state.regimeMode} Desk`,
                dataset_id: state.dataset,
                regime_mode: state.regimeMode,
                initial_cash: 100000,
                max_drawdown_limit: 0.12,
            });
            showToast("Created SQLite Paper Portfolio with 12% drawdown breaker.", "success");
            await refreshPaperAndLineage();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("mint-lineage-btn").addEventListener("click", async () => {
        try {
            const res = await createLineage({
                ...getModelParams(),
                name: `${state.dataset.toUpperCase()} ${state.regimeMode} Audit`,
                seed: 2026,
            });
            showToast(`Minted SHA-256 manifest: ${res.manifest.sha256.slice(0, 14)}…`, "success");
            if (state.activeTab === "volhedges") await refreshPaperAndLineage();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    // Phase 9: Grounded AI Quant Copilot Drawer
    const copilotDrawer = document.getElementById("copilot-drawer");
    const copilotFeed = document.getElementById("copilot-feed");
    const copilotInput = document.getElementById("copilot-input");
    const openCopilot = () => {
        copilotDrawer.classList.remove("hidden");
        copilotInput.focus();
    };
    const sendCopilotQuery = async (q) => {
        const text = (q || "").trim();
        if (!text) return;
        const btn = document.getElementById("copilot-send-btn");
        btn.disabled = true;
        btn.textContent = "…";
        copilotInput.value = "";
        try {
            await runStreamingCopilotTurn({
                feedEl: copilotFeed,
                query: text,
                payload: {
                    ...getModelParams(),
                    portfolio_id: state.activePortfolioId || "",
                    surface: "pro",
                },
            });
        } finally {
            btn.disabled = false;
            btn.textContent = "Ask";
        }
    };
    document.getElementById("open-copilot-btn").addEventListener("click", openCopilot);
    document.getElementById("close-copilot-btn").addEventListener("click", () => copilotDrawer.classList.add("hidden"));
    document.getElementById("copilot-form").addEventListener("submit", (e) => {
        e.preventDefault();
        sendCopilotQuery(copilotInput.value);
    });
    document.querySelectorAll(".copilot-chip").forEach((chip) => {
        chip.addEventListener("click", () => sendCopilotQuery(chip.getAttribute("data-q")));
    });

    document.getElementById("cm-macro-select").addEventListener("change", (e) => {
        state.macroDataset = e.target.value;
        runCrossMarket();
    });
    document.getElementById("run-crossmarket-btn").addEventListener("click", runCrossMarket);
    const applyMacroZ = (z) => {
        const inp = document.getElementById("cm-macro-slider");
        if (inp) inp.value = z.toFixed(1);
        document.getElementById("cm-z-badge").textContent = `z = ${z >= 0 ? "+" : ""}${z.toFixed(1)}σ`;
        document.querySelectorAll("#cm-macro-pads [data-macro-z]").forEach((b) => {
            b.classList.toggle("active", Math.abs(parseFloat(b.getAttribute("data-macro-z")) - z) < 0.05);
        });
        if (state.lastMacro) {
            renderMacroTransitionMatrix(
                document.getElementById("cm-macro-matrix"),
                document.getElementById("cm-macro-readout"),
                state.lastMacro,
                z
            );
        }
    };
    document.querySelectorAll("#cm-macro-pads [data-macro-z]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const z = parseFloat(btn.getAttribute("data-macro-z")) || 0.0;
            playDetentClick(1450 + z * 120);
            applyMacroZ(z);
        });
    });

    const exportJson = () => {
        if (!state.dashboard) return;
        const report = {
            exported_at: new Date().toISOString(),
            parameters: getModelParams(),
            dashboard: state.dashboard,
            forecast: state.lastForecast,
            monte_carlo: state.lastMonteCarlo,
            shock: state.lastShock,
            backtest: state.lastBacktest,
            portfolio: state.lastPortfolio,
        };
        const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `regime-report-${state.dataset}-${state.regimeMode}.json`;
        a.click();
        URL.revokeObjectURL(url);
        showToast("Exported quantitative model snapshot (JSON).", "success");
    };

    const exportMemo = async () => {
        if (!state.dashboard) return;
        try {
            const res = await fetchMarkdownReport({
                ...getModelParams(),
                dashboard: state.dashboard,
                forecast: state.lastForecast,
                monte_carlo: state.lastMonteCarlo,
                backtest: state.lastBacktest,
            });
            const blob = new Blob([res.markdown], { type: "text/markdown;charset=utf-8" });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = res.filename || "regime-research-memo.md";
            a.click();
            URL.revokeObjectURL(url);
            showToast("Exported publication-grade Markdown tear sheet.", "success");
        } catch (err) {
            showToast(`Memo export failed: ${err.message}`, "error");
        }
    };

    document.getElementById("export-report-btn").addEventListener("click", exportJson);
    document.getElementById("export-memo-btn").addEventListener("click", exportMemo);
    document.getElementById("theme-toggle-btn").addEventListener("click", () => {
        applyTheme(document.body.classList.contains("theme-light") ? "dark" : "light");
    });

    const { openUpload } = wireUploadModal();
    const { openRuns } = wireRunsAndAlertsModal();
    const { openCmd } = wireCommandPalette({ openUpload, openRuns, openCopilot, openTickerLookup, exportJson, exportMemo });
    wirePriceChartBrushing();

    window.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeTickerDropdown();
            if (sideDrawerOpen) {
                sideDrawerOpen = false;
                applyDeckMode(false);
            }
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
            e.preventDefault();
            openCmd();
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "j") {
            e.preventDefault();
            openCopilot();
            return;
        }
        if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
        if (e.key === "/") {
            e.preventDefault();
            openTickerLookup();
            return;
        }
        if (e.key === "1") switchTab("overview");
        else if (e.key === "2") switchTab("portfolio");
        else if (e.key === "3") switchTab("matrix");
        else if (e.key === "4") switchTab("forecast");
        else if (e.key === "5") switchTab("backtest");
        else if (e.key === "6") switchTab("crossmarket");
        else if (e.key === "7") switchTab("volhedges");
        else if (e.key.toLowerCase() === "d") toggleDeckControl();
        else if (e.key.toLowerCase() === "s") toggleSplit();
        else if (e.key.toLowerCase() === "u") openUpload();
    });
}

document.addEventListener("DOMContentLoaded", () => {
    const savedTheme = localStorage.getItem("regime_theme") || "dark";
    applyTheme(savedTheme, false);
    initPwa();
    hydrateFromUrl();
    wireEvents();
    checkAndRenderSharedSnapshot();
    refreshDashboard(true);
});
