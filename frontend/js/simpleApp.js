/**
 * simpleApp.js
 * ------------
 * Phase 12 (v8.5) Dedicated Guided Investor Surface (/simple):
 * - Live Market Pulse Watchlist Tape
 * - Market Weather Pulse + 52W Range + Live Yahoo Finance News
 * - Portfolio Health Score (0-100) + Crash Test Cards + Brokerage CSV Importer
 * - Markov-Regime DCA Wealth Goal Simulator
 * - Persistent Account Auth (isolated user workspaces)
 */

import {
    addWatchlistSymbol,
    createUserPortfolio,
    deleteUserPortfolio,
    executePortfolioRebalance,
    fetchAuthMe,
    fetchLiveTicker,
    fetchPortfolioAccounting,
    fetchPortfolioCrashTest,
    fetchPortfolioDcaPlan,
    fetchPortfolioOverview,
    fetchSimplePulse,
    fetchWatchlist,
    fmtCurrency,
    fmtNum,
    fmtPct,
    hexToRgba,
    importPortfolioCsv,
    loginUser,
    logoutUser,
    registerUser,
    removePortfolioPosition,
    removeWatchlistSymbol,
    searchTickers,
    showToast,
    syncPortfolioDividends,
    upsertPortfolioPosition,
} from "./api.js";
import { checkAndRenderSharedSnapshot, openBriefingsModal } from "./briefingsModal.js";
import { runStreamingCopilotTurn } from "./copilotStream.js";
import { isLightweightAvailable, renderLightweightHero } from "./heroChart.js";
import {
    hydrateFredMacroStrip,
    hydrateMarketIntelStrip,
    startLiveQuoteStream,
} from "./liveQuotes.js";
import { initPwa } from "./pwa.js";
import { RegimeFluidShader } from "./regimeShader.js";
import {
    inlineSparklineSvg,
    isSfxEnabled,
    playDetentClick,
    playSwitchClick,
    setOdometerText,
    setSfxEnabled,
} from "./tactileDeck.js";

let simpleShader = null;

const sState = {
    dataset: "sp500",
    era: "3y",
    activeTab: "pulse",
    activePortfolioId: null,
    user: null,
    pulse: null,
    portfolio: null,
    crash: null,
    dca: null,
    watchlist: [],
    authMode: "login",
};

const sCharts = {};
const MONO_FONT = '"JetBrains Mono", ui-monospace, Consolas, monospace';

function themeColors() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        tick: isLight ? "#475569" : "#8b9bb0",
        grid: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(180, 198, 224, 0.08)",
        tipBg: isLight ? "rgba(255, 255, 255, 0.97)" : "rgba(8, 10, 14, 0.96)",
        tipTitle: isLight ? "#0f172a" : "#f4f6f9",
        tipBody: isLight ? "#334155" : "#c7d1de",
        bull: isLight ? "#059669" : "#2dd4a0",
        bear: isLight ? "#dc2626" : "#f43f5e",
        sky: isLight ? "#0284c7" : "#38bdf8",
    };
}

function resetChart(key, canvasId, cfg) {
    if (sCharts[key]) sCharts[key].destroy();
    const cv = document.getElementById(canvasId);
    if (!cv) return;
    sCharts[key] = new Chart(cv.getContext("2d"), cfg);
}

function buildSparklineSvg(points = [], color = "#2dd4a0") {
    if (!points || points.length < 2) return "";
    const min = Math.min(...points);
    const max = Math.max(...points);
    const span = Math.max(max - min, 1e-6);
    const w = 88;
    const h = 24;
    const coords = points
        .map((v, i) => `${((i / (points.length - 1)) * w).toFixed(1)},${(h - 2 - ((v - min) / span) * (h - 4)).toFixed(1)}`)
        .join(" ");
    return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" class="spark-svg"><polyline fill="none" stroke="${color}" stroke-width="1.6" points="${coords}" /></svg>`;
}

function eraStartDate(era, maxDate) {
    if (era === "all" || !maxDate) return "";
    const d = new Date(`${maxDate}T00:00:00`);
    const yrs = era === "1y" ? 1 : era === "3y" ? 3 : 5;
    d.setFullYear(d.getFullYear() - yrs);
    return d.toISOString().slice(0, 10);
}

function renderPulseTape(items = []) {
    const el = document.getElementById("simple-pulse-tape");
    if (!el) return;
    if (!items.length) {
        el.innerHTML = `<span class="mono muted-sm">Watchlist empty</span>`;
        return;
    }
    el.innerHTML = items
        .map((it) => {
            const cls = (it.day_change_pct ?? 0) >= 0 ? "pos" : "neg";
            const px = it.price > 0 ? fmtNum(it.price, 2) : "--";
            return `<button type="button" class="tape-pill" data-tape-sym="${it.symbol}" data-tape-ds="${it.dataset_id || ""}">
                <span class="mono tape-sym">${it.symbol}</span>
                <span class="mono tape-px">${px}</span>
                <span class="mono ${cls}">${fmtPct(it.day_change_pct, 2, true)}</span>
            </button>`;
        })
        .join("");

    el.querySelectorAll(".tape-pill").forEach((btn) => {
        btn.addEventListener("click", () => selectOrFetchSymbol(btn.getAttribute("data-tape-sym"), btn.getAttribute("data-tape-ds")));
    });

    startLiveQuoteStream({
        tapeContainerId: "simple-pulse-tape",
        symbolAttr: "data-tape-sym",
        symbols: items.map((it) => it.symbol),
        interval: 15,
    });
}

function renderWatchlistGrid(items = []) {
    const grid = document.getElementById("simple-watchlist-grid");
    if (!grid) return;
    if (!items.length) {
        grid.innerHTML = `<div class="muted-sm">No pinned symbols yet. Add one above!</div>`;
        return;
    }
    grid.innerHTML = items
        .map((it) => {
            const cls = (it.day_change_pct ?? 0) >= 0 ? "pos" : "neg";
            const stroke = (it.day_change_pct ?? 0) >= 0 ? "#2dd4a0" : "#f43f5e";
            return `<article class="wl-card">
                <div class="wl-card-top">
                    <button type="button" class="wl-open-btn" data-wl-sym="${it.symbol}" data-wl-ds="${it.dataset_id || ""}">
                        <span class="mono wl-sym">${it.symbol}</span>
                        <span class="wl-lbl">${it.label}</span>
                    </button>
                    <button type="button" class="btn btn-ghost btn-xs" data-wl-del="${it.symbol}" title="Remove from watchlist">&times;</button>
                </div>
                <div class="wl-card-mid">
                    <div>
                        <div class="mono wl-px">${it.price > 0 ? fmtNum(it.price, 2) : "--"}</div>
                        <div class="mono ${cls}" style="font-size:11.5px">${fmtPct(it.day_change_pct, 2, true)}</div>
                    </div>
                    ${buildSparklineSvg(it.sparkline, stroke)}
                </div>
                <div class="wl-card-bot">
                    <span class="badge mono" style="border-color:${it.risk_color};color:${it.risk_color}">${it.risk_tier} Risk</span>
                    <span class="mono muted-sm" style="font-size:10.5px">Vol ${fmtPct(it.vol_20d, 1)}</span>
                </div>
            </article>`;
        })
        .join("");

    grid.querySelectorAll("[data-wl-sym]").forEach((btn) => {
        btn.addEventListener("click", () => {
            switchSimpleTab("pulse");
            selectOrFetchSymbol(btn.getAttribute("data-wl-sym"), btn.getAttribute("data-wl-ds"));
        });
    });
    grid.querySelectorAll("[data-wl-del]").forEach((btn) => {
        btn.addEventListener("click", async () => {
            try {
                const res = await removeWatchlistSymbol(btn.getAttribute("data-wl-del"));
                sState.watchlist = res.watchlist || [];
                renderPulseTape(sState.watchlist);
                renderWatchlistGrid(sState.watchlist);
            } catch (err) {
                showToast(err.message, "error");
            }
        });
    });
}

function renderPulse(data) {
    sState.pulse = data;
    const t = themeColors();
    const w = data.weather || {};
    const ctx = data.context || {};
    const meta = data.metadata || {};

    document.getElementById("w-asset-name").textContent = data.dataset?.name || sState.dataset.toUpperCase();
    const titleEl = document.getElementById("w-title");
    titleEl.textContent = w.weather || "Market Pulse";
    titleEl.style.color = w.color || "var(--text-primary)";
    const auraTone = w.tone === "positive" ? "bull" : w.tone === "caution" ? "bear" : "neutral";
    document.body.setAttribute("data-regime-tone", auraTone);
    if (simpleShader) {
        simpleShader.setState({ vol: ctx.vol_20d ?? 0.16, tone: auraTone });
    }
    document.getElementById("w-headline").textContent = w.headline || "";
    document.getElementById("w-guidance").textContent = w.guidance || "";

    const priceEl = document.getElementById("w-price");
    const deltaEl = document.getElementById("w-day-delta");
    const latestPriceStr = fmtNum(meta.latest_close, 2);
    const latestDeltaStr = `${fmtPct(meta.latest_return, 2, true)} (${meta.latest_date || ""})`;
    setOdometerText(priceEl, latestPriceStr);
    deltaEl.textContent = latestDeltaStr;
    deltaEl.className = `mini-sub mono ${(meta.latest_return ?? 0) >= 0 ? "pos" : "neg"}`;

    const riskEl = document.getElementById("w-risk-tier");
    riskEl.textContent = ctx.risk_tier || "Moderate";
    riskEl.style.color = ctx.risk_color || t.sky;
    document.getElementById("w-risk-sub").textContent = ctx.risk_summary || "";

    const posProb = w.positive_prob ?? (data.outlook_10d?.[0]?.prob ?? null);
    document.getElementById("w-outlook-pct").textContent = posProb !== null ? fmtPct(posProb, 0) : "--";
    document.getElementById("w-outlook-note").textContent = w.outlook_note || "";

    // 52W Range Bar + Finnhub Fundamentals & Earnings Strip
    document.getElementById("w-52w-low").textContent = `52W Low ${fmtNum(ctx.low_52w, 2)}`;
    document.getElementById("w-52w-high").textContent = `52W High ${fmtNum(ctx.high_52w, 2)}`;
    const dot = document.getElementById("w-52w-dot");
    if (dot) dot.style.left = `${Math.round((ctx.range_52w_pos ?? 0.5) * 100)}%`;
    hydrateMarketIntelStrip("simple-intel-strip", { dataset: sState.dataset });

    // Guidance & News
    document.getElementById("w-guidance-list").innerHTML = (data.recommendations || [])
        .map((r) => `<li>${r}</li>`)
        .join("");

    const newsBox = document.getElementById("w-news-list");
    const news = ctx.news || [];
    newsBox.innerHTML = news.length
        ? news
              .map(
                  (n) => `<a class="news-item" href="${n.link || "#"}" target="_blank" rel="noopener noreferrer">
                      <div class="news-title">${n.title}</div>
                      <div class="mono muted-sm" style="font-size:10px">${n.publisher}${n.published_at ? ` · ${n.published_at}` : ""}</div>
                  </a>`
              )
              .join("")
        : `<div class="muted-sm">No recent headlines returned for this symbol.</div>`;

    // Price Chart: TradingView Lightweight Charts v4 Floating Hero (with Chart.js offline fallback)
    const hist = data.history || {};
    const lwWrap = document.getElementById("simple-lw-container");
    const fbWrap = document.getElementById("simple-fallback-chart-wrap");
    if (lwWrap && isLightweightAvailable() && (hist.dates?.length || 0) > 1) {
        lwWrap.classList.remove("hidden");
        fbWrap?.classList.add("hidden");
        renderLightweightHero("simple-lw-container", {
            dates: hist.dates,
            prices: hist.prices,
            accentColor: w.color || t.bull,
            onCrosshair: (pt) => {
                if (!priceEl || !deltaEl) return;
                if (pt) {
                    priceEl.textContent = fmtNum(pt.price, 2);
                    deltaEl.textContent = `Historical · ${pt.date}`;
                } else {
                    priceEl.textContent = latestPriceStr;
                    deltaEl.textContent = latestDeltaStr;
                }
            },
        });
    } else {
        lwWrap?.classList.add("hidden");
        fbWrap?.classList.remove("hidden");
        resetChart("price", "simple-price-chart", {
            type: "line",
            data: {
                labels: hist.dates || [],
                datasets: [
                    {
                        label: data.dataset?.name || "Price",
                        data: hist.prices || [],
                        borderColor: w.color || t.bull,
                        backgroundColor: hexToRgba(w.color || t.bull, 0.12),
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: true,
                        tension: 0.1,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "index", intersect: false },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        backgroundColor: t.tipBg,
                        titleColor: t.tipTitle,
                        bodyColor: t.tipBody,
                        callbacks: { label: (c) => `Price: ${fmtNum(c.parsed.y, 2)}` },
                    },
                },
                scales: {
                    x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } } },
                    y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtNum(v, 0), font: { family: MONO_FONT, size: 10.5 } } },
                },
            },
        });
    }
}

function sampleSeries(arr = [], target = 28) {
    if (!Array.isArray(arr) || arr.length <= target) return arr || [];
    const step = (arr.length - 1) / (target - 1);
    return Array.from({ length: target }, (_, i) => arr[Math.round(i * step)]);
}

function renderSimplePortfolio(pfData, crashData) {
    sState.portfolio = pfData;
    sState.crash = crashData;
    const s = pfData.summary || {};
    const h = pfData.health || {};
    const holdings = pfData.holdings || [];

    document.getElementById("sp-health-score").textContent = fmtNum(h.score, 0);
    document.getElementById("sp-health-grade").textContent = h.grade || "--";
    document.getElementById("sp-health-summary").textContent = h.summary || "";
    document.getElementById("sp-health-checks").innerHTML = (h.checks || [])
        .map((ck) => {
            const cls = ck.status === "good" ? "pos" : ck.status === "warn" ? "neu" : "neg";
            const sym = ck.status === "good" ? "✓" : ck.status === "warn" ? "▲" : "!";
            return `<div class="health-check-row">
                <span class="mono ${cls}" style="font-weight:700">${sym}</span>
                <div>
                    <div style="font-weight:600;font-size:12px">${ck.title}</div>
                    <div class="muted-sm" style="font-size:11px">${ck.detail}</div>
                </div>
            </div>`;
        })
        .join("");

    setOdometerText(document.getElementById("sp-nav"), fmtCurrency(s.total_nav));
    document.getElementById("sp-cash").textContent = `Cash ${fmtCurrency(s.cash)} (${fmtPct(s.cash_weight, 1)})`;

    // Edward Tufte Inline Sentence Sparklines Narrative Banner
    const tufteEl = document.getElementById("sp-tufte-story");
    if (tufteEl) {
        const t = themeColors();
        const ser = pfData.series || {};
        const pfPts = sampleSeries(ser.portfolio_equity || [], 28);
        const bmPts = sampleSeries(ser.benchmark_equity || [], 28);
        const pfColor = (s.unrealized_pnl ?? 0) >= 0 ? t.bull : t.bear;
        const pfSpark = inlineSparklineSvg(pfPts, pfColor);
        const bmSpark = inlineSparklineSvg(bmPts, t.sky);
        const topRisk = [...holdings].sort((a, b) => (b.risk_contribution || 0) - (a.risk_contribution || 0))[0];
        const worstSc = (crashData?.scenarios || []).reduce(
            (acc, sc) => (!acc || (sc.portfolio_pct ?? 0) < (acc.portfolio_pct ?? 0) ? sc : acc),
            null
        );
        const riskClause = topRisk
            ? `Your primary risk driver is <strong>${topRisk.name}</strong> (<span class="tufte-figure">${fmtPct(topRisk.risk_contribution, 0)}</span> of portfolio risk)`
            : `Your portfolio is currently mostly in cash`;
        const crashClause = worstSc
            ? `, and in a <strong>${worstSc.name}</strong> replay you'd fare <span class="tufte-figure ${(worstSc.cushion_vs_sp500 ?? 0) >= 0 ? "pos" : "neg"}">${(worstSc.cushion_vs_sp500 ?? 0) >= 0 ? "+" : ""}${fmtPct(worstSc.cushion_vs_sp500, 1)}</span> vs. an all-stock S&amp;P 500.`
            : `.`;
        tufteEl.innerHTML =
            `Your portfolio ${pfSpark} stands at <span class="tufte-figure">${fmtCurrency(s.total_nav)}</span> ` +
            `(<span class="tufte-figure ${(s.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg"}">${fmtPct(s.unrealized_pnl_pct, 1, true)}</span> total gain, ` +
            `Health Grade <span class="tufte-figure">${h.grade || "--"}</span>) tracking alongside S&amp;P 500 ${bmSpark}. ` +
            `${riskClause}${crashClause}`;
    }
    const dayEl = document.getElementById("sp-day");
    dayEl.textContent = `${(s.day_pnl ?? 0) >= 0 ? "+" : "-"}${fmtCurrency(Math.abs(s.day_pnl || 0))}`;
    dayEl.className = `mini-val mono ${(s.day_pnl ?? 0) >= 0 ? "pos" : "neg"}`;
    document.getElementById("sp-day-pct").textContent = fmtPct(s.day_pnl_pct, 2, true);

    const unrlEl = document.getElementById("sp-unrl");
    unrlEl.textContent = `${(s.unrealized_pnl ?? 0) >= 0 ? "+" : "-"}${fmtCurrency(Math.abs(s.unrealized_pnl || 0))}`;
    unrlEl.className = `mini-val mono ${(s.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg"}`;
    document.getElementById("sp-unrl-pct").textContent = fmtPct(s.unrealized_pnl_pct, 2, true);
    document.getElementById("sp-var").textContent = fmtCurrency(s.var_21d_95_dollars);

    // Sync Portfolio selector & cash input
    const pfSel = document.getElementById("sp-portfolio-select");
    const pfList = pfData.portfolios || [];
    const activePf = pfData.portfolio || {};
    if (activePf.id) sState.activePortfolioId = activePf.id;
    if (pfSel && pfList.length) {
        pfSel.innerHTML = pfList
            .map((p) => `<option value="${p.id}" ${Number(p.id) === Number(sState.activePortfolioId) ? "selected" : ""}>${p.name}</option>`)
            .join("");
    }
    const delPfBtn = document.getElementById("sp-del-pf-btn");
    if (delPfBtn) delPfBtn.disabled = pfList.length <= 1;
    const spCashIn = document.getElementById("sp-cash-input");
    if (spCashIn) spCashIn.value = Math.round(Number(s.cash || 0));

    // Sync DCA initial capital once
    const dcaInit = document.getElementById("dca-initial");
    if (dcaInit && !sState.dca) dcaInit.value = Math.round(s.total_nav || 100000);

    const tbody = document.querySelector("#sp-holdings-table tbody");
    if (!holdings.length) {
        tbody.innerHTML = `<tr><td colspan="7" class="muted-sm" style="text-align:center;padding:18px">No holdings yet — type any stock, ETF, or crypto ticker above to add one!</td></tr>`;
    } else {
        tbody.innerHTML = holdings
            .map((row) => {
                const cls = (row.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg";
                return `<tr>
                    <td><span class="regime-chip"><span class="regime-dot" style="background:${row.color}"></span><strong>${row.name}</strong></span></td>
                    <td class="num mono">${fmtNum(row.shares, 3)}</td>
                    <td class="num mono">${fmtCurrency(row.market_value)}</td>
                    <td class="num mono">${fmtPct(row.weight, 1)}</td>
                    <td class="num"><span class="pv-risk-pill">${fmtPct(row.risk_contribution, 1)}</span></td>
                    <td class="num mono ${cls}">${fmtPct(row.unrealized_pct, 1, true)}</td>
                    <td class="num">
                        <div class="inline-form-tight" style="justify-content:flex-end;gap:4px">
                            <button type="button" class="btn btn-ghost btn-xs" data-sp-edit="${row.dataset_id}" title="Edit shares or cost">Edit</button>
                            <button type="button" class="btn btn-ghost btn-xs neg" data-sp-del="${row.dataset_id}" title="Remove holding from portfolio">&times;</button>
                        </div>
                    </td>
                </tr>`;
            })
            .join("");

        tbody.querySelectorAll("[data-sp-edit]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const dsId = btn.getAttribute("data-sp-edit");
                const h = holdings.find((x) => x.dataset_id === dsId);
                if (!h) return;
                const symIn = document.getElementById("sp-pos-symbol");
                const shIn = document.getElementById("sp-pos-shares");
                const costIn = document.getElementById("sp-pos-cost");
                if (symIn) symIn.value = h.dataset_id;
                if (shIn) {
                    shIn.value = h.shares;
                    shIn.focus();
                }
                if (costIn) costIn.value = h.avg_cost;
                showToast(`Editing ${h.name} — adjust shares or cost and click + Add Holding.`, "info");
            });
        });

        tbody.querySelectorAll("[data-sp-del]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                const dsId = btn.getAttribute("data-sp-del");
                try {
                    playSwitchClick();
                    await removePortfolioPosition({
                        dataset: sState.dataset,
                        regime_mode: "returns_3",
                        portfolio_id: sState.activePortfolioId || "",
                        dataset_id: dsId,
                        credit_cash: false,
                    });
                    showToast(`Removed ${dsId.toUpperCase()} from portfolio.`, "success");
                    await refreshPortfolioAndCrash();
                } catch (err) {
                    showToast(`Remove failed: ${err.message}`, "error");
                }
            });
        });
    }

    // Crash Test Cards
    const crashBox = document.getElementById("sp-crash-grid");
    crashBox.innerHTML = (crashData?.scenarios || [])
        .map((sc) => {
            const cushionGood = (sc.cushion_vs_sp500 ?? 0) >= 0;
            return `<article class="crash-card">
                <div class="crash-head">
                    <strong>${sc.name}</strong>
                    <span class="mono muted-sm" style="font-size:10px">${sc.window}</span>
                </div>
                <div class="crash-val mono neg">${fmtPct(sc.portfolio_pct, 1, true)} <span style="font-size:12px">(${sc.portfolio_dollars >= 0 ? "+" : "-"}${fmtCurrency(Math.abs(sc.portfolio_dollars))})</span></div>
                <div class="mono ${cushionGood ? "pos" : "neg"}" style="font-size:11px;margin:4px 0">
                    ${cushionGood ? "Better" : "Worse"} than S&amp;P 500 by ${fmtPct(Math.abs(sc.cushion_vs_sp500), 1)}
                </div>
                <p class="muted-sm" style="font-size:11px;margin:4px 0 0">${sc.description}</p>
            </article>`;
        })
        .join("");
}

function renderDca(res) {
    sState.dca = res;
    const t = themeColors();
    const s = res.summary || {};
    const ser = res.series || {};

    document.getElementById("dca-contributed").textContent = fmtCurrency(s.total_contributed);
    setOdometerText(document.getElementById("dca-median"), fmtCurrency(s.median_terminal));
    document.getElementById("dca-p10").textContent = fmtCurrency(s.p10_terminal);
    document.getElementById("dca-p90").textContent = fmtCurrency(s.p90_terminal);
    document.getElementById("dca-goal-badge").textContent = `Goal Odds ${fmtPct(s.prob_hit_goal, 0)}`;

    resetChart("dca", "dca-fan-chart", {
        type: "line",
        data: {
            labels: (ser.years || []).map((y) => `Yr ${y}`),
            datasets: [
                { label: "Strong Market (P90)", data: ser.p90, borderColor: t.bull, borderWidth: 1.4, borderDash: [3, 3], pointRadius: 0, fill: false, tension: 0.2 },
                { label: "Typical Outcome (Median)", data: ser.p50, borderColor: t.sky, backgroundColor: hexToRgba(t.sky, 0.14), borderWidth: 2.3, pointRadius: 0, fill: true, tension: 0.2 },
                { label: "Cautious Market (P10)", data: ser.p10, borderColor: "#e8a849", borderWidth: 1.5, borderDash: [3, 3], pointRadius: 0, fill: false, tension: 0.2 },
                { label: "Total Contributed", data: ser.contributed, borderColor: "#94a3b8", borderWidth: 1.4, pointRadius: 0, fill: false, tension: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10.5 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    callbacks: { label: (c) => `${c.dataset.label}: ${fmtCurrency(c.parsed.y)}` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, font: { family: MONO_FONT, size: 10.5 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtCurrency(v), font: { family: MONO_FONT, size: 10.5 } } },
            },
        },
    });
}

async function selectOrFetchSymbol(symbol, knownDatasetId = "") {
    if (knownDatasetId) {
        sState.dataset = knownDatasetId;
        await refreshPulse();
        return;
    }
    try {
        showToast(`Fetching live data for ${symbol}...`, "info", 2000);
        const res = await fetchLiveTicker(symbol, "auto", false);
        sState.dataset = res.dataset.id;
        showToast(`Loaded ${res.dataset.name} (${res.dataset.rows.toLocaleString()}d).`, "success");
        await refreshPulse();
    } catch (err) {
        showToast(err.message, "error");
    }
}

async function refreshPulse() {
    try {
        const start = eraStartDate(sState.era, sState.pulse?.metadata?.dataset_max_date);
        const data = await fetchSimplePulse({ dataset: sState.dataset, regime_mode: "returns_3", start_date: start });
        renderPulse(data);
    } catch (err) {
        showToast(`Market Weather error: ${err.message}`, "error");
    }
}

async function refreshPortfolioAndCrash() {
    try {
        const pfParams = {
            dataset: sState.dataset,
            regime_mode: "returns_3",
            portfolio_id: sState.activePortfolioId || "",
        };
        const [pf, cr, acct] = await Promise.all([
            fetchPortfolioOverview(pfParams),
            fetchPortfolioCrashTest(pfParams),
            fetchPortfolioAccounting(pfParams).catch(() => null),
        ]);
        renderSimplePortfolio(pf, cr);
        if (acct) renderSimpleAccounting(acct);
    } catch (err) {
        showToast(`Portfolio error: ${err.message}`, "error");
    }
}

function renderSimpleAccounting(acct) {
    const xray = acct.overlap_xray || {};
    const tx = acct.twr_xirr || {};
    const tlh = acct.tax_loss_harvesting || {};

    const gradeEl = document.getElementById("sp-xray-grade");
    if (gradeEl) gradeEl.textContent = `${xray.overlap_grade || "Clean"} · ${xray.overlap_score ?? 0}/100`;

    const alertsEl = document.getElementById("sp-xray-alerts");
    if (alertsEl) {
        const alerts = xray.duplicate_alerts || [];
        alertsEl.innerHTML = alerts.length
            ? alerts
                  .slice(0, 4)
                  .map((a) => `<div class="xray-alert-item"><span class="mono neu" style="font-weight:700">!</span><span>${a.message}</span></div>`)
                  .join("")
            : `<div class="muted-sm">No hidden single-stock overlap detected across your holdings.</div>`;
    }

    const secEl = document.getElementById("sp-xray-sectors");
    if (secEl) {
        secEl.innerHTML = (xray.sector_breakdown || [])
            .slice(0, 6)
            .map((s) => {
                const pct = Math.max(0, Math.min(100, (s.weight || 0) * 100));
                return `<div class="xray-sector-row">
                    <span class="muted-sm" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${s.sector}</span>
                    <div class="xray-bar-track"><div class="xray-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
                    <span class="mono" style="text-align:right">${pct.toFixed(1)}%</span>
                </div>`;
            })
            .join("");
    }

    const twrEl = document.getElementById("sp-twr-val");
    if (twrEl) {
        twrEl.textContent = fmtPct(tx.twr_annualized, 1, true);
        twrEl.className = `mini-val mono ${(tx.twr_annualized ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    const xirrEl = document.getElementById("sp-xirr-val");
    if (xirrEl) {
        xirrEl.textContent = fmtPct(tx.xirr_annualized, 1, true);
        xirrEl.className = `mini-val mono ${(tx.xirr_annualized ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    const savEl = document.getElementById("sp-tlh-savings");
    if (savEl) setOdometerText(savEl, fmtCurrency(tlh.estimated_tax_savings || 0));
    const cntEl = document.getElementById("sp-tlh-count");
    if (cntEl) cntEl.textContent = `${tlh.clear_count || 0} ready · ${tlh.wash_sale_blocked_count || 0} wash-risk`;

    const listEl = document.getElementById("sp-tlh-list");
    if (listEl) {
        const cands = tlh.candidates || [];
        listEl.innerHTML = cands.length
            ? cands
                  .map((c) => {
                      const cls = c.wash_sale_risk ? "tlh-pill tlh-pill-wash" : "tlh-pill tlh-pill-clear";
                      const lbl = c.wash_sale_risk ? `WASH RISK (${c.clear_date})` : "CLEAR TO HARVEST";
                      return `<div class="record-item">
                          <div>
                              <strong>${c.symbol}</strong> <span class="muted-sm">(${c.name})</span>
                              <div class="muted-sm" style="font-size:11px">Swap idea: <strong>${c.swap_partner}</strong> · ${c.tax_term}</div>
                          </div>
                          <div style="text-align:right">
                              <div class="mono pos" style="font-weight:700">Save ${fmtCurrency(c.estimated_tax_savings)}</div>
                              <span class="${cls}">${lbl}</span>
                          </div>
                      </div>`;
                  })
                  .join("")
            : `<div class="muted-sm">${tlh.summary || "All holdings are above cost basis — no tax-loss harvesting needed right now."}</div>`;
    }
}

async function runDca() {
    try {
        const res = await fetchPortfolioDcaPlan({
            dataset: sState.dataset,
            initial_capital: parseFloat(document.getElementById("dca-initial").value) || 100000,
            monthly_contribution: parseFloat(document.getElementById("dca-monthly").value) || 0,
            years: parseInt(document.getElementById("dca-years").value, 10) || 10,
            target_goal: parseFloat(document.getElementById("dca-goal").value) || 300000,
        });
        renderDca(res);
    } catch (err) {
        showToast(`Goal planner error: ${err.message}`, "error");
    }
}

async function refreshWatchlist() {
    try {
        const res = await fetchWatchlist();
        sState.watchlist = res.watchlist || [];
        renderPulseTape(sState.watchlist);
        renderWatchlistGrid(sState.watchlist);
    } catch (err) {
        showToast(`Watchlist error: ${err.message}`, "error");
    }
}

async function refreshAuthUi() {
    try {
        const me = await fetchAuthMe();
        sState.user = me.user || null;
        const btn = document.getElementById("simple-account-btn");
        const signedBox = document.getElementById("auth-signed-in-box");
        const form = document.getElementById("auth-form");
        if (sState.user) {
            btn.textContent = sState.user.display_name;
            signedBox.classList.remove("hidden");
            form.classList.add("hidden");
            document.getElementById("auth-user-name").textContent = sState.user.display_name;
            document.getElementById("auth-user-email").textContent = sState.user.email;
            document.getElementById("auth-user-ws").textContent = sState.user.workspace_id;
        } else {
            btn.textContent = "Sign In";
            signedBox.classList.add("hidden");
            form.classList.remove("hidden");
        }
    } catch {
        // ignore
    }
}

function switchSimpleTab(name) {
    playSwitchClick();
    sState.activeTab = name;
    document.querySelectorAll(".tab-btn").forEach((b) => {
        const act = b.getAttribute("data-stab") === name;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `spanel-${name}`));
    if (name === "pulse" && sState.pulse) {
        window.requestAnimationFrame(() => renderPulse(sState.pulse));
    }
    if (name === "portfolio" && !sState.portfolio) refreshPortfolioAndCrash();
    if (name === "planner" && !sState.dca) runDca();
}

function wireSimpleEvents() {
    simpleShader = new RegimeFluidShader("simple-regime-shader");

    document.querySelectorAll(".tab-btn").forEach((b) =>
        b.addEventListener("click", () => switchSimpleTab(b.getAttribute("data-stab")))
    );

    document.querySelectorAll("#simple-era-pills .era-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
            playSwitchClick();
            sState.era = pill.getAttribute("data-sera");
            document.querySelectorAll("#simple-era-pills .era-pill").forEach((p) => p.classList.toggle("active", p === pill));
            refreshPulse();
        });
    });

    // Theme toggle (Fey Quiet Luxury Dark <-> Swiss Monograph Light) + Living WebGL Shader + SFX
    const applyTheme = (name) => {
        const isLight = name === "light";
        document.body.classList.toggle("theme-light", isLight);
        localStorage.setItem("regime_theme", isLight ? "light" : "dark");
        document.getElementById("simple-theme-btn").textContent = isLight ? "Quiet Dark" : "Swiss Light";
        if (sState.pulse) renderPulse(sState.pulse);
        if (sState.dca) renderDca(sState.dca);
    };
    applyTheme(localStorage.getItem("regime_theme") || "dark");
    document.getElementById("simple-theme-btn").addEventListener("click", () => {
        playSwitchClick();
        applyTheme(document.body.classList.contains("theme-light") ? "dark" : "light");
    });

    const sSfxBtn = document.getElementById("simple-sfx-btn");
    const syncSimpleSfx = () => sSfxBtn?.classList.toggle("active", isSfxEnabled());
    syncSimpleSfx();
    sSfxBtn?.addEventListener("click", () => {
        const next = setSfxEnabled(!isSfxEnabled());
        syncSimpleSfx();
        showToast(next ? "Tactile hardware clicks enabled." : "Tactile hardware clicks muted.", "info", 1800);
    });

    const sAuraBtn = document.getElementById("simple-aura-btn");
    const applySimpleAura = (enabled) => {
        document.body.classList.toggle("regime-aura", enabled);
        sAuraBtn?.classList.toggle("active", enabled);
        simpleShader?.setEnabled(enabled);
        localStorage.setItem("regime_aura", enabled ? "on" : "off");
    };
    applySimpleAura(localStorage.getItem("regime_aura") !== "off");
    sAuraBtn?.addEventListener("click", () => {
        playSwitchClick();
        applySimpleAura(!document.body.classList.contains("regime-aura"));
    });

    // Search autocomplete
    const sWrap = document.getElementById("simple-search-wrap");
    const sIn = document.getElementById("simple-search-input");
    const sDrop = document.getElementById("simple-search-dropdown");
    const sRes = document.getElementById("simple-search-results");
    let timer = null;
    let items = [];

    const doSearch = async (q = "") => {
        try {
            const res = await searchTickers(q, 8);
            items = res.results || [];
            sRes.innerHTML = items
                .map(
                    (it) => `<button type="button" class="ticker-result-item" data-sres="${it.symbol}">
                        <div class="ticker-res-left">
                            <div class="ticker-res-top"><span class="ticker-res-sym">${it.symbol}</span><span class="ticker-res-type">${it.type}</span></div>
                            <div class="ticker-res-name">${it.name}</div>
                        </div>
                        <span class="ticker-res-action">View ↵</span>
                    </button>`
                )
                .join("");
            sRes.querySelectorAll("[data-sres]").forEach((el) =>
                el.addEventListener("mousedown", (e) => {
                    e.preventDefault();
                    sDrop.classList.add("hidden");
                    sIn.value = "";
                    switchSimpleTab("pulse");
                    selectOrFetchSymbol(el.getAttribute("data-sres"));
                })
            );
            sDrop.classList.remove("hidden");
        } catch {
            // ignore
        }
    };

    sIn.addEventListener("focus", () => doSearch(sIn.value.trim()));
    sIn.addEventListener("input", () => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => doSearch(sIn.value.trim()), 150);
    });
    document.getElementById("simple-search-form").addEventListener("submit", (e) => {
        e.preventDefault();
        const raw = sIn.value.trim();
        if (!raw) return doSearch("");
        sDrop.classList.add("hidden");
        sIn.value = "";
        switchSimpleTab("pulse");
        selectOrFetchSymbol(items[0]?.symbol && raw.includes(" ") ? items[0].symbol : raw);
    });
    document.querySelectorAll("[data-sq]").forEach((c) =>
        c.addEventListener("mousedown", (e) => {
            e.preventDefault();
            sDrop.classList.add("hidden");
            switchSimpleTab("pulse");
            selectOrFetchSymbol(c.getAttribute("data-sq"));
        })
    );
    document.addEventListener("click", (e) => {
        if (!sWrap.contains(e.target)) sDrop.classList.add("hidden");
    });

    document.getElementById("simple-briefings-btn")?.addEventListener("click", () => {
        playSwitchClick();
        openBriefingsModal({
            dataset: sState.dataset,
            portfolioId: sState.activePortfolioId || "",
            surface: "guided",
            initialTab: "briefings",
        });
    });
    document.getElementById("sp-share-btn")?.addEventListener("click", () => {
        playSwitchClick();
        openBriefingsModal({
            dataset: sState.dataset,
            portfolioId: sState.activePortfolioId || "",
            surface: "guided",
            initialTab: "shares",
        });
    });

    // Portfolio Switcher, Blank Portfolio Creator, Cash Editor & Direct Add Holding with Live Autocomplete
    document.getElementById("sp-portfolio-select")?.addEventListener("change", (e) => {
        sState.activePortfolioId = parseInt(e.target.value, 10) || null;
        refreshPortfolioAndCrash();
    });

    document.getElementById("sp-new-pf-btn")?.addEventListener("click", async () => {
        const count = (sState.portfolio?.portfolios?.length || 1) + 1;
        const name = `My Portfolio #${count}`;
        try {
            playSwitchClick();
            const res = await createUserPortfolio({
                name,
                initial_capital: 25000,
                template_id: "empty",
            });
            sState.activePortfolioId = res.portfolio?.id || null;
            showToast(`Created "${name}" ($25,000 cash) — type any ticker below to add holdings!`, "success");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("sp-del-pf-btn")?.addEventListener("click", async () => {
        if (!sState.activePortfolioId) return;
        try {
            playSwitchClick();
            await deleteUserPortfolio(sState.activePortfolioId);
            sState.activePortfolioId = null;
            showToast("Deleted portfolio.", "info");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("sp-cash-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const cashVal = parseFloat(document.getElementById("sp-cash-input")?.value);
        if (Number.isNaN(cashVal) || cashVal < 0) return;
        try {
            await upsertPortfolioPosition({
                dataset: sState.dataset,
                regime_mode: "returns_3",
                portfolio_id: sState.activePortfolioId || "",
                cash: cashVal,
            });
            showToast(`Updated cash balance to ${fmtCurrency(cashVal)}.`, "success");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    const spSymWrap = document.getElementById("sp-symbol-wrap");
    const spSymIn = document.getElementById("sp-pos-symbol");
    const spSymDrop = document.getElementById("sp-symbol-dropdown");
    const spSymRes = document.getElementById("sp-symbol-results");
    let spSymTimer = null;
    const doSpTickerSearch = async (q = "") => {
        if (!spSymDrop || !spSymRes) return;
        try {
            const res = await searchTickers(q, 8);
            const list = res.results || [];
            spSymRes.innerHTML = list
                .map(
                    (it) => `<button type="button" class="ticker-result-item" data-sp-pick="${it.symbol}">
                        <div class="ticker-res-left">
                            <div class="ticker-res-top"><span class="ticker-res-sym">${it.symbol}</span><span class="ticker-res-type">${it.type}</span></div>
                            <div class="ticker-res-name">${it.name}</div>
                        </div>
                        <span class="ticker-res-action">Pick</span>
                    </button>`
                )
                .join("");
            spSymRes.querySelectorAll("[data-sp-pick]").forEach((el) => {
                el.addEventListener("mousedown", (e) => {
                    e.preventDefault();
                    if (spSymIn) spSymIn.value = el.getAttribute("data-sp-pick");
                    spSymDrop.classList.add("hidden");
                    document.getElementById("sp-pos-shares")?.focus();
                });
            });
            spSymDrop.classList.remove("hidden");
        } catch {
            // ignore
        }
    };
    spSymIn?.addEventListener("focus", () => doSpTickerSearch(spSymIn.value.trim()));
    spSymIn?.addEventListener("input", () => {
        window.clearTimeout(spSymTimer);
        spSymTimer = window.setTimeout(() => doSpTickerSearch(spSymIn.value.trim()), 150);
    });
    document.querySelectorAll("[data-sp-quick]").forEach((chip) => {
        chip.addEventListener("mousedown", (e) => {
            e.preventDefault();
            if (spSymIn) spSymIn.value = chip.getAttribute("data-sp-quick");
            spSymDrop?.classList.add("hidden");
            document.getElementById("sp-pos-shares")?.focus();
        });
    });
    document.addEventListener("click", (e) => {
        if (spSymWrap && !spSymWrap.contains(e.target)) spSymDrop?.classList.add("hidden");
    });

    document.getElementById("sp-add-holding-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const rawSym = (spSymIn?.value || "").trim();
        const shares = parseFloat(document.getElementById("sp-pos-shares")?.value);
        const costRaw = document.getElementById("sp-pos-cost")?.value;
        const avgCost = costRaw ? parseFloat(costRaw) : null;
        if (!rawSym || Number.isNaN(shares) || shares <= 0) {
            showToast("Enter a ticker symbol and positive share count.", "error");
            return;
        }
        const addBtn = document.getElementById("sp-add-pos-btn");
        if (addBtn) {
            addBtn.disabled = true;
            addBtn.textContent = "Adding...";
        }
        try {
            playSwitchClick();
            await upsertPortfolioPosition({
                dataset: sState.dataset,
                regime_mode: "returns_3",
                portfolio_id: sState.activePortfolioId || "",
                symbol: rawSym,
                shares,
                avg_cost: avgCost,
            });
            if (spSymIn) spSymIn.value = "";
            document.getElementById("sp-pos-shares").value = "";
            document.getElementById("sp-pos-cost").value = "";
            spSymDrop?.classList.add("hidden");
            showToast(`Added ${rawSym.toUpperCase()} (${shares} sh) to portfolio!`, "success");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        } finally {
            if (addBtn) {
                addBtn.disabled = false;
                addBtn.textContent = "+ Add Holding";
            }
        }
    });

    // Portfolio Rebalance & CSV Import
    document.getElementById("sp-rebalance-btn").addEventListener("click", async () => {
        try {
            const res = await executePortfolioRebalance({
                dataset: sState.dataset,
                regime_mode: "returns_3",
                portfolio_id: sState.activePortfolioId || "",
            });
            showToast(res.executed ? `Rebalanced ${res.orders_filled} holdings cleanly!` : res.reason, "success");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    const csvModal = document.getElementById("broker-csv-modal");
    document.getElementById("sp-import-csv-btn").addEventListener("click", () => csvModal.classList.remove("hidden"));
    document.getElementById("close-broker-csv").addEventListener("click", () => csvModal.classList.add("hidden"));
    document.getElementById("cancel-broker-csv").addEventListener("click", () => csvModal.classList.add("hidden"));
    document.getElementById("confirm-broker-csv").addEventListener("click", async () => {
        const txt = document.getElementById("broker-csv-textarea").value.trim();
        if (!txt) return;
        try {
            const res = await importPortfolioCsv({
                csv_text: txt,
                dataset: sState.dataset,
                portfolio_id: sState.activePortfolioId || "",
            });
            csvModal.classList.add("hidden");
            document.getElementById("broker-csv-textarea").value = "";
            showToast(`Imported ${res.imported_count} holdings (${res.imported_symbols.join(", ")}).`, "success");
            await refreshPortfolioAndCrash();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    // DCA Tactile Preset Pads & Steppers (Zero Range Drag Bars)
    const dcaM = document.getElementById("dca-monthly");
    const dcaY = document.getElementById("dca-years");
    const setDcaMonthly = (val) => {
        const clamped = Math.max(0, Math.min(10000, Math.round(Number(val) || 0)));
        if (dcaM) dcaM.value = String(clamped);
        document.getElementById("dca-monthly-readout").textContent = `${fmtCurrency(clamped)} / mo`;
        document.querySelectorAll("#dca-monthly-pads [data-dcam]").forEach((b) => {
            b.classList.toggle("active", Number(b.getAttribute("data-dcam")) === clamped);
        });
        playDetentClick(1500);
    };
    const setDcaYears = (val) => {
        const clamped = Math.max(3, Math.min(35, Math.round(Number(val) || 10)));
        if (dcaY) dcaY.value = String(clamped);
        document.getElementById("dca-years-readout").textContent = `${clamped} years`;
        document.querySelectorAll("#dca-years-pads [data-dcay]").forEach((b) => {
            b.classList.toggle("active", Number(b.getAttribute("data-dcay")) === clamped);
        });
        playDetentClick(1700);
    };
    document.querySelectorAll("#dca-monthly-pads [data-dcam]").forEach((b) =>
        b.addEventListener("click", () => setDcaMonthly(b.getAttribute("data-dcam")))
    );
    document.getElementById("dca-monthly-dec")?.addEventListener("click", () => setDcaMonthly((Number(dcaM?.value) || 0) - 100));
    document.getElementById("dca-monthly-inc")?.addEventListener("click", () => setDcaMonthly((Number(dcaM?.value) || 0) + 100));
    document.querySelectorAll("#dca-years-pads [data-dcay]").forEach((b) =>
        b.addEventListener("click", () => setDcaYears(b.getAttribute("data-dcay")))
    );
    document.getElementById("dca-years-dec")?.addEventListener("click", () => setDcaYears((Number(dcaY?.value) || 10) - 1));
    document.getElementById("dca-years-inc")?.addEventListener("click", () => setDcaYears((Number(dcaY?.value) || 10) + 1));
    document.getElementById("dca-form").addEventListener("submit", (e) => {
        e.preventDefault();
        runDca();
    });

    // Watchlist pin
    document.getElementById("wl-add-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        const inp = document.getElementById("wl-add-input");
        const sym = inp.value.trim();
        if (!sym) return;
        try {
            const res = await addWatchlistSymbol({ symbol: sym });
            inp.value = "";
            sState.watchlist = res.watchlist || [];
            renderPulseTape(sState.watchlist);
            renderWatchlistGrid(sState.watchlist);
            showToast(`Pinned ${sym.toUpperCase()} to watchlist.`, "success");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    // Account modal
    const authModal = document.getElementById("auth-modal");
    document.getElementById("simple-account-btn").addEventListener("click", () => authModal.classList.remove("hidden"));
    document.getElementById("close-auth-modal").addEventListener("click", () => authModal.classList.add("hidden"));
    authModal.addEventListener("click", (e) => { if (e.target === authModal) authModal.classList.add("hidden"); });

    document.querySelectorAll("#auth-mode-tabs .seg-btn").forEach((b) => {
        b.addEventListener("click", () => {
            sState.authMode = b.getAttribute("data-amode");
            document.querySelectorAll("#auth-mode-tabs .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
            document.getElementById("auth-name-field").classList.toggle("hidden", sState.authMode !== "register");
            document.getElementById("auth-submit-btn").textContent = sState.authMode === "register" ? "Create Private Account" : "Sign In";
        });
    });

    document.getElementById("auth-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        const email = document.getElementById("auth-email-input").value.trim();
        const password = document.getElementById("auth-pass-input").value;
        const display_name = document.getElementById("auth-name-input").value.trim();
        try {
            if (sState.authMode === "register") {
                await registerUser({ email, password, display_name });
                showToast("Account created! Switched to your private workspace.", "success");
            } else {
                await loginUser({ email, password });
                showToast("Signed in to your private workspace.", "success");
            }
            authModal.classList.add("hidden");
            sState.activePortfolioId = null;
            await refreshAuthUi();
            await Promise.all([refreshWatchlist(), refreshPortfolioAndCrash()]);
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("auth-logout-btn").addEventListener("click", async () => {
        await logoutUser();
        authModal.classList.add("hidden");
        sState.activePortfolioId = null;
        showToast("Signed out — returned to public guest workspace.", "info");
        await refreshAuthUi();
        await Promise.all([refreshWatchlist(), refreshPortfolioAndCrash()]);
    });

    // v12.5 One-Click Real Corporate Dividend Auto-Sync
    document.getElementById("sp-sync-div-btn")?.addEventListener("click", async () => {
        const btn = document.getElementById("sp-sync-div-btn");
        if (btn) {
            btn.disabled = true;
            btn.textContent = "Syncing...";
        }
        try {
            const res = await syncPortfolioDividends({
                portfolio_id: sState.activePortfolioId || "",
                lookback_days: 365,
            });
            await refreshPortfolioAndCrash();
            const msg = res.synced_count
                ? `Synced ${res.synced_count} real dividends (${fmtCurrency(res.total_dividend_cash)}).`
                : `Dividends already up to date (${res.skipped_duplicates || 0} logged).`;
            showToast(msg, "success");
        } catch (err) {
            showToast(`Dividend sync failed: ${err.message}`, "error");
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.textContent = "Sync Dividends";
            }
        }
    });

    // v13.5 Guided Groq-Powered Streaming AI Copilot Drawer
    const sCopilotDrawer = document.getElementById("simple-copilot-drawer");
    const sCopilotFeed = document.getElementById("simple-copilot-feed");
    const sCopilotInput = document.getElementById("simple-copilot-input");
    const sendSimpleCopilot = async (q) => {
        const text = String(q || "").trim();
        if (!text) return;
        const btn = document.getElementById("simple-copilot-send-btn");
        if (btn) {
            btn.disabled = true;
            btn.textContent = "…";
        }
        if (sCopilotInput) sCopilotInput.value = "";
        try {
            await runStreamingCopilotTurn({
                feedEl: sCopilotFeed,
                query: text,
                payload: {
                    dataset: sState.dataset || "sp500",
                    regime_mode: "returns_3",
                    portfolio_id: sState.activePortfolioId || "",
                    surface: "guided",
                },
            });
        } finally {
            if (btn) {
                btn.disabled = false;
                btn.textContent = "Ask";
            }
        }
    };
    document.getElementById("simple-copilot-btn")?.addEventListener("click", () => {
        sCopilotDrawer?.classList.remove("hidden");
        sCopilotInput?.focus();
    });
    document.getElementById("close-simple-copilot-btn")?.addEventListener("click", () => {
        sCopilotDrawer?.classList.add("hidden");
    });
    document.getElementById("simple-copilot-form")?.addEventListener("submit", (e) => {
        e.preventDefault();
        sendSimpleCopilot(sCopilotInput?.value);
    });
    document.querySelectorAll(".simple-copilot-chip").forEach((chip) => {
        chip.addEventListener("click", () => sendSimpleCopilot(chip.getAttribute("data-sq-prompt")));
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
        if (e.key === "Escape") sDrop.classList.add("hidden");
        if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
        if (e.key === "/") { e.preventDefault(); sIn.focus(); }
        else if (e.key === "1") switchSimpleTab("pulse");
        else if (e.key === "2") switchSimpleTab("portfolio");
        else if (e.key === "3") switchSimpleTab("planner");
        else if (e.key === "4") switchSimpleTab("watchlist");
    });
}

document.addEventListener("DOMContentLoaded", async () => {
    initPwa();
    wireSimpleEvents();
    checkAndRenderSharedSnapshot();
    hydrateFredMacroStrip("simple-fred-strip");
    await refreshAuthUi();
    await Promise.all([refreshPulse(), refreshWatchlist(), refreshPortfolioAndCrash()]);
});
