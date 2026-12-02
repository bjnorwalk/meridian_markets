/**
 * charts.js
 * ---------
 * Institutional dark-themed Chart.js renderers for:
 *  1. Historical Price & Regime-Colored Segment Chart (+ Drawdown / 20D Vol modes)
 *  2. Per-Regime Mean Daily Return & Volatility Profile
 *  3. N-Step Probability Convergence Trajectory (with stationary dashed baselines)
 *  4. Monte Carlo Price Fan Chart (P5-P95, P10-P90, P25-P75 + sample paths)
 *  5. Monte Carlo Terminal Return Histogram
 *  6. Walk-Forward Backtest Equity Curve & Underwater Drawdown Comparison
 */

import { fmtCurrency, fmtNum, hexToRgba } from "./api.js";

const instances = {};

const MONO_FONT = '"JetBrains Mono", ui-monospace, Consolas, monospace';

function themeStyle() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        grid: isLight ? "rgba(15, 18, 24, 0.075)" : "rgba(216, 228, 245, 0.065)",
        tick: isLight ? "#475569" : "#7e8a9c",
        tooltip: {
            backgroundColor: isLight ? "rgba(251, 250, 247, 0.97)" : "rgba(7, 9, 13, 0.96)",
            borderColor: isLight ? "rgba(15, 18, 24, 0.25)" : "rgba(216, 228, 245, 0.28)",
            borderWidth: 1,
            cornerRadius: 2,
            titleColor: isLight ? "#101318" : "#eef2f7",
            bodyColor: isLight ? "#37404e" : "#cbd5e1",
            padding: 10,
            titleFont: { family: MONO_FONT, size: 11 },
            bodyFont: { family: MONO_FONT, size: 11 },
        },
        entropyLine: isLight ? "#101318" : "#e2e8f0",
        samplePath: isLight ? "rgba(15, 18, 24, 0.11)" : "rgba(216, 228, 245, 0.1)",
    };
}

export function getPriceChartInstance() {
    return instances.priceHistory || null;
}

function resetChart(key, canvasId, config) {
    if (instances[key]) {
        instances[key].destroy();
    }
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    instances[key] = new Chart(canvas.getContext("2d"), config);
    return instances[key];
}

export function renderPriceHistoryChart(data, viewMode = "price") {
    const ts = themeStyle();
    const GRID_COLOR = ts.grid;
    const TICK_COLOR = ts.tick;
    const BASE_TOOLTIP = ts.tooltip;
    const history = data.history || {};
    const states = data.states || [];
    const dates = history.dates || [];
    const prices = history.prices || [];
    const drawdowns = history.drawdown_pct || [];
    const rollingVol = history.rolling_vol_pct || [];
    const stateIndices = history.state_indices || [];

    const stateColors = states.map((s) => s.color);
    let datasets = [];
    let yTickCb = (v) => fmtNum(v, 0);

    if (viewMode === "price") {
        datasets = [
            {
                label: data.dataset?.name || "Close",
                data: prices,
                borderWidth: 2,
                pointRadius: 0,
                pointHoverRadius: 4,
                tension: 0.08,
                fill: {
                    target: "origin",
                    above: "rgba(56, 189, 248, 0.06)",
                },
                segment: {
                    borderColor: (ctx) => {
                        const idx = stateIndices[ctx.p1DataIndex];
                        return stateColors[idx] || "#38bdf8";
                    },
                },
                borderColor: "#38bdf8",
            },
        ];
    } else if (viewMode === "drawdown") {
        yTickCb = (v) => `${Number(v).toFixed(0)}%`;
        datasets = [
            {
                label: "Drawdown %",
                data: drawdowns,
                borderColor: "#f43f5e",
                backgroundColor: "rgba(244, 63, 94, 0.18)",
                borderWidth: 1.6,
                pointRadius: 0,
                fill: true,
                tension: 0.1,
            },
        ];
    } else if (viewMode === "hmm_probs" && Array.isArray(history.filtered_probs)) {
        yTickCb = (v) => `${Number(v).toFixed(0)}%`;
        datasets = states.map((st, idx) => ({
            label: `${st.short_name} P(t)`,
            data: history.filtered_probs.map((row) => Number(((row[idx] || 0) * 100).toFixed(1))),
            borderColor: st.color,
            backgroundColor: hexToRgba(st.color, 0.32),
            borderWidth: 1.4,
            pointRadius: 0,
            fill: true,
            stack: "probs",
            tension: 0.15,
        }));
        if (Array.isArray(history.entropy)) {
            datasets.push({
                label: "Entropy (Uncertainty %)",
                data: history.entropy.map((h) => Number((h * 100).toFixed(1))),
                borderColor: "#f8fafc",
                borderWidth: 1.4,
                borderDash: [4, 3],
                pointRadius: 0,
                fill: false,
                tension: 0.15,
            });
        }
    } else {
        yTickCb = (v) => `${Number(v).toFixed(0)}%`;
        const medianLine = dates.map(() => Number(((data.metadata?.vol_median || 0.15) * 100).toFixed(2)));
        datasets = [
            {
                label: "20D Annualized Vol %",
                data: rollingVol,
                borderColor: "#38bdf8",
                backgroundColor: "rgba(56, 189, 248, 0.12)",
                borderWidth: 1.7,
                pointRadius: 0,
                fill: true,
                tension: 0.12,
            },
            {
                label: "Window Median Vol",
                data: medianLine,
                borderColor: "rgba(245, 158, 11, 0.75)",
                borderWidth: 1.2,
                borderDash: [5, 4],
                pointRadius: 0,
                fill: false,
            },
        ];
    }

    const isStackedHmm = viewMode === "hmm_probs" && Array.isArray(history.filtered_probs);
    resetChart("priceHistory", "price-history-chart", {
        type: "line",
        data: { labels: dates, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    display: viewMode === "volatility" || isStackedHmm,
                    labels: { color: TICK_COLOR, font: { family: MONO_FONT, size: 10.5 } },
                },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        afterBody: (items) => {
                            const idx = items[0]?.dataIndex;
                            if (idx === undefined) return "";
                            const st = states[stateIndices[idx]];
                            const ret = history.returns_pct?.[idx];
                            const dd = drawdowns[idx];
                            const ent = history.entropy?.[idx];
                            const lines = [
                                `Regime: ${st ? st.name : "--"}`,
                                `Daily Ret: ${ret >= 0 ? "+" : ""}${Number(ret).toFixed(2)}%`,
                                `Drawdown: ${Number(dd).toFixed(2)}%`,
                            ];
                            if (ent !== undefined && ent !== null) {
                                lines.push(`Causal Entropy: ${(Number(ent) * 100).toFixed(1)}%`);
                            }
                            return lines;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR, drawTicks: false },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 9, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    stacked: false,
                    min: isStackedHmm ? 0 : undefined,
                    max: isStackedHmm ? 100 : undefined,
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, callback: yTickCb, font: { family: MONO_FONT, size: 10.5 } },
                },
            },
        },
    });
}

export function renderRollingPersistenceChart(data) {
    const { grid: GRID_COLOR, tick: TICK_COLOR, tooltip: BASE_TOOLTIP } = themeStyle();
    const rp = data.rolling_persistence || {};
    const dates = rp.dates || [];
    const avgP = (rp.avg_persistence || []).map((v) => Number((v * 100).toFixed(1)));
    const gap = (rp.spectral_gap || []).map((v) => Number((v * 100).toFixed(1)));

    const badge = document.getElementById("rolling-window-badge");
    if (badge && rp.window) badge.textContent = `${rp.window}d Rolling`;

    resetChart("rollingPersistence", "rolling-persistence-chart", {
        type: "line",
        data: {
            labels: dates,
            datasets: [
                {
                    label: "Mean Self-Persistence (%)",
                    data: avgP,
                    borderColor: "#10b981",
                    backgroundColor: "rgba(16, 185, 129, 0.12)",
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.18,
                },
                {
                    label: "Spectral Gap (%)",
                    data: gap,
                    borderColor: "#38bdf8",
                    borderWidth: 1.8,
                    borderDash: [4, 3],
                    pointRadius: 0,
                    fill: false,
                    tension: 0.18,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: TICK_COLOR, font: { family: MONO_FONT, size: 10.5 } } },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(1)}%`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: GRID_COLOR },
                    ticks: {
                        color: TICK_COLOR,
                        callback: (v) => `${v}%`,
                        font: { family: MONO_FONT, size: 10.5 },
                    },
                },
            },
        },
    });
}

export function renderRegimeProfileChart(data) {
    const { grid: GRID_COLOR, tick: TICK_COLOR, tooltip: BASE_TOOLTIP } = themeStyle();
    const stats = data.regime_stats || [];
    resetChart("regimeProfile", "regime-profile-chart", {
        type: "bar",
        data: {
            labels: stats.map((s) => s.short_name),
            datasets: [
                {
                    label: "Mean Daily Return (%)",
                    data: stats.map((s) => Number((s.mean_daily_return * 100).toFixed(3))),
                    backgroundColor: stats.map((s) => hexToRgba(s.color, 0.8)),
                    borderColor: stats.map((s) => s.color),
                    borderWidth: 1,
                    borderRadius: 4,
                },
                {
                    label: "Daily Volatility (%)",
                    data: stats.map((s) => Number((s.daily_volatility * 100).toFixed(3))),
                    backgroundColor: "rgba(148, 163, 184, 0.25)",
                    borderColor: "rgba(148, 163, 184, 0.65)",
                    borderWidth: 1,
                    borderRadius: 4,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: TICK_COLOR, font: { family: MONO_FONT, size: 11 } } },
                tooltip: BASE_TOOLTIP,
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: TICK_COLOR, font: { family: MONO_FONT, size: 11 } },
                },
                y: {
                    grid: { color: GRID_COLOR },
                    ticks: {
                        color: TICK_COLOR,
                        callback: (v) => `${Number(v).toFixed(1)}%`,
                        font: { family: MONO_FONT, size: 10.5 },
                    },
                },
            },
        },
    });
}

export function renderConvergenceChart(trajectory, states) {
    const { grid: GRID_COLOR, tick: TICK_COLOR, tooltip: BASE_TOOLTIP } = themeStyle();
    const steps = trajectory.steps || [];
    const series = trajectory.series || {};
    const stationary = trajectory.stationary || {};
    const datasets = [];

    states.forEach((st) => {
        const vals = (series[st.name] || []).map((v) => Number((v * 100).toFixed(2)));
        datasets.push({
            label: st.name,
            data: vals,
            borderColor: st.color,
            backgroundColor: hexToRgba(st.color, 0.12),
            borderWidth: 2.2,
            pointRadius: steps.length <= 25 ? 2.5 : 0,
            tension: 0.25,
        });
        const piVal = Number(((stationary[st.name] || 0) * 100).toFixed(2));
        datasets.push({
            label: `${st.short_name} π`,
            data: steps.map(() => piVal),
            borderColor: hexToRgba(st.color, 0.42),
            borderWidth: 1.1,
            borderDash: [4, 4],
            pointRadius: 0,
        });
    });

    resetChart("convergence", "convergence-chart", {
        type: "line",
        data: {
            labels: steps.map((k) => `t+${k}`),
            datasets,
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    labels: {
                        color: TICK_COLOR,
                        font: { family: MONO_FONT, size: 10.5 },
                        filter: (item) => !item.text.endsWith(" π"),
                    },
                },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(1)}%`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: GRID_COLOR },
                    ticks: {
                        color: TICK_COLOR,
                        callback: (v) => `${v}%`,
                        font: { family: MONO_FONT, size: 10.5 },
                    },
                },
            },
        },
    });
}

export function renderMonteCarloCharts(mc) {
    const { grid: GRID_COLOR, tick: TICK_COLOR, tooltip: BASE_TOOLTIP, samplePath } = themeStyle();
    const labels = (mc.days || []).map((d) => (d === 0 ? "Now" : `D+${d}`));
    const b = mc.bands || {};
    const datasets = [
        // Outer P5 - P95 band
        {
            label: "P95",
            data: b.p95,
            borderColor: "rgba(56, 189, 248, 0.18)",
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
            tension: 0.15,
        },
        {
            label: "P5-P95 Band",
            data: b.p5,
            borderColor: "rgba(56, 189, 248, 0.18)",
            backgroundColor: "rgba(56, 189, 248, 0.08)",
            borderWidth: 1,
            pointRadius: 0,
            fill: "-1",
            tension: 0.15,
        },
        // Middle P10 - P90 band
        {
            label: "P90",
            data: b.p90,
            borderColor: "rgba(56, 189, 248, 0.32)",
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
            tension: 0.15,
        },
        {
            label: "P10-P90 Band",
            data: b.p10,
            borderColor: "rgba(56, 189, 248, 0.32)",
            backgroundColor: "rgba(56, 189, 248, 0.12)",
            borderWidth: 1,
            pointRadius: 0,
            fill: "-1",
            tension: 0.15,
        },
        // Inner P25 - P75 band
        {
            label: "P75",
            data: b.p75,
            borderColor: "rgba(16, 185, 129, 0.45)",
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
            tension: 0.15,
        },
        {
            label: "P25-P75 Core",
            data: b.p25,
            borderColor: "rgba(16, 185, 129, 0.45)",
            backgroundColor: "rgba(16, 185, 129, 0.16)",
            borderWidth: 1,
            pointRadius: 0,
            fill: "-1",
            tension: 0.15,
        },
    ];

    // Subtle sample paths for stochastic texture
    (mc.sample_paths || []).slice(0, 8).forEach((path, idx) => {
        datasets.push({
            label: `Sample ${idx + 1}`,
            data: path,
            borderColor: "rgba(226, 232, 240, 0.12)",
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
            tension: 0.05,
        });
    });

    // Crisp Median Trajectory on top
    datasets.push({
        label: "Median (P50)",
        data: b.p50,
        borderColor: "#10b981",
        borderWidth: 2.5,
        pointRadius: 0,
        fill: false,
        tension: 0.15,
    });

    // Initial Price Reference Line
    datasets.push({
        label: "Current Close",
        data: labels.map(() => mc.initial_price),
        borderColor: "rgba(245, 158, 11, 0.65)",
        borderWidth: 1.2,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: false,
    });

    resetChart("mcFan", "montecarlo-fan-chart", {
        type: "line",
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: {
                    labels: {
                        color: TICK_COLOR,
                        font: { family: MONO_FONT, size: 10.5 },
                        filter: (item) =>
                            ["Median (P50)", "P25-P75 Core", "P10-P90 Band", "Current Close"].includes(item.text),
                    },
                },
                tooltip: {
                    ...BASE_TOOLTIP,
                    filter: (item) =>
                        ["P90", "P75", "Median (P50)", "P25-P75 Core", "P10-P90 Band"].includes(item.dataset.label),
                    callbacks: {
                        label: (ctx) => {
                            const mapName = {
                                "P25-P75 Core": "P25",
                                "P10-P90 Band": "P10",
                            };
                            const name = mapName[ctx.dataset.label] || ctx.dataset.label;
                            return `${name}: ${fmtNum(ctx.parsed.y, 2)}`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 10, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, callback: (v) => fmtNum(v, 0), font: { family: MONO_FONT, size: 10.5 } },
                },
            },
        },
    });

    // Terminal Return Distribution Histogram
    const hist = mc.histogram || [];
    resetChart("mcHist", "montecarlo-hist-chart", {
        type: "bar",
        data: {
            labels: hist.map((bin) => `${bin.mid >= 0 ? "+" : ""}${bin.mid.toFixed(1)}%`),
            datasets: [
                {
                    label: "Paths",
                    data: hist.map((bin) => bin.count),
                    backgroundColor: hist.map((bin) =>
                        bin.mid >= 0 ? "rgba(16, 185, 129, 0.72)" : "rgba(244, 63, 94, 0.72)"
                    ),
                    borderRadius: 3,
                    barPercentage: 0.94,
                    categoryPercentage: 0.94,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        title: (items) => {
                            const bin = hist[items[0].dataIndex];
                            return `Return: ${bin.low.toFixed(1)}% to ${bin.high.toFixed(1)}%`;
                        },
                        label: (ctx) => `${ctx.parsed.y} simulated paths`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { display: false },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 7, font: { family: MONO_FONT, size: 10 } },
                },
                y: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, font: { family: MONO_FONT, size: 10.5 } },
                },
            },
        },
    });
}

export function renderBacktestCharts(bt) {
    const { grid: GRID_COLOR, tick: TICK_COLOR, tooltip: BASE_TOOLTIP } = themeStyle();
    const s = bt.series || {};
    const dates = s.dates || [];

    resetChart("btEquity", "backtest-equity-chart", {
        type: "line",
        data: {
            labels: dates,
            datasets: [
                {
                    label: "Markov Regime Strategy",
                    data: s.strategy_equity,
                    borderColor: "#10b981",
                    backgroundColor: "rgba(16, 185, 129, 0.1)",
                    borderWidth: 2.2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
                {
                    label: "Buy & Hold Benchmark",
                    data: s.benchmark_equity,
                    borderColor: "#94a3b8",
                    borderWidth: 1.7,
                    borderDash: [4, 3],
                    pointRadius: 0,
                    fill: false,
                    tension: 0.08,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: TICK_COLOR, font: { family: MONO_FONT, size: 11 } } },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${fmtCurrency(ctx.parsed.y)}`,
                        afterBody: (items) => {
                            const idx = items[0]?.dataIndex;
                            if (idx === undefined) return "";
                            return `Target Equity Exposure: ${s.exposure?.[idx] ?? 0}%`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    grid: { color: GRID_COLOR },
                    ticks: {
                        color: TICK_COLOR,
                        callback: (v) => fmtCurrency(v),
                        font: { family: MONO_FONT, size: 10.5 },
                    },
                },
            },
        },
    });

    resetChart("btDrawdown", "backtest-dd-chart", {
        type: "line",
        data: {
            labels: dates,
            datasets: [
                {
                    label: "Strategy Drawdown",
                    data: s.strategy_drawdown,
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.16)",
                    borderWidth: 1.7,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
                {
                    label: "Buy & Hold Drawdown",
                    data: s.benchmark_drawdown,
                    borderColor: "#f43f5e",
                    backgroundColor: "rgba(244, 63, 94, 0.12)",
                    borderWidth: 1.4,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: TICK_COLOR, font: { family: MONO_FONT, size: 10.5 } } },
                tooltip: {
                    ...BASE_TOOLTIP,
                    callbacks: {
                        label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)}%`,
                    },
                },
            },
            scales: {
                x: {
                    grid: { color: GRID_COLOR },
                    ticks: { color: TICK_COLOR, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } },
                },
                y: {
                    max: 0,
                    grid: { color: GRID_COLOR },
                    ticks: {
                        color: TICK_COLOR,
                        callback: (v) => `${Number(v).toFixed(0)}%`,
                        font: { family: MONO_FONT, size: 10.5 },
                    },
                },
            },
        },
    });
}
