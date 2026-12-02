/**
 * portfolioAndStress.js
 * ---------------------
 * Phase 3 renderers:
 * - Multi-Asset Portfolio Equity Curve & Stacked Allocation Weights Chart
 * - Robustness 2D Sharpe Sensitivity Heatmap & Permutation/DSR Verdict Card
 * - Scenario Shock Monte Carlo Overlay Chart (Shocked vs Baseline)
 */

import { fmtCurrency, fmtNum, fmtPct, hexToRgba } from "./api.js";

const subCharts = {};
const GRID_COLOR = "rgba(148, 163, 184, 0.09)";
const MONO_FONT = '"JetBrains Mono", ui-monospace, Consolas, monospace';

function getThemeColors() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        tick: isLight ? "#475569" : "#8b9bb0",
        grid: isLight ? "rgba(15, 23, 42, 0.08)" : GRID_COLOR,
        tipBg: isLight ? "rgba(255, 255, 255, 0.96)" : "rgba(10, 15, 22, 0.96)",
        tipTitle: isLight ? "#0f172a" : "#f8fafc",
        tipBody: isLight ? "#334155" : "#cbd5e1",
    };
}

function resetSubChart(key, canvasId, config) {
    if (subCharts[key]) subCharts[key].destroy();
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    subCharts[key] = new Chart(canvas.getContext("2d"), config);
    return subCharts[key];
}

export function renderPortfolioResults(res) {
    const t = getThemeColors();
    const s = res.series || {};
    const m = res.metrics || {};
    const cfg = res.config || {};

    const labelEl = document.getElementById("port-oos-label");
    if (labelEl) {
        labelEl.textContent = `OOS ${cfg.oos_start} → ${cfg.oos_end} (${cfg.oos_days}d · Engine: ${cfg.engine}${cfg.vol_target ? ` · VolTarget ${(cfg.vol_target * 100).toFixed(0)}%` : ""})`;
    }

    resetSubChart("portEq", "portfolio-equity-chart", {
        type: "line",
        data: {
            labels: s.dates || [],
            datasets: [
                {
                    label: "Regime Portfolio",
                    data: s.strategy_equity,
                    borderColor: "#10b981",
                    backgroundColor: "rgba(16, 185, 129, 0.12)",
                    borderWidth: 2.2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
                {
                    label: "Equal-Weight Basket",
                    data: s.equal_weight_equity,
                    borderColor: "#38bdf8",
                    borderWidth: 1.6,
                    borderDash: [4, 3],
                    pointRadius: 0,
                    fill: false,
                    tension: 0.08,
                },
                {
                    label: "60/40 Benchmark",
                    data: s.benchmark_6040_equity,
                    borderColor: "#94a3b8",
                    borderWidth: 1.4,
                    borderDash: [2, 3],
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
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10.5 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    borderColor: "rgba(148,163,184,0.28)",
                    borderWidth: 1,
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${fmtCurrency(ctx.parsed.y)}` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtCurrency(v), font: { family: MONO_FONT, size: 10.5 } } },
            },
        },
    });

    // Stacked Allocation Weights Chart
    const palette = ["#10b981", "#38bdf8", "#f59e0b", "#a78bfa", "#f43f5e", "#64748b"];
    const wLabels = s.weight_labels || [];
    const wMatrix = s.weights || [];
    const weightDatasets = wLabels.map((lbl, idx) => {
        const col = lbl === "Cash" ? "#64748b" : palette[idx % palette.length];
        return {
            label: lbl,
            data: wMatrix.map((row) => Number(((row[idx] || 0) * 100).toFixed(1))),
            borderColor: col,
            backgroundColor: hexToRgba(col, 0.42),
            borderWidth: 1.2,
            pointRadius: 0,
            fill: true,
            stack: "alloc",
            tension: 0.1,
        };
    });

    resetSubChart("portWeights", "portfolio-weights-chart", {
        type: "line",
        data: { labels: s.dates || [], datasets: weightDatasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    borderColor: "rgba(148,163,184,0.28)",
                    borderWidth: 1,
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(1)}%` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10 } } },
                y: {
                    stacked: true,
                    min: 0,
                    max: Math.round((cfg.max_leverage || 1.0) * 100),
                    grid: { color: t.grid },
                    ticks: { color: t.tick, callback: (v) => `${v}%`, font: { family: MONO_FONT, size: 10 } },
                },
            },
        },
    });

    // Scorecard table
    const tbody = document.querySelector("#portfolio-scorecard-table tbody");
    if (tbody) {
        const st = m.strategy || {};
        const eq = m.equal_weight || {};
        const b6 = m.benchmark_6040 || {};
        const rows = [
            ["Ending Value ($10k)", fmtCurrency(st.final_value), fmtCurrency(eq.final_value), fmtCurrency(b6.final_value)],
            ["CAGR", fmtPct(st.cagr, 2, true), fmtPct(eq.cagr, 2, true), fmtPct(b6.cagr, 2, true)],
            ["Annualized Volatility", fmtPct(st.annualized_volatility, 2), fmtPct(eq.annualized_volatility, 2), fmtPct(b6.annualized_volatility, 2)],
            ["Sharpe Ratio", fmtNum(st.sharpe, 2), fmtNum(eq.sharpe, 2), fmtNum(b6.sharpe, 2)],
            ["Sortino Ratio", fmtNum(st.sortino, 2), fmtNum(eq.sortino, 2), fmtNum(b6.sortino, 2)],
            ["Max Drawdown", fmtPct(st.max_drawdown, 2), fmtPct(eq.max_drawdown, 2), fmtPct(b6.max_drawdown, 2)],
            ["Calmar Ratio", fmtNum(st.calmar, 2), fmtNum(eq.calmar, 2), fmtNum(b6.calmar, 2)],
        ];
        tbody.innerHTML = rows
            .map(
                ([name, v1, v2, v3]) =>
                    `<tr><td>${name}</td><td class="num" style="font-weight:700">${v1}</td><td class="num">${v2}</td><td class="num">${v3}</td></tr>`
            )
            .join("");
    }
}

export function renderRobustnessResults(res) {
    const gridEl = document.getElementById("robustness-heatmap-container");
    const perm = res.permutation || {};
    const dsr = res.dsr || {};

    if (gridEl) {
        const thrs = res.thresholds_pct || [];
        const refits = res.refit_windows || [];
        const sGrid = res.sharpe_grid || [];
        const dGrid = res.max_dd_grid || [];

        let html = `<table class="heatmap-table"><thead><tr><th class="row-hdr">Threshold \\ Refit</th>`;
        refits.forEach((rf) => {
            html += `<th>${rf}d</th>`;
        });
        html += `</tr></thead><tbody>`;

        for (let i = 0; i < thrs.length; i++) {
            html += `<tr><th class="row-hdr">±${Number(thrs[i]).toFixed(2)}%</th>`;
            for (let j = 0; j < refits.length; j++) {
                const sh = Number(sGrid[i]?.[j] ?? 0);
                const dd = Number(dGrid[i]?.[j] ?? 0);
                const norm = Math.max(0, Math.min(1, (sh + 0.2) / 1.4));
                const bg =
                    sh >= 0.4
                        ? `rgba(16, 185, 129, ${(0.12 + 0.55 * norm).toFixed(3)})`
                        : sh >= 0
                          ? `rgba(245, 158, 11, ${(0.15 + 0.35 * norm).toFixed(3)})`
                          : `rgba(244, 63, 94, 0.35)`;
                html += `<td class="heatmap-cell" style="background:${bg}">
                    <div class="heatmap-primary">${sh.toFixed(2)}</div>
                    <div class="heatmap-secondary">DD ${dd.toFixed(1)}%</div>
                </td>`;
            }
            html += `</tr>`;
        }
        html += `</tbody></table>`;
        gridEl.innerHTML = html;
    }

    const pEl = document.getElementById("rob-pvalue");
    const dsrEl = document.getElementById("rob-dsr");
    const verdictEl = document.getElementById("rob-verdict");
    const detailEl = document.getElementById("rob-detail");

    if (pEl) {
        pEl.textContent = perm.p_value !== undefined ? perm.p_value.toFixed(3) : "--";
        pEl.className = `mini-val mono ${perm.p_value < 0.05 ? "pos" : perm.p_value < 0.25 ? "neu" : "neg"}`;
    }
    if (dsrEl) {
        dsrEl.textContent = dsr.value !== undefined ? fmtPct(dsr.value, 1) : "--";
        dsrEl.className = `mini-val mono ${dsr.value >= 0.5 ? "pos" : dsr.value >= 0.3 ? "neu" : "neg"}`;
    }
    if (verdictEl) {
        verdictEl.textContent = dsr.verdict || "--";
        verdictEl.className = `badge mono ${dsr.verdict === "Robust Edge" ? "pos" : "neu"}`;
    }
    if (detailEl) {
        detailEl.textContent =
            `Observed Sharpe ${fmtNum(perm.observed_sharpe, 2)} vs. ${perm.n_perm || 250} random-timing permutations ` +
            `(null mean ${fmtNum(perm.null_mean_sharpe, 2)}, 95th pct ${fmtNum(perm.null_p95_sharpe, 2)}). ` +
            `Grid stability (Sharpe > 0.5): ${fmtPct(dsr.stability_share_gt_0_5, 0)}.`;
    }
}

export function renderShockResults(res) {
    const t = getThemeColors();
    const labels = (res.days || []).map((d) => (d === 0 ? "Now" : `D+${d}`));
    const baseB = res.baseline?.bands || {};
    const shockB = res.shocked?.bands || {};
    const imp = res.impact || {};
    const shSum = res.shocked?.summary || {};

    const summaryEl = document.getElementById("shock-impact-summary");
    if (summaryEl) {
        const recText = shSum.median_recovery_days != null ? `${shSum.median_recovery_days}d` : ">horizon";
        summaryEl.innerHTML =
            `<span><strong>${res.shock_days}d ${res.shock_state} Shock</strong></span>` +
            `<span class="mono neg">Median Δ: ${fmtPct(imp.median_return_delta, 2, true)} (${imp.median_price_delta >= 0 ? "+" : ""}${fmtNum(imp.median_price_delta, 0)})</span>` +
            `<span class="mono neg">Drawdown Δ: ${fmtPct(imp.drawdown_delta, 2, true)}</span>` +
            `<span class="mono">Recovery: ${fmtPct(shSum.recovery_rate, 0)} (med ${recText})</span>`;
    }

    resetSubChart("shockChart", "shock-overlay-chart", {
        type: "line",
        data: {
            labels,
            datasets: [
                {
                    label: "Baseline Median (P50)",
                    data: baseB.p50,
                    borderColor: "#10b981",
                    borderWidth: 2,
                    borderDash: [4, 3],
                    pointRadius: 0,
                    tension: 0.15,
                },
                {
                    label: "Shocked Median (P50)",
                    data: shockB.p50,
                    borderColor: "#f43f5e",
                    backgroundColor: "rgba(244, 63, 94, 0.14)",
                    borderWidth: 2.3,
                    pointRadius: 0,
                    fill: false,
                    tension: 0.15,
                },
                {
                    label: "Shocked Tail (P10)",
                    data: shockB.p10,
                    borderColor: "rgba(244, 63, 94, 0.45)",
                    backgroundColor: "rgba(244, 63, 94, 0.12)",
                    borderWidth: 1.4,
                    pointRadius: 0,
                    fill: "-1",
                    tension: 0.15,
                },
                {
                    label: "Baseline Tail (P10)",
                    data: baseB.p10,
                    borderColor: "rgba(56, 189, 248, 0.45)",
                    borderWidth: 1.2,
                    borderDash: [2, 3],
                    pointRadius: 0,
                    fill: false,
                    tension: 0.15,
                },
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
                    borderColor: "rgba(148,163,184,0.28)",
                    borderWidth: 1,
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${fmtNum(ctx.parsed.y, 2)}` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 9, font: { family: MONO_FONT, size: 10 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtNum(v, 0), font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });
}
