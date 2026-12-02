/**
 * portfolioView.js
 * ----------------
 * First-class Portfolio View renderer (Minimal Cyber-Sigilism aesthetic):
 * - 6-Card Portfolio Valuation, Risk & Regime Outlook KPI Strip
 * - Interactive Portfolio Equity / Drawdown / Relative Alpha Chart vs Benchmark
 * - Allocation & Component Risk Donut + Target vs Actual Drift Bars
 * - Live Holdings & P&L Ledger with inline Edit & Close-to-Cash controls
 * - Regime-Conditioned Portfolio Performance Attribution (Chart + Table)
 * - Regime Rebalance Order Ticket & Persistent SQLite Trade Blotter
 */

import { fmtCurrency, fmtNum, fmtPct, hexToRgba } from "./api.js";
import { setOdometerText } from "./tactileDeck.js";

const pvCharts = {};
const MONO_FONT = '"JetBrains Mono", ui-monospace, Consolas, monospace';

function getTheme() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        isLight,
        tick: isLight ? "#475569" : "#8b9bb0",
        grid: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(180, 198, 224, 0.08)",
        tipBg: isLight ? "rgba(255, 255, 255, 0.97)" : "rgba(8, 10, 14, 0.96)",
        tipTitle: isLight ? "#0f172a" : "#f4f6f9",
        tipBody: isLight ? "#334155" : "#c7d1de",
        tipBorder: isLight ? "rgba(15, 23, 42, 0.16)" : "rgba(210, 224, 245, 0.22)",
        surface: isLight ? "#ffffff" : "#0b0d12",
        bull: isLight ? "#059669" : "#2dd4a0",
        bear: isLight ? "#dc2626" : "#f43f5e",
        sky: isLight ? "#0284c7" : "#38bdf8",
        amber: isLight ? "#b45309" : "#e8a849",
        mutedLine: isLight ? "#64748b" : "#94a3b8",
    };
}

function resetPvChart(key, canvasId, config) {
    if (pvCharts[key]) pvCharts[key].destroy();
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    pvCharts[key] = new Chart(canvas.getContext("2d"), config);
    return pvCharts[key];
}

function fmtSignedCurrency(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    const sign = n > 0 ? "+" : n < 0 ? "-" : "";
    return `${sign}$${Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtExactCurrency(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return `$${Number(val).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function renderPortfolioSelector(portfolios = [], activeId = null) {
    const sel = document.getElementById("pv-portfolio-select");
    if (!sel) return;
    sel.innerHTML = portfolios
        .map((p) => `<option value="${p.id}" ${Number(p.id) === Number(activeId) ? "selected" : ""}>${p.name}</option>`)
        .join("");

    const delBtn = document.getElementById("pv-delete-portfolio-btn");
    if (delBtn) delBtn.disabled = portfolios.length <= 1;
}

export function renderPortfolioAssetOptions(datasets = []) {
    const sel = document.getElementById("pv-pos-dataset");
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = datasets
        .filter((d) => d.id !== "vix_macro")
        .map((d) => `<option value="${d.id}" data-price="${d.latest_close}">${d.name} (${fmtNum(d.latest_close, 2)})</option>`)
        .join("");
    if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
        sel.value = prev;
    }
}

export function renderPortfolioKpis(data) {
    const s = data.summary || {};
    const pf = data.portfolio || {};

    const navEl = document.getElementById("pv-kpi-nav");
    const cashSubEl = document.getElementById("pv-kpi-cash-sub");
    const asOfEl = document.getElementById("pv-kpi-asof");
    if (navEl) setOdometerText(navEl, fmtExactCurrency(s.total_nav));
    if (cashSubEl) cashSubEl.textContent = `Cash ${fmtCurrency(s.cash)} (${fmtPct(s.cash_weight, 1)})`;
    if (asOfEl) asOfEl.textContent = pf.as_of_date || "--";

    const dayEl = document.getElementById("pv-kpi-day-pnl");
    const daySubEl = document.getElementById("pv-kpi-day-sub");
    if (dayEl) {
        setOdometerText(dayEl, fmtSignedCurrency(s.day_pnl));
        dayEl.className = `kpi-value mono ${(s.day_pnl ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    if (daySubEl) {
        daySubEl.textContent = `${fmtPct(s.day_pnl_pct, 2, true)} 1-session mark`;
        daySubEl.className = `kpi-sub mono ${(s.day_pnl_pct ?? 0) >= 0 ? "pos" : "neg"}`;
    }

    const unrlEl = document.getElementById("pv-kpi-unrl-pnl");
    const unrlSubEl = document.getElementById("pv-kpi-unrl-sub");
    const unrlPctEl = document.getElementById("pv-kpi-unrl-pct");
    if (unrlEl) {
        unrlEl.textContent = fmtSignedCurrency(s.unrealized_pnl);
        unrlEl.className = `kpi-value mono ${(s.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    if (unrlPctEl) unrlPctEl.textContent = fmtPct(s.unrealized_pnl_pct, 2, true);
    if (unrlSubEl) unrlSubEl.textContent = `Cost ${fmtCurrency(s.cost_basis)} · CAGR ${fmtPct(s.cagr, 1, true)}`;

    const sharpeEl = document.getElementById("pv-kpi-sharpe");
    const betaBadge = document.getElementById("pv-kpi-beta");
    const volSub = document.getElementById("pv-kpi-vol-sub");
    if (sharpeEl) {
        sharpeEl.textContent = `${fmtNum(s.sharpe, 2)} / ${fmtPct(s.annualized_volatility, 1)}`;
        sharpeEl.className = `kpi-value mono ${(s.sharpe ?? 0) >= 0.5 ? "pos" : ""}`;
    }
    if (betaBadge) betaBadge.textContent = `β ${fmtNum(s.beta, 2)}`;
    if (volSub) volSub.textContent = `Sortino ${fmtNum(s.sortino, 2)} · ρ ${fmtNum(s.benchmark_corr, 2)}`;

    const varEl = document.getElementById("pv-kpi-var");
    const ddBadge = document.getElementById("pv-kpi-dd-badge");
    const varSub = document.getElementById("pv-kpi-var-sub");
    if (varEl) varEl.textContent = fmtPct(s.var_21d_95, 1);
    if (ddBadge) ddBadge.textContent = `DD ${fmtPct(s.max_drawdown, 1)}`;
    if (varSub) varSub.textContent = `${fmtCurrency(s.var_21d_95_dollars)} tail · 1D ${fmtPct(s.var_1d_95, 2)}`;

    const regEl = document.getElementById("pv-kpi-regime");
    const divBadge = document.getElementById("pv-kpi-div-badge");
    const regSub = document.getElementById("pv-kpi-regime-sub");
    if (regEl) {
        regEl.textContent = s.current_regime || "--";
        regEl.style.color = s.current_regime_color || "var(--text-primary)";
    }
    if (divBadge) divBadge.textContent = `Div ${fmtNum(s.diversification_ratio, 2)}×`;
    if (regSub) {
        regSub.textContent = `Exp 21D ${fmtPct(s.expected_21d_return, 2, true)} · Eff.N ${fmtNum(s.effective_n, 1)}`;
    }

    // Sync cash input & target engine select
    const cashInput = document.getElementById("pv-cash-input");
    if (cashInput) cashInput.value = Number(pf.cash || 0).toFixed(2);
    const engSel = document.getElementById("pv-engine-select");
    if (engSel && pf.target_engine) engSel.value = pf.target_engine;
}

export function renderPortfolioEquityChart(data, viewMode = "equity") {
    const t = getTheme();
    const ser = data.series || {};
    const pf = data.portfolio || {};
    const dates = ser.dates || [];

    const subtitleEl = document.getElementById("pv-equity-subtitle");
    if (subtitleEl) {
        subtitleEl.textContent = `${pf.window_start || ""} → ${pf.as_of_date || ""} (${pf.window_days || 0}d) · Holdings + Cash mark-to-market vs ${pf.benchmark_name || "S&P 500"}`;
    }

    let datasets = [];
    let yCb = (v) => fmtCurrency(v);
    let tipCb = (ctx) => `${ctx.dataset.label}: ${fmtExactCurrency(ctx.parsed.y)}`;

    if (viewMode === "drawdown") {
        datasets = [
            {
                label: "Portfolio Drawdown %",
                data: ser.portfolio_drawdown || [],
                borderColor: t.bear,
                backgroundColor: hexToRgba(t.bear, 0.14),
                borderWidth: 1.9,
                pointRadius: 0,
                fill: true,
                tension: 0.08,
            },
            {
                label: `${pf.benchmark_name || "Benchmark"} Drawdown %`,
                data: ser.benchmark_drawdown || [],
                borderColor: t.mutedLine,
                borderWidth: 1.3,
                borderDash: [4, 3],
                pointRadius: 0,
                fill: false,
                tension: 0.08,
            },
        ];
        yCb = (v) => `${Number(v).toFixed(1)}%`;
        tipCb = (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)}%`;
    } else if (viewMode === "alpha") {
        datasets = [
            {
                label: `Relative Return vs ${pf.benchmark_name || "S&P 500"} (%)`,
                data: ser.relative_alpha || [],
                borderColor: t.sky,
                backgroundColor: hexToRgba(t.sky, 0.14),
                borderWidth: 2,
                pointRadius: 0,
                fill: true,
                tension: 0.08,
            },
        ];
        yCb = (v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}%`;
        tipCb = (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y >= 0 ? "+" : ""}${Number(ctx.parsed.y).toFixed(2)}%`;
    } else {
        datasets = [
            {
                label: `${pf.name || "Portfolio"} NAV`,
                data: ser.portfolio_equity || [],
                borderColor: t.bull,
                backgroundColor: hexToRgba(t.bull, 0.12),
                borderWidth: 2.2,
                pointRadius: 0,
                fill: true,
                tension: 0.08,
            },
            {
                label: `${pf.benchmark_name || "S&P 500"} (Scaled)`,
                data: ser.benchmark_equity || [],
                borderColor: t.mutedLine,
                borderWidth: 1.5,
                borderDash: [4, 3],
                pointRadius: 0,
                fill: false,
                tension: 0.08,
            },
        ];
    }

    resetPvChart("equity", "pv-equity-chart", {
        type: "line",
        data: { labels: dates, datasets },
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
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    callbacks: { label: tipCb },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10.5 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: yCb, font: { family: MONO_FONT, size: 10.5 } } },
            },
        },
    });
}

export function renderPortfolioAllocationDonut(data, allocMode = "weight") {
    const t = getTheme();
    const holdings = data.holdings || [];
    const pf = data.portfolio || {};
    const classes = data.asset_classes || [];

    let labels = [];
    let values = [];
    let colors = [];
    let centerTitle = "NAV WEIGHT";
    let centerVal = fmtCurrency(data.summary?.total_nav);

    if (allocMode === "risk") {
        centerTitle = "RISK SHARE";
        centerVal = `${fmtPct(data.summary?.annualized_volatility, 1)} vol`;
        holdings.forEach((h) => {
            labels.push(h.name);
            values.push(Number((Math.max(0, h.risk_contribution || 0) * 100).toFixed(1)));
            colors.push(h.color || "#38bdf8");
        });
    } else if (allocMode === "class") {
        centerTitle = "ASSET MIX";
        centerVal = `${classes.length} sleeves`;
        const clsPal = ["#2dd4a0", "#38bdf8", "#e8a849", "#a78bfa", "#64748b", "#f43f5e"];
        classes.forEach((c, i) => {
            labels.push(c.asset_class);
            values.push(Number(((c.weight || 0) * 100).toFixed(1)));
            colors.push(c.asset_class.includes("Cash") ? "#64748b" : clsPal[i % clsPal.length]);
        });
    } else {
        holdings.forEach((h) => {
            labels.push(h.name);
            values.push(Number(((h.weight || 0) * 100).toFixed(1)));
            colors.push(h.color || "#38bdf8");
        });
        if ((pf.cash_weight || 0) > 0.001) {
            labels.push("Cash & T-Bills");
            values.push(Number(((pf.cash_weight || 0) * 100).toFixed(1)));
            colors.push("#64748b");
        }
    }

    const centerEl = document.getElementById("pv-donut-center");
    if (centerEl) {
        centerEl.innerHTML = `<span class="donut-center-label">${centerTitle}</span><span class="donut-center-val mono">${centerVal}</span>`;
    }

    resetPvChart("donut", "pv-allocation-donut", {
        type: "doughnut",
        data: {
            labels,
            datasets: [
                {
                    data: values,
                    backgroundColor: colors.map((c) => hexToRgba(c, 0.82)),
                    borderColor: t.surface,
                    borderWidth: 2,
                    hoverOffset: 5,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "68%",
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: t.tipBg,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    callbacks: { label: (ctx) => `${ctx.label}: ${Number(ctx.parsed).toFixed(1)}%` },
                },
            },
        },
    });

    // Drift & Target Breakdown Bars
    const driftBox = document.getElementById("pv-drift-bars");
    if (driftBox) {
        const rowsHtml = holdings
            .map((h) => {
                const actPct = (h.weight || 0) * 100;
                const tgtPct = (h.target_weight || 0) * 100;
                const driftPct = (h.drift || 0) * 100;
                const driftCls = Math.abs(driftPct) < 1.5 ? "muted-sm" : driftPct > 0 ? "neu" : "pos";
                return `<div class="pv-drift-row">
                    <div class="pv-drift-head">
                        <span class="regime-chip"><span class="regime-dot" style="background:${h.color}"></span>${h.name}</span>
                        <span class="mono" style="font-size:11px">
                            <strong>${actPct.toFixed(1)}%</strong>
                            <span class="muted-sm"> / tgt ${tgtPct.toFixed(1)}%</span>
                            <span class="${driftCls}"> (${driftPct >= 0 ? "+" : ""}${driftPct.toFixed(1)}%)</span>
                        </span>
                    </div>
                    <div class="pv-drift-track">
                        <div class="pv-drift-fill" style="width:${Math.min(100, actPct)}%;background:${h.color}"></div>
                        <div class="pv-drift-target-marker" style="left:${Math.min(100, tgtPct)}%" title="Target ${tgtPct.toFixed(1)}%"></div>
                    </div>
                </div>`;
            })
            .join("");

        const cashAct = (pf.cash_weight || 0) * 100;
        const cashTgt = (pf.target_cash_weight || 0) * 100;
        const cashRow = `<div class="pv-drift-row">
            <div class="pv-drift-head">
                <span class="regime-chip"><span class="regime-dot" style="background:#64748b"></span>Cash &amp; T-Bills</span>
                <span class="mono" style="font-size:11px"><strong>${cashAct.toFixed(1)}%</strong><span class="muted-sm"> / tgt ${cashTgt.toFixed(1)}%</span></span>
            </div>
            <div class="pv-drift-track">
                <div class="pv-drift-fill" style="width:${Math.min(100, cashAct)}%;background:#64748b"></div>
                <div class="pv-drift-target-marker" style="left:${Math.min(100, cashTgt)}%" title="Target ${cashTgt.toFixed(1)}%"></div>
            </div>
        </div>`;
        driftBox.innerHTML = rowsHtml + cashRow;
    }
}

export function renderHoldingsLedger(data, callbacks = {}) {
    const tbody = document.querySelector("#pv-holdings-table tbody");
    if (!tbody) return;
    const holdings = data.holdings || [];
    const pf = data.portfolio || {};

    if (!holdings.length) {
        tbody.innerHTML = `<tr><td colspan="11" class="muted-sm" style="text-align:center;padding:20px">No active holdings. Add a position below or apply a portfolio template above.</td></tr>`;
        return;
    }

    const rowsHtml = holdings
        .map((h) => {
            const dayCls = (h.day_pnl ?? 0) >= 0 ? "pos" : "neg";
            const unrlCls = (h.unrealized_pnl ?? 0) >= 0 ? "pos" : "neg";
            const driftPct = (h.drift || 0) * 100;
            const driftCls = Math.abs(driftPct) < 1.5 ? "" : driftPct > 0 ? "neu" : "pos";
            return `<tr>
                <td>
                    <div class="pv-asset-cell">
                        <span class="regime-dot" style="background:${h.color}"></span>
                        <div>
                            <div style="font-weight:600">${h.name}</div>
                            <div class="mono muted-sm" style="font-size:10px">${h.dataset_id.toUpperCase()} · ${h.asset_class}</div>
                        </div>
                    </div>
                </td>
                <td class="num">${fmtNum(h.shares, 3)}</td>
                <td class="num">${fmtNum(h.avg_cost, 2)}</td>
                <td class="num">${fmtNum(h.last_price, 2)}</td>
                <td class="num" style="font-weight:700">${fmtExactCurrency(h.market_value)}</td>
                <td class="num">${fmtPct(h.weight, 1)}</td>
                <td class="num ${driftCls}">${fmtPct(h.target_weight, 1)} <span style="font-size:10px">(${driftPct >= 0 ? "+" : ""}${driftPct.toFixed(1)}%)</span></td>
                <td class="num">
                    <span class="pv-risk-pill">${fmtPct(h.risk_contribution, 1)}</span>
                </td>
                <td class="num ${dayCls}">${fmtSignedCurrency(h.day_pnl)}<div style="font-size:10px">${fmtPct(h.day_return, 2, true)}</div></td>
                <td class="num ${unrlCls}">${fmtSignedCurrency(h.unrealized_pnl)}<div style="font-size:10px">${fmtPct(h.unrealized_pct, 2, true)}</div></td>
                <td class="num">
                    <div class="inline-form-tight" style="justify-content:flex-end;gap:4px">
                        <button type="button" class="btn btn-ghost btn-xs" data-pv-edit="${h.dataset_id}" title="Edit shares &amp; cost">Edit</button>
                        <button type="button" class="btn btn-ghost btn-xs" data-pv-sell="${h.dataset_id}" title="Sell position and credit cash">Sell</button>
                        <button type="button" class="btn btn-ghost btn-xs neg" data-pv-del="${h.dataset_id}" title="Delete holding without crediting cash">&times;</button>
                    </div>
                </td>
            </tr>`;
        })
        .join("");

    const cashRow = `<tr class="pv-cash-row">
        <td>
            <div class="pv-asset-cell">
                <span class="regime-dot" style="background:#64748b"></span>
                <div>
                    <div style="font-weight:600">Cash &amp; T-Bill Ballast</div>
                    <div class="mono muted-sm" style="font-size:10px">CASH · Liquidity Reserve (4.0% yield)</div>
                </div>
            </div>
        </td>
        <td class="num">--</td>
        <td class="num">1.00</td>
        <td class="num">1.00</td>
        <td class="num" style="font-weight:700">${fmtExactCurrency(pf.cash)}</td>
        <td class="num">${fmtPct(pf.cash_weight, 1)}</td>
        <td class="num">${fmtPct(pf.target_cash_weight, 1)}</td>
        <td class="num"><span class="pv-risk-pill">0.0%</span></td>
        <td class="num muted-sm">$0.00</td>
        <td class="num muted-sm">--</td>
        <td class="num"><span class="mono muted-sm" style="font-size:10px">Liquid</span></td>
    </tr>`;

    tbody.innerHTML = rowsHtml + cashRow;

    tbody.querySelectorAll("[data-pv-edit]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const dsId = btn.getAttribute("data-pv-edit");
            const holding = holdings.find((x) => x.dataset_id === dsId);
            if (holding && callbacks.onEdit) callbacks.onEdit(holding);
        });
    });

    tbody.querySelectorAll("[data-pv-sell]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const dsId = btn.getAttribute("data-pv-sell");
            if (callbacks.onRemove) callbacks.onRemove(dsId, true);
        });
    });

    tbody.querySelectorAll("[data-pv-del]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const dsId = btn.getAttribute("data-pv-del");
            if (callbacks.onRemove) callbacks.onRemove(dsId, false);
        });
    });
}

export function renderPortfolioRegimeStress(data) {
    const t = getTheme();
    const rows = data.regime_attribution || [];

    const tbody = document.querySelector("#pv-regime-stress-table tbody");
    if (tbody) {
        tbody.innerHTML = rows
            .map((r) => {
                const retCls = (r.ann_return ?? 0) >= 0 ? "pos" : "neg";
                const expCls = (r.expected_21d_return ?? 0) >= 0 ? "pos" : "neg";
                return `<tr class="${r.is_current ? "pv-active-regime-row" : ""}">
                    <td>
                        <span class="regime-chip">
                            <span class="regime-dot" style="background:${r.color}"></span>
                            <strong>${r.regime}</strong>
                            ${r.is_current ? `<span class="badge mono" style="margin-left:6px;padding:1px 5px;font-size:9px">NOW</span>` : ""}
                        </span>
                    </td>
                    <td class="num">${r.days.toLocaleString()} (${fmtPct(r.share, 0)})</td>
                    <td class="num ${retCls}">${fmtPct(r.ann_return, 1, true)}</td>
                    <td class="num">${fmtPct(r.ann_vol, 1)}</td>
                    <td class="num">${fmtPct(r.win_rate, 0)}</td>
                    <td class="num neg">${fmtPct(r.worst_day, 2)}</td>
                    <td class="num ${expCls}" style="font-weight:700">${fmtPct(r.expected_21d_return, 2, true)}</td>
                </tr>`;
            })
            .join("");
    }

    resetPvChart("regimeStress", "pv-regime-stress-chart", {
        type: "bar",
        data: {
            labels: rows.map((r) => r.short_name || r.regime),
            datasets: [
                {
                    label: "Portfolio Ann. Return %",
                    data: rows.map((r) => Number(((r.ann_return || 0) * 100).toFixed(1))),
                    backgroundColor: rows.map((r) => hexToRgba(r.color || "#38bdf8", 0.65)),
                    borderColor: rows.map((r) => r.color || "#38bdf8"),
                    borderWidth: 1.5,
                    borderRadius: 2,
                },
                {
                    label: "Portfolio Ann. Vol %",
                    data: rows.map((r) => Number(((r.ann_vol || 0) * 100).toFixed(1))),
                    backgroundColor: hexToRgba(t.mutedLine, 0.25),
                    borderColor: t.mutedLine,
                    borderWidth: 1.2,
                    borderRadius: 2,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    callbacks: { label: (ctx) => `${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(1)}%` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, font: { family: MONO_FONT, size: 10 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => `${v}%`, font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });
}

export function renderRebalanceAndBlotter(data) {
    const ticket = data.rebalance_ticket || {};
    const orders = ticket.orders || [];
    const txns = data.transactions || [];

    const metaEl = document.getElementById("pv-rebalance-meta");
    if (metaEl) {
        metaEl.textContent =
            `${ticket.current_regime || "--"} · Turnover ${fmtPct(ticket.estimated_turnover, 1)} · Est. Slippage ${fmtExactCurrency(ticket.estimated_slippage_dollars)}`;
    }

    const execBtn = document.getElementById("pv-exec-rebalance-btn");
    if (execBtn) {
        execBtn.disabled = orders.length === 0;
        execBtn.textContent = orders.length ? `Execute ${orders.length} Rebalance Order${orders.length > 1 ? "s" : ""}` : "Portfolio Aligned";
    }

    const listEl = document.getElementById("pv-rebalance-orders");
    if (listEl) {
        if (!orders.length) {
            listEl.innerHTML = `<div class="muted-sm">Holdings are aligned within threshold of the active regime target weights.</div>`;
        } else {
            listEl.innerHTML = orders
                .map((o) => {
                    const sideCls = o.side === "BUY" ? "pos" : "neg";
                    return `<div class="record-item">
                        <div>
                            <span class="mono ${sideCls}" style="font-weight:700">${o.side}</span>
                            <strong>${o.name}</strong>
                            <div class="mono muted-sm" style="font-size:10.5px">${fmtNum(o.shares, 3)} sh @ ${fmtNum(o.price, 2)} · ${fmtPct(o.current_weight, 1)} → ${fmtPct(o.target_weight, 1)}</div>
                        </div>
                        <div class="mono ${sideCls}" style="font-weight:700">${fmtExactCurrency(o.notional)}</div>
                    </div>`;
                })
                .join("");
        }
    }

    const blotterEl = document.getElementById("pv-blotter-list");
    if (blotterEl) {
        if (!txns.length) {
            blotterEl.innerHTML = `<div class="muted-sm">No transactions recorded yet.</div>`;
        } else {
            blotterEl.innerHTML = txns
                .slice(0, 15)
                .map((tx) => {
                    const sideCls = tx.side === "BUY" || tx.side === "DEPOSIT" ? "pos" : "neg";
                    return `<div class="record-item">
                        <div>
                            <span class="mono muted-sm">[${tx.trade_date}]</span>
                            <span class="mono ${sideCls}" style="font-weight:700">${tx.side}</span>
                            <strong>${tx.dataset_id.toUpperCase()}</strong>
                            <span class="mono muted-sm">${fmtNum(tx.shares, 3)} @ ${fmtNum(tx.price, 2)}</span>
                            <div class="muted-sm" style="font-size:10px">${tx.note || ""}</div>
                        </div>
                        <div class="mono">${fmtExactCurrency(Math.abs(tx.notional || 0))}</div>
                    </div>`;
                })
                .join("");
        }
    }
}

export function renderPortfolioAccounting(report, onDeleteTx = null) {
    if (!report) return;
    const txData = report.twr_xirr || {};
    const xray = report.overlap_xray || {};
    const tlh = report.tax_loss_harvesting || {};
    const txns = report.transactions || [];

    // 1. TWR vs XIRR & Tax Alpha Strip
    const twrEl = document.getElementById("pv-twr-ann");
    if (twrEl) {
        twrEl.textContent = fmtPct(txData.twr_annualized, 2, true);
        twrEl.className = `mini-val mono ${(txData.twr_annualized ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    const twrCum = document.getElementById("pv-twr-cum");
    if (twrCum) twrCum.textContent = `Cumulative ${fmtPct(txData.twr_cumulative, 1, true)} (${txData.window_days || 0}d)`;

    const xirrEl = document.getElementById("pv-xirr-ann");
    if (xirrEl) {
        xirrEl.textContent = fmtPct(txData.xirr_annualized, 2, true);
        xirrEl.className = `mini-val mono ${(txData.xirr_annualized ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    const xirrFlows = document.getElementById("pv-xirr-flows");
    if (xirrFlows) {
        xirrFlows.textContent = `Net in ${fmtCurrency(txData.net_invested)} · Divs ${fmtCurrency(txData.dividends_received)}`;
    }
    const xirrBadge = document.getElementById("pv-xirr-badge");
    if (xirrBadge) {
        const resid = Number(txData.xirr_npv_residual ?? 0);
        xirrBadge.textContent = `NPV resid ${resid < 1e-6 ? "< 1e-6 ✓" : resid.toExponential(1)}`;
    }

    const gapEl = document.getElementById("pv-behav-gap");
    if (gapEl) {
        gapEl.textContent = fmtPct(txData.behavior_gap, 2, true);
        gapEl.className = `mini-val mono ${(txData.behavior_gap ?? 0) >= 0 ? "pos" : "neg"}`;
    }
    const gapNote = document.getElementById("pv-behav-note");
    if (gapNote) gapNote.textContent = txData.behavior_note || "";

    const tlhSav = document.getElementById("pv-tlh-savings");
    if (tlhSav) setOdometerText(tlhSav, fmtCurrency(tlh.estimated_tax_savings || 0));
    const tlhCnt = document.getElementById("pv-tlh-count");
    if (tlhCnt) {
        tlhCnt.textContent = `${tlh.clear_count || 0} clear · ${tlh.wash_sale_blocked_count || 0} wash-risk`;
    }

    // Default date on transaction form to as_of_date
    const dateIn = document.getElementById("pv-tx-date");
    if (dateIn && !dateIn.value && txData.as_of_date) dateIn.value = txData.as_of_date;

    // 2. Transaction Ledger Table
    const txBody = document.querySelector("#pv-tx-ledger-table tbody");
    if (txBody) {
        if (!txns.length) {
            txBody.innerHTML = `<tr><td colspan="6" class="muted-sm">No dated cash flows logged yet. Add a DEPOSIT, WITHDRAWAL, or DIVIDEND above to see XIRR update live.</td></tr>`;
        } else {
            txBody.innerHTML = txns
                .slice(0, 35)
                .map((tx) => {
                    const posSide = tx.side === "DEPOSIT" || tx.side === "BUY" || tx.side === "DIVIDEND";
                    return `<tr>
                        <td class="mono">${tx.trade_date}</td>
                        <td class="mono ${posSide ? "pos" : "neg"}" style="font-weight:700">${tx.side}</td>
                        <td class="mono">${(tx.dataset_id || "CASH").toUpperCase()}</td>
                        <td class="num mono">${fmtExactCurrency(Math.abs(tx.notional || 0))}</td>
                        <td class="muted-sm">${tx.note || ""}</td>
                        <td class="num"><button type="button" class="btn btn-ghost btn-xs" data-del-tx="${tx.id}" title="Delete transaction">&times;</button></td>
                    </tr>`;
                })
                .join("");
            if (onDeleteTx) {
                txBody.querySelectorAll("[data-del-tx]").forEach((btn) => {
                    btn.addEventListener("click", () => onDeleteTx(Number(btn.getAttribute("data-del-tx"))));
                });
            }
        }
    }

    // 3. ETF & Stock Overlap X-Ray
    const gradeEl = document.getElementById("pv-xray-grade");
    if (gradeEl) gradeEl.textContent = `${xray.overlap_grade || "Clean"} · ${xray.overlap_score ?? 0}/100`;

    const alertBox = document.getElementById("pv-xray-alerts");
    if (alertBox) {
        const alerts = xray.duplicate_alerts || [];
        alertBox.innerHTML = alerts.length
            ? alerts
                  .map(
                      (a) =>
                          `<div class="xray-alert-item"><span class="mono neu" style="font-weight:700">!</span><span>${a.message}</span></div>`
                  )
                  .join("")
            : `<div class="muted-sm">No multi-holding single-stock duplication detected across current holdings.</div>`;
    }

    const secBox = document.getElementById("pv-xray-sectors");
    if (secBox) {
        const secs = xray.sector_breakdown || [];
        secBox.innerHTML = secs
            .slice(0, 8)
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

    const stBody = document.querySelector("#pv-xray-stocks-table tbody");
    if (stBody) {
        const stocks = xray.top_lookthrough_stocks || [];
        stBody.innerHTML = stocks
            .slice(0, 10)
            .map((st) => {
                const via = (st.sources || []).map((s) => s.holding_symbol).join(" + ");
                return `<tr>
                    <td><strong>${st.symbol}</strong> <span class="muted-sm">${st.name}</span></td>
                    <td class="muted-sm">${st.sector}</td>
                    <td class="num mono ${st.is_duplicated ? "neu" : ""}" style="font-weight:700">${fmtPct(st.effective_weight, 1)}</td>
                    <td class="mono muted-sm" style="font-size:10.5px">${via}</td>
                </tr>`;
            })
            .join("");
    }

    // 4. Tax-Loss Harvesting Scanner & Wash-Sale Guard
    const tlhSum = document.getElementById("pv-tlh-summary");
    if (tlhSum) tlhSum.textContent = tlh.summary || "";

    const tlhBody = document.querySelector("#pv-tlh-table tbody");
    if (tlhBody) {
        const cands = tlh.candidates || [];
        if (!cands.length) {
            tlhBody.innerHTML = `<tr><td colspan="6" class="muted-sm">All holdings are currently above cost basis — zero harvestable tax losses right now.</td></tr>`;
        } else {
            tlhBody.innerHTML = cands
                .map((c) => {
                    const pillCls = c.wash_sale_risk ? "tlh-pill tlh-pill-wash" : "tlh-pill tlh-pill-clear";
                    const pillTxt = c.wash_sale_risk ? `WASH RISK (${c.clear_date})` : "CLEAR";
                    return `<tr>
                        <td><strong>${c.symbol}</strong><div class="muted-sm" style="font-size:10px">${c.name}</div></td>
                        <td class="num mono neg">${fmtExactCurrency(c.unrealized_loss)}<div class="muted-sm" style="font-size:10px">${fmtPct(c.unrealized_pct, 1, true)}</div></td>
                        <td class="mono" style="font-size:10.5px">${c.tax_term}<div class="muted-sm" style="font-size:10px">${c.holding_days}d</div></td>
                        <td class="num mono pos" style="font-weight:700">${fmtExactCurrency(c.estimated_tax_savings)}</td>
                        <td title="${c.wash_sale_reason}"><span class="${pillCls}">${pillTxt}</span></td>
                        <td title="${c.swap_rationale}"><span class="mono" style="font-weight:700">${c.swap_partner}</span></td>
                    </tr>`;
                })
                .join("");
        }
    }
}

export function renderFullPortfolioView(data, viewOpts = {}, callbacks = {}) {
    renderPortfolioSelector(data.portfolios || [], data.portfolio?.id);
    renderPortfolioKpis(data);
    renderPortfolioEquityChart(data, viewOpts.equityView || "equity");
    renderPortfolioAllocationDonut(data, viewOpts.allocView || "weight");
    renderHoldingsLedger(data, callbacks);
    renderPortfolioRegimeStress(data);
    renderRebalanceAndBlotter(data);
}
