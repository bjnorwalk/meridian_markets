/**
 * advancedLabs.js
 * ---------------
 * Phase 6–10 Cyber-Sigilism visualization renderers:
 * - HSMM Age-Dependent Exit Hazard & BOCPD Changepoint Detection
 * - Live Model-Drift & Calibration Monitor (Brier Score & PSI)
 * - Volatility Surface (VIX/VIX3M & VRP) & Conditional Tail-Hedge Lab
 * - Microstructure Execution & FIFO/HIFO Tax-Lot Reconciliation Ledger
 * - Regime-Conditioned 5-Factor OLS Attribution
 * - Paper-Trading Desk, SHA-256 Lineage Replay & Grounded AI Copilot
 */

import { fmtCurrency, fmtNum, fmtPct, hexToRgba } from "./api.js";

const advCharts = {};
const MONO_FONT = '"JetBrains Mono", ui-monospace, Consolas, monospace';

function themeCfg() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        grid: isLight ? "rgba(15, 18, 24, 0.075)" : "rgba(216, 228, 245, 0.065)",
        tick: isLight ? "#475569" : "#7e8a9c",
        tipBg: isLight ? "rgba(251, 250, 247, 0.97)" : "rgba(7, 9, 13, 0.96)",
        tipBorder: isLight ? "rgba(15, 18, 24, 0.25)" : "rgba(216, 228, 245, 0.28)",
        tipTitle: isLight ? "#101318" : "#eef2f7",
        tipBody: isLight ? "#37404e" : "#cbd5e1",
    };
}

function resetAdvChart(key, canvasId, config) {
    if (advCharts[key]) advCharts[key].destroy();
    const el = document.getElementById(canvasId);
    if (!el) return null;
    advCharts[key] = new Chart(el.getContext("2d"), config);
    return advCharts[key];
}

export function renderHsmmBocpd(res) {
    const t = themeCfg();
    const hsmm = res.hsmm || {};
    const bocpd = res.bocpd || {};

    const badge = document.getElementById("bocpd-status-badge");
    if (badge) {
        badge.textContent = `Run ${bocpd.current_run_length ?? "--"}d · Break ${(Number(bocpd.current_cp_prob || 0) * 100).toFixed(1)}%`;
    }

    const datasets = (hsmm.states || []).map((st) => ({
        label: `${st.name} (${st.aging_effect})`,
        data: (st.hazard || []).map((h) => Number((h * 100).toFixed(1))),
        borderColor: st.color,
        borderWidth: 2,
        pointRadius: 0,
        tension: 0.22,
    }));

    resetAdvChart("hsmmHazard", "hsmm-hazard-chart", {
        type: "line",
        data: { labels: (hsmm.days || []).map((d) => `d${d}`), datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            plugins: {
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    cornerRadius: 2,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    callbacks: { label: (c) => `${c.dataset.label}: ${Number(c.parsed.y).toFixed(1)}% exit hazard` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 9, font: { family: MONO_FONT, size: 10 } } },
                y: { min: 0, max: 100, grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => `${v}%`, font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });

    const bpBox = document.getElementById("bocpd-breakpoints-list");
    if (bpBox) {
        const bps = bocpd.breakpoints || [];
        bpBox.innerHTML = bps.length
            ? bps
                  .slice(-6)
                  .reverse()
                  .map(
                      (b) => `<div class="record-item">
                          <span class="mono"><strong>${b.date}</strong> · prev run ${b.prev_run_length}d</span>
                          <span class="mono ${b.return_pct >= 0 ? "pos" : "neg"}">${b.return_pct >= 0 ? "+" : ""}${b.return_pct}% (P=${(b.cp_prob * 100).toFixed(0)}%)</span>
                      </div>`
                  )
                  .join("")
            : `<div class="muted-sm">No abrupt structural breaks detected at λ=${bocpd.hazard_lambda || 80}.</div>`;
    }
}

export function renderDriftPanel(drift) {
    const t = themeCfg();
    const badge = document.getElementById("drift-health-badge");
    if (badge) {
        badge.textContent = drift.status || "--";
        badge.className = `badge mono ${drift.status === "HEALTHY" ? "pos" : drift.status === "WATCH" ? "neu" : "neg"}`;
    }

    const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
    };
    setTxt("drift-brier", fmtNum(drift.brier_score, 4));
    setTxt("drift-bss", `Skill ${drift.brier_skill_score >= 0 ? "+" : ""}${fmtNum(drift.brier_skill_score, 3)}`);
    setTxt("drift-ret-psi", fmtNum(drift.return_psi, 3));
    setTxt("drift-vol-psi", fmtNum(drift.vol_psi, 3));

    const cal = drift.calibration || [];
    resetAdvChart("driftCal", "drift-calibration-chart", {
        type: "line",
        data: {
            labels: cal.map((c) => c.bin_label),
            datasets: [
                {
                    label: "Realized Frequency",
                    data: cal.map((c) => Number((c.realized_freq * 100).toFixed(1))),
                    borderColor: "#2dd4a0",
                    backgroundColor: "rgba(45, 212, 160, 0.14)",
                    borderWidth: 2,
                    pointRadius: 3,
                    fill: false,
                    tension: 0.12,
                },
                {
                    label: "Perfect Calibration",
                    data: cal.map((c) => Number((c.pred_mean * 100).toFixed(1))),
                    borderColor: "rgba(185, 210, 242, 0.55)",
                    borderWidth: 1.3,
                    borderDash: [4, 4],
                    pointRadius: 0,
                    fill: false,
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
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    cornerRadius: 2,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, font: { family: MONO_FONT, size: 9.5 } } },
                y: { min: 0, max: 100, grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => `${v}%`, font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });
}

export function renderVolAndHedges(surface, hedge) {
    const t = themeCfg();
    const cur = surface?.current || {};
    const setTxt = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
    };
    setTxt("vol-iv", `${fmtNum(cur.iv_pct, 1)}%`);
    setTxt("vol-rv", `20D RV ${fmtNum(cur.rv_20d_pct, 1)}%`);
    setTxt("vol-term-ratio", fmtNum(cur.term_ratio, 3));
    setTxt("vol-term-state", cur.term_state || "--");
    setTxt("vol-vrp", `${cur.vrp_spread_pct >= 0 ? "+" : ""}${fmtNum(cur.vrp_spread_pct, 1)} vol pts`);

    if (!hedge) return;
    const g = hedge.current_option_greeks || {};
    setTxt("vol-greeks", `Δ ${fmtNum(g.delta, 2)} · Γ ${fmtNum(g.gamma, 4)}`);
    setTxt("vol-greeks-sub", `Price ${fmtNum(g.price, 2)} · ν ${fmtNum(g.vega, 1)}`);

    const m = hedge.metrics || {};
    setTxt("hedge-active-badge", `Hedge Active ${fmtPct(m.hedge_active_pct, 1)} of days`);

    const s = hedge.series || {};
    resetAdvChart("hedgeEq", "options-hedge-chart", {
        type: "line",
        data: {
            labels: s.dates || [],
            datasets: [
                {
                    label: "Conditional Regime Hedge",
                    data: s.conditional_equity,
                    borderColor: "#2dd4a0",
                    backgroundColor: "rgba(45, 212, 160, 0.1)",
                    borderWidth: 2.2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
                {
                    label: "Always-On Rolling Hedge",
                    data: s.always_equity,
                    borderColor: "#e6b35c",
                    borderWidth: 1.6,
                    borderDash: [4, 3],
                    pointRadius: 0,
                    fill: false,
                    tension: 0.08,
                },
                {
                    label: "Unhedged Equity",
                    data: s.unhedged_equity,
                    borderColor: "#98a4b6",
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
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    cornerRadius: 2,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    callbacks: { label: (c) => `${c.dataset.label}: ${fmtCurrency(c.parsed.y)}` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtCurrency(v), font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });

    const tbody = document.querySelector("#options-scorecard-table tbody");
    if (tbody) {
        const u = m.unhedged || {};
        const a = m.always_hedged || {};
        const c = m.conditional_hedged || {};
        const rows = [
            ["Ending Value ($10k)", fmtCurrency(c.final_value), fmtCurrency(a.final_value), fmtCurrency(u.final_value)],
            ["CAGR", fmtPct(c.cagr, 2, true), fmtPct(a.cagr, 2, true), fmtPct(u.cagr, 2, true)],
            ["Annualized Volatility", fmtPct(c.annualized_volatility, 2), fmtPct(a.annualized_volatility, 2), fmtPct(u.annualized_volatility, 2)],
            ["Sharpe Ratio", fmtNum(c.sharpe, 2), fmtNum(a.sharpe, 2), fmtNum(u.sharpe, 2)],
            ["Max Drawdown", fmtPct(c.max_drawdown, 2), fmtPct(a.max_drawdown, 2), fmtPct(u.max_drawdown, 2)],
        ];
        tbody.innerHTML = rows
            .map(([k, v1, v2, v3]) => `<tr><td>${k}</td><td class="num" style="font-weight:700">${v1}</td><td class="num">${v2}</td><td class="num">${v3}</td></tr>`)
            .join("");
    }
}

export function renderExecutionAndTax(res) {
    const t = themeCfg();
    const l = res.ledger || {};
    const s = res.series || {};

    const balBadge = document.getElementById("exec-reconciled-badge");
    if (balBadge) {
        balBadge.textContent = l.ledger_balanced ? `Reconciled Δ=$${l.reconciled_residual.toFixed(4)}` : "Imbalance";
        balBadge.className = `badge mono ${l.ledger_balanced ? "pos" : "neg"}`;
    }

    resetAdvChart("execEq", "execution-equity-chart", {
        type: "line",
        data: {
            labels: s.dates || [],
            datasets: [
                {
                    label: "Net Execution Equity (After Slippage & Tax)",
                    data: s.strategy_equity,
                    borderColor: "#2dd4a0",
                    backgroundColor: "rgba(45, 212, 160, 0.1)",
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.08,
                },
                {
                    label: "Buy & Hold Total Return",
                    data: s.benchmark_equity,
                    borderColor: "#98a4b6",
                    borderWidth: 1.5,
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
            plugins: {
                legend: { labels: { color: t.tick, font: { family: MONO_FONT, size: 10.5 } } },
                tooltip: {
                    backgroundColor: t.tipBg,
                    borderColor: t.tipBorder,
                    borderWidth: 1,
                    cornerRadius: 2,
                    titleColor: t.tipTitle,
                    bodyColor: t.tipBody,
                    callbacks: { label: (c) => `${c.dataset.label}: ${fmtCurrency(c.parsed.y)}` },
                },
            },
            scales: {
                x: { grid: { color: t.grid }, ticks: { color: t.tick, maxTicksLimit: 8, font: { family: MONO_FONT, size: 10 } } },
                y: { grid: { color: t.grid }, ticks: { color: t.tick, callback: (v) => fmtCurrency(v), font: { family: MONO_FONT, size: 10 } } },
            },
        },
    });

    const tbody = document.querySelector("#exec-ledger-table tbody");
    if (tbody) {
        const rows = [
            ["Ending Equity", fmtCurrency(l.ending_equity), `Cash ${fmtCurrency(l.cash)} · Market Val ${fmtCurrency(l.market_value)}`],
            ["Realized P&L (ST / LT)", fmtCurrency(l.realized_pnl), `ST ${fmtCurrency(l.realized_st_gain)} · LT ${fmtCurrency(l.realized_lt_gain)}`],
            ["Unrealized P&L", fmtCurrency(l.unrealized_pnl), `Remaining Cost Basis ${fmtCurrency(l.cost_basis)}`],
            ["Dividends & Cash Yield", fmtCurrency((l.dividends || 0) + (l.cash_interest || 0)), `Div ${fmtCurrency(l.dividends)} · T-Bill ${fmtCurrency(l.cash_interest)}`],
            ["Spread + Market Impact Drag", fmtCurrency((l.spread_drag || 0) + (l.impact_drag || 0)), `Spread ${fmtCurrency(l.spread_drag)} · Impact ${fmtCurrency(l.impact_drag)}`],
            ["Taxes Paid & Activity", fmtCurrency(l.taxes_paid), `${l.trades} trades · ${l.wash_sale_flags} wash-sale flag(s)`],
        ];
        tbody.innerHTML = rows.map(([k, v, n]) => `<tr><td>${k}</td><td class="num" style="font-weight:700">${v}</td><td class="mono muted-sm">${n}</td></tr>`).join("");
    }
}

export function renderFactorAttribution(res) {
    const ov = res.overall || {};
    const badge = document.getElementById("factor-summary-badge");
    if (badge) {
        badge.textContent = `Ann. Alpha ${fmtPct(ov.alpha_ann, 2, true)} · R² ${fmtNum(ov.r_squared, 3)} · Err ${Number(res.max_identity_error || 0).toExponential(1)}`;
    }
    const tbody = document.querySelector("#factor-attribution-table tbody");
    if (!tbody) return;

    const allRows = [
        { name: "Full Sample (Overall)", color: "#b9d2f2", ...ov },
        ...(res.by_regime || []),
    ];
    tbody.innerHTML = allRows
        .map((r) => {
            const b = r.betas || {};
            const aCls = (r.alpha_ann || 0) >= 0 ? "pos" : "neg";
            return `<tr>
                <td><span class="regime-chip"><span class="regime-dot" style="background:${r.color}"></span>${r.name}</span></td>
                <td class="num">${r.count}</td>
                <td class="num ${aCls}" style="font-weight:700">${fmtPct(r.alpha_ann, 2, true)}</td>
                <td class="num">${fmtNum(r.r_squared, 3)}</td>
                <td class="num">${fmtNum(b.MKT, 2)}</td>
                <td class="num">${fmtNum(b.SMB, 2)}</td>
                <td class="num">${fmtNum(b.HML, 2)}</td>
                <td class="num">${fmtNum(b.MOM, 2)}</td>
                <td class="num">${fmtNum(b.QUAL, 2)}</td>
            </tr>`;
        })
        .join("");
}

export function renderPaperDesk(portfolios, onRebalance, onReset) {
    const box = document.getElementById("paper-portfolios-list");
    if (!box) return;
    if (!portfolios || !portfolios.length) {
        box.innerHTML = `<div class="muted-sm">No active paper portfolios yet. Click <strong>Create Paper Desk</strong> above.</div>`;
        return;
    }
    box.innerHTML = portfolios
        .map((pf) => {
            const isHalted = pf.status === "HALTED";
            const lastOrd = (pf.orders || [])[0];
            return `<div class="record-item" style="flex-direction:column;align-items:stretch;gap:8px">
                <div class="section-row">
                    <div>
                        <strong>${pf.name}</strong>
                        <span class="badge mono ${isHalted ? "neg" : "pos"}" style="margin-left:6px">${pf.status}</span>
                        <div class="mono muted-sm">${pf.dataset_id.toUpperCase()} · ${pf.regime_mode} · Cash ${fmtCurrency(pf.cash)} · Shares ${fmtNum(pf.shares, 3)} · MaxDD Limit ${(pf.max_drawdown_limit * 100).toFixed(0)}%</div>
                    </div>
                    <div class="inline-form-tight">
                        <button type="button" class="btn btn-primary btn-xs" data-paper-rebal="${pf.id}" ${isHalted ? "disabled" : ""}>Rebalance Today</button>
                        ${isHalted ? `<button type="button" class="btn btn-secondary btn-xs" data-paper-reset="${pf.id}">Reset Breaker</button>` : ""}
                    </div>
                </div>
                ${lastOrd ? `<div class="mono muted-sm">Last fill: ${lastOrd.trade_date} ${lastOrd.side} ${fmtNum(lastOrd.shares, 3)} @ ${fmtNum(lastOrd.fill_price, 2)} (Target ${(lastOrd.target_weight * 100).toFixed(0)}%)</div>` : ""}
            </div>`;
        })
        .join("");

    box.querySelectorAll("[data-paper-rebal]").forEach((btn) =>
        btn.addEventListener("click", () => onRebalance(Number(btn.getAttribute("data-paper-rebal"))))
    );
    box.querySelectorAll("[data-paper-reset]").forEach((btn) =>
        btn.addEventListener("click", () => onReset(Number(btn.getAttribute("data-paper-reset"))))
    );
}

export function renderLineageList(manifests, plugins, onReplay) {
    const box = document.getElementById("lineage-list");
    if (box) {
        box.innerHTML = (manifests || []).length
            ? manifests
                  .slice(0, 6)
                  .map(
                      (m) => `<div class="record-item">
                          <div>
                              <strong>${m.name}</strong>
                              <div class="mono muted-sm">SHA-256: ${m.sha256.slice(0, 16)}… · Seed ${m.seed} · Sharpe ${m.metrics?.sharpe_ratio ?? "--"}</div>
                          </div>
                          <button type="button" class="btn btn-secondary btn-xs" data-replay-id="${m.manifest_id}">Replay &amp; Verify</button>
                      </div>`
                  )
                  .join("")
            : `<div class="muted-sm">No SHA-256 manifests minted yet. Click <strong>Mint SHA-256 Lineage</strong> on Tab 4.</div>`;

        box.querySelectorAll("[data-replay-id]").forEach((btn) =>
            btn.addEventListener("click", () => onReplay(btn.getAttribute("data-replay-id")))
        );
    }

    const plugBox = document.getElementById("plugins-list");
    if (plugBox && plugins) {
        const all = [
            ...(plugins.classifiers || []).map((p) => ({ ...p, kind: "Classifier" })),
            ...(plugins.allocators || []).map((p) => ({ ...p, kind: "Allocator" })),
        ];
        plugBox.innerHTML = all
            .map((p) => `<div class="record-item"><div><span class="badge mono">${p.kind}</span> <strong>${p.name}</strong><div class="muted-sm">${p.description}</div></div></div>`)
            .join("");
    }
}

export function appendCopilotTurn(feedEl, query, res) {
    if (!feedEl) return;
    const htmlAnswer = (res.answer || "")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\n/g, "<br/>");
    const runChips = (res.tool_runs || [])
        .map((r) => `<span class="badge mono">${r.tool} · ${r.run_id}</span>`)
        .join(" ");

    const card = document.createElement("div");
    card.className = "copilot-turn";
    card.innerHTML = `
        <div class="copilot-q mono">&gt; ${query}</div>
        <div class="copilot-a">${htmlAnswer}</div>
        <div class="copilot-tools">${runChips}</div>
    `;
    feedEl.appendChild(card);
    feedEl.scrollTop = feedEl.scrollHeight;
}
