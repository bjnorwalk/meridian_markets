/**
 * crossMarket.js
 * --------------
 * Phase 2 Cross-Market visualizations:
 * - Regime-conditioned correlation matrix heatmaps (Bull, Bear, Delta)
 * - Lead-lag mutual information & predictive lift table
 * - Real-time Macro Stress Transition Matrix evaluated interactively at slider z
 */

import { fmtPct } from "./api.js";

function shortAssetLabel(name) {
    const m = /\(([^)]+)\)/.exec(name || "");
    if (m) return m[1];
    return (name || "").slice(0, 10);
}

export function renderCorrelationHeatmap(container, assets, matrix, mode = "corr") {
    if (!container || !assets || !matrix) return;
    const labels = assets.map((a) => shortAssetLabel(a.name));
    let html = `<table class="heatmap-table"><thead><tr><th class="row-hdr">Asset</th>`;
    labels.forEach((lbl) => {
        html += `<th>${lbl}</th>`;
    });
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < labels.length; i++) {
        html += `<tr><th class="row-hdr">${labels[i]}</th>`;
        for (let j = 0; j < labels.length; j++) {
            const v = Number(matrix[i]?.[j] ?? 0);
            const isDiag = i === j;
            let bg = "rgba(148,163,184,0.12)";
            if (!isDiag) {
                const mag = Math.min(1, Math.abs(v) * (mode === "delta" ? 1.8 : 1.0));
                const alpha = 0.1 + 0.56 * mag;
                bg = v >= 0 ? `rgba(16, 185, 129, ${alpha.toFixed(3)})` : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
            }
            const txt = mode === "delta" ? `${v >= 0 ? "+" : ""}${v.toFixed(2)}` : v.toFixed(2);
            html += `<td class="heatmap-cell" style="background:${bg};padding:9px 6px" title="${assets[i].name} vs ${assets[j].name}: ${txt}">
                <div class="heatmap-primary" style="font-size:12.5px">${isDiag && mode === "delta" ? "—" : txt}</div>
            </td>`;
        }
        html += `</tr>`;
    }
    html += `</tbody></table>`;
    container.innerHTML = html;
}

export function renderLeadLagTable(tableEl, leadLagRows) {
    if (!tableEl) return;
    const tbody = tableEl.querySelector("tbody");
    if (!tbody) return;
    if (!leadLagRows || !leadLagRows.length) {
        tbody.innerHTML = `<tr><td colspan="6" class="muted-sm">Select at least 2 assets to evaluate cross-market lead-lag lift.</td></tr>`;
        return;
    }

    tbody.innerHTML = leadLagRows
        .map((item) => {
            const best = item.best_lag || {};
            const byLag = Object.fromEntries((item.lags || []).map((l) => [l.lag, l.mutual_info_bits]));
            const liftPct = ((best.max_lift || 0) * 100).toFixed(1);
            const liftCls = (best.max_lift || 0) >= 0 ? "pos" : "neg";
            return `<tr>
                <td style="font-weight:600">${item.driver_name}</td>
                <td class="num">${((byLag[1] || 0) * 1000).toFixed(1)}</td>
                <td class="num">${((byLag[2] || 0) * 1000).toFixed(1)}</td>
                <td class="num">${((byLag[5] || 0) * 1000).toFixed(1)}</td>
                <td class="mono" style="font-size:11.5px">${best.best_pair || "--"} (t+${best.lag || 1})</td>
                <td class="num ${liftCls}">${Number(liftPct) >= 0 ? "+" : ""}${liftPct}pp</td>
            </tr>`;
        })
        .join("");
}

export function evaluateClientMacroMatrix(intercepts, slopes, z) {
    const n = intercepts.length;
    const out = [];
    for (let i = 0; i < n; i++) {
        const logits = [];
        let maxL = -Infinity;
        for (let j = 0; j < n; j++) {
            const l = intercepts[i][j] + z * slopes[i][j];
            logits.push(l);
            if (l > maxL) maxL = l;
        }
        const exps = logits.map((l) => Math.exp(l - maxL));
        const sumE = exps.reduce((a, b) => a + b, 0) || 1;
        out.push(exps.map((e) => e / sumE));
    }
    return out;
}

export function renderMacroTransitionMatrix(container, metaEl, macroData, zValue) {
    if (!container || !macroData || !macroData.intercepts) return;
    const states = macroData.states || [];
    const P = evaluateClientMacroMatrix(macroData.intercepts, macroData.slopes, zValue);
    const P0 = evaluateClientMacroMatrix(macroData.intercepts, macroData.slopes, 0.0);
    const macroLevel = macroData.macro_mean + zValue * macroData.macro_std;

    if (metaEl) {
        metaEl.textContent = `${macroData.macro_name} = ${macroLevel.toFixed(1)} (${zValue >= 0 ? "+" : ""}${zValue.toFixed(1)}σ)`;
    }

    let html = `<table class="heatmap-table"><thead><tr><th class="row-hdr">From &darr; / To &rarr;</th>`;
    states.forEach((s) => {
        html += `<th><span class="regime-chip"><span class="regime-dot" style="background:${s.color}"></span>${s.short_name}</span></th>`;
    });
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < states.length; i++) {
        html += `<tr><th class="row-hdr"><span class="regime-chip"><span class="regime-dot" style="background:${states[i].color}"></span>${states[i].short_name}</span></th>`;
        for (let j = 0; j < states.length; j++) {
            const p = P[i][j];
            const diff = (p - P0[i][j]) * 100;
            const alpha = 0.06 + 0.42 * p;
            const bg = `rgba(185, 210, 242, ${alpha.toFixed(3)})`;
            const diffCls = Math.abs(diff) < 0.8 ? "" : diff > 0 ? "pos" : "neg";
            html += `<td class="heatmap-cell" style="background:${bg};padding:10px 8px">
                <div class="heatmap-primary">${fmtPct(p, 1)}</div>
                <div class="heatmap-secondary ${diffCls}">${diff >= 0 ? "+" : ""}${diff.toFixed(1)}pp vs 0σ</div>
            </td>`;
        }
        html += `</tr>`;
    }
    html += `</tbody></table>`;
    container.innerHTML = html;
}
