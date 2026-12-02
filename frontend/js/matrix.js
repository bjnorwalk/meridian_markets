/**
 * matrix.js
 * ---------
 * Renderers for the Multi-Mode Transition Matrix Heatmap,
 * Mean First-Passage Time (MFPT) matrix, Regime Diagnostics table,
 * and 2nd-Order Memory Divergence table.
 */

import { fmtPct } from "./api.js";

export function renderTransitionMatrix(container, footnoteEl, data, mode = "prob") {
    const states = data.states || [];
    const matrix = data.matrix || [];
    const counts = data.counts || [];
    const delta = data.delta_matrix || [];
    const condRet = data.cond_returns || [];
    const ci = data.bootstrap_ci || null;
    const n = states.length;
    if (!n) return;

    const flatCounts = counts.flat();
    const maxCount = Math.max(1, ...flatCounts);
    const flatAbsDelta = delta.flat().map((v) => Math.abs(v));
    const maxDelta = Math.max(0.05, ...flatAbsDelta);
    const flatAbsRet = condRet.flat().map((v) => Math.abs(v));
    const maxRet = Math.max(0.25, ...flatAbsRet);

    let html = `<table class="heatmap-table"><thead><tr><th class="row-hdr">From &darr; / To &rarr;</th>`;
    states.forEach((s) => {
        html += `<th><span class="regime-chip"><span class="regime-dot" style="background:${s.color}"></span>${s.short_name}</span></th>`;
    });
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < n; i++) {
        html += `<tr><th class="row-hdr"><span class="regime-chip"><span class="regime-dot" style="background:${states[i].color}"></span>${states[i].name}</span></th>`;
        for (let j = 0; j < n; j++) {
            const p = matrix[i][j];
            const c = counts[i]?.[j] ?? 0;
            const d = delta[i]?.[j] ?? 0;
            const r = condRet[i]?.[j] ?? 0;
            const hw = ci?.half_width?.[i]?.[j];
            const ciLow = ci?.low?.[i]?.[j];
            const ciHigh = ci?.high?.[i]?.[j];

            let bg = "rgba(30, 41, 59, 0.5)";
            let primary = "";
            let secondary = "";

            if (mode === "prob") {
                const alpha = 0.06 + 0.42 * p;
                bg = `rgba(185, 210, 242, ${alpha.toFixed(3)})`;
                primary = fmtPct(p, 1);
                secondary =
                    hw !== undefined
                        ? `±${(hw * 100).toFixed(1)}pp · n=${c}`
                        : `n=${c} · r̄ ${r >= 0 ? "+" : ""}${r.toFixed(2)}%`;
            } else if (mode === "counts") {
                const ratio = c / maxCount;
                const alpha = 0.06 + 0.44 * ratio;
                bg = `rgba(185, 210, 242, ${alpha.toFixed(3)})`;
                primary = c.toLocaleString();
                secondary = `${fmtPct(p, 1)} of row`;
            } else if (mode === "delta") {
                const ratio = Math.min(1, Math.abs(d) / maxDelta);
                const alpha = 0.08 + 0.46 * ratio;
                bg =
                    d >= 0
                        ? `rgba(45, 212, 160, ${alpha.toFixed(3)})`
                        : `rgba(251, 75, 110, ${alpha.toFixed(3)})`;
                primary = `${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}pp`;
                secondary = `P=${fmtPct(p, 1)}`;
            } else {
                const ratio = Math.min(1, Math.abs(r) / maxRet);
                const alpha = 0.08 + 0.46 * ratio;
                bg =
                    r >= 0
                        ? `rgba(45, 212, 160, ${alpha.toFixed(3)})`
                        : `rgba(251, 75, 110, ${alpha.toFixed(3)})`;
                primary = `${r >= 0 ? "+" : ""}${r.toFixed(2)}%`;
                secondary = `P=${fmtPct(p, 1)} (n=${c})`;
            }

            const ciText =
                ciLow !== undefined && ciHigh !== undefined
                    ? ` | 95% CI: [${fmtPct(ciLow, 1)}, ${fmtPct(ciHigh, 1)}]`
                    : "";
            const title =
                `${states[i].name} → ${states[j].name} | ` +
                `Prob: ${fmtPct(p, 2)}${ciText} | Count: ${c} | Delta vs π: ${d >= 0 ? "+" : ""}${(d * 100).toFixed(2)}pp | ` +
                `Mean next-day return: ${r >= 0 ? "+" : ""}${r.toFixed(3)}%`;

            html += `<td class="heatmap-cell" style="background:${bg}" title="${title}">` +
                `<div class="heatmap-primary">${primary}</div>` +
                `<div class="heatmap-secondary">${secondary}</div>` +
                `</td>`;
        }
        html += `</tr>`;
    }
    html += `</tbody></table>`;
    container.innerHTML = html;

    if (footnoteEl) {
        const explanations = {
            prob: "Showing conditional transition probabilities P(S_{t+1} = j | S_t = i) with 95% bootstrap half-width (±pp) and transition counts.",
            counts: "Showing raw historical transition frequencies across all clean consecutive trading days in the selected window.",
            delta: "Showing deviation from steady-state equilibrium (P_ij - π_j) in percentage points. Positive diagonals indicate regime persistence.",
            ret: "Showing average next-day market return realized whenever transition i → j occurred historically.",
        };
        footnoteEl.textContent = explanations[mode] || "";
    }
}

export function renderStatisticalDiagnostics(ckTableEl, modelCompTableEl, data) {
    if (ckTableEl) {
        const tbody = ckTableEl.querySelector("tbody");
        const ckRows = data.chapman_kolmogorov || [];
        if (tbody) {
            tbody.innerHTML = ckRows.length
                ? ckRows
                      .map((r) => {
                          const badge = r.consistent_markov
                              ? `<span class="pos mono" style="font-weight:700">Consistent</span>`
                              : `<span class="neu mono" style="font-weight:700">Memory Shift</span>`;
                          return `<tr>
                              <td class="mono">k = ${r.horizon}d</td>
                              <td class="num">${(r.l1_divergence * 100).toFixed(2)}pp</td>
                              <td class="num">${r.chi2_stat.toFixed(2)}</td>
                              <td class="num">${r.p_value < 0.001 ? "<0.001" : r.p_value.toFixed(3)}</td>
                              <td>${badge}</td>
                          </tr>`;
                      })
                      .join("")
                : `<tr><td colspan="5" class="muted-sm">Insufficient observations for k-step test.</td></tr>`;
        }
    }

    if (modelCompTableEl) {
        const tbody = modelCompTableEl.querySelector("tbody");
        const mcRows = data.model_comparison || [];
        if (tbody) {
            tbody.innerHTML = mcRows
                .map(
                    (r) => `<tr title="${r.scope || ""}">
                        <td style="font-weight:600">${r.model}</td>
                        <td class="num">${r.params}</td>
                        <td class="num">${r.log_likelihood.toFixed(1)}</td>
                        <td class="num">${r.aic.toFixed(1)}</td>
                        <td class="num">${r.bic.toFixed(1)}</td>
                    </tr>`
                )
                .join("");
        }
    }
}

export function renderMfptMatrix(container, data) {
    const states = data.states || [];
    const mfpt = data.mfpt || [];
    const n = states.length;
    if (!n || !mfpt.length) return;

    const finiteVals = mfpt.flat().filter((v) => typeof v === "number" && Number.isFinite(v));
    const maxVal = Math.max(1, ...finiteVals);

    let html = `<table class="heatmap-table"><thead><tr><th class="row-hdr">Start &darr; / Target &rarr;</th>`;
    states.forEach((s) => {
        html += `<th><span class="regime-chip"><span class="regime-dot" style="background:${s.color}"></span>${s.short_name}</span></th>`;
    });
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < n; i++) {
        html += `<tr><th class="row-hdr"><span class="regime-chip"><span class="regime-dot" style="background:${states[i].color}"></span>${states[i].short_name}</span></th>`;
        for (let j = 0; j < n; j++) {
            const val = mfpt[i]?.[j];
            const isDiag = i === j;
            const ratio = typeof val === "number" ? Math.min(1, val / maxVal) : 0;
            const bg = isDiag
                ? "rgba(245, 158, 11, 0.22)"
                : `rgba(56, 189, 248, ${(0.08 + 0.36 * (1 - ratio)).toFixed(3)})`;
            html += `<td class="heatmap-cell" style="background:${bg}" title="${isDiag ? "Mean recurrence time 1/π" : "Expected days to first hit"}">` +
                `<div class="heatmap-primary">${typeof val === "number" ? `${val.toFixed(1)}d` : "--"}</div>` +
                `<div class="heatmap-secondary">${isDiag ? "recurrence" : "first-hit"}</div>` +
                `</td>`;
        }
        html += `</tr>`;
    }
    html += `</tbody></table>`;
    container.innerHTML = html;
}

export function renderRegimeStatsTable(tableEl, data) {
    const tbody = tableEl.querySelector("tbody");
    if (!tbody) return;
    const rows = data.regime_stats || [];
    tbody.innerHTML = rows
        .map((r) => {
            const meanClass = r.mean_daily_return >= 0 ? "pos" : "neg";
            return `<tr>
                <td><span class="regime-chip"><span class="regime-dot" style="background:${r.color}"></span>${r.name}</span></td>
                <td class="num">${r.count.toLocaleString()}</td>
                <td class="num">${fmtPct(r.empirical_share, 1)}</td>
                <td class="num">${fmtPct(r.stationary_share, 1)}</td>
                <td class="num">${fmtPct(r.self_persistence, 1)}</td>
                <td class="num">${r.theoretical_sojourn.toFixed(2)}d</td>
                <td class="num">${r.empirical_avg_streak.toFixed(2)}d</td>
                <td class="num">${r.max_streak}d</td>
                <td class="num ${meanClass}">${fmtPct(r.mean_daily_return, 2, true)}</td>
                <td class="num">${fmtPct(r.daily_volatility, 2)}</td>
            </tr>`;
        })
        .join("");
}

export function renderSecondOrderTable(tableEl, badgeEl, data) {
    const thead = tableEl.querySelector("thead");
    const tbody = tableEl.querySelector("tbody");
    if (!thead || !tbody) return;

    const states = data.states || [];
    const secondOrder = data.second_order || { rows: [], avg_tv_divergence: 0 };

    if (badgeEl) {
        badgeEl.textContent = `Avg TV Shift: ${(secondOrder.avg_tv_divergence * 100).toFixed(1)}pp`;
    }

    thead.innerHTML = `<tr>
        <th>2-Day Sequence (S<sub>t-2</sub> &rarr; S<sub>t-1</sub>)</th>
        <th class="num">Samples</th>
        ${states.map((s) => `<th class="num">P(${s.short_name})</th>`).join("")}
        <th class="num">TV Shift vs 1st-Order</th>
    </tr>`;

    if (!secondOrder.rows || !secondOrder.rows.length) {
        tbody.innerHTML = `<tr><td colspan="${states.length + 3}" class="muted-sm">Not enough samples in this date window to evaluate 2nd-order streaks.</td></tr>`;
        return;
    }

    tbody.innerHTML = secondOrder.rows
        .slice(0, 10)
        .map((row) => {
            const probCells = row.probs
                .map((p, idx) => {
                    const deltaPp = (row.deltas[idx] || 0) * 100;
                    const cls = Math.abs(deltaPp) < 1.5 ? "muted-sm" : deltaPp > 0 ? "pos" : "neg";
                    return `<td class="num">${(p * 100).toFixed(1)}% <span class="${cls}" style="font-size:10.5px">(${deltaPp >= 0 ? "+" : ""}${deltaPp.toFixed(1)})</span></td>`;
                })
                .join("");

            const shiftPp = row.tv_divergence * 100;
            const shiftCls = shiftPp >= 6 ? "neu" : "";
            return `<tr>
                <td class="mono" style="font-weight:600">${row.pair_label}</td>
                <td class="num">${row.sample_size}</td>
                ${probCells}
                <td class="num ${shiftCls}">${shiftPp.toFixed(1)}pp</td>
            </tr>`;
        })
        .join("");
}
