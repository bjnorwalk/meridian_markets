/**
 * liveQuotes.js
 * -------------
 * v12.5 Real-Time SSE Quote Stream, FRED Macro Regime Strip & Finnhub Intelligence Strip.
 * Shared cleanly across both Quant Pro (/) and Guided Investor (/simple).
 */

import {
    fetchFredMacro,
    fetchMarketIntelligence,
    fmtNum,
    fmtPct,
    getQuoteStreamUrl,
} from "./api.js";

let activeEventSource = null;
let activeStreamKey = "";
let reconnectTimer = null;
const lastPrices = new Map();

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function formatMcap(millions) {
    if (millions === null || millions === undefined || Number.isNaN(Number(millions))) return "--";
    const m = Number(millions);
    if (m >= 1_000_000) return `$${(m / 1_000_000).toFixed(2)}T`;
    if (m >= 1_000) return `$${(m / 1_000).toFixed(1)}B`;
    return `$${m.toFixed(0)}M`;
}

/**
 * Subscribe to the shared /api/quotes/stream SSE endpoint and tick tape pills in place.
 */
export function startLiveQuoteStream({
    tapeContainerId,
    symbolAttr = "data-pt-sym",
    symbols = [],
    interval = 15,
    onQuotes = null,
} = {}) {
    const cleanSyms = [...new Set((symbols || []).map((s) => String(s || "").trim().toUpperCase()).filter(Boolean))];
    if (!cleanSyms.length) return;
    const key = `${tapeContainerId}:${cleanSyms.join(",")}`;
    if (activeEventSource && activeStreamKey === key && activeEventSource.readyState !== 2) {
        return;
    }

    stopLiveQuoteStream();
    activeStreamKey = key;

    const connect = () => {
        if (document.hidden) return;
        const url = getQuoteStreamUrl(cleanSyms, interval);
        try {
            const es = new EventSource(url);
            activeEventSource = es;

            const handlePayload = (raw) => {
                let data;
                try {
                    data = JSON.parse(raw);
                } catch {
                    return;
                }
                const quotes = data?.quotes || [];
                const container = document.getElementById(tapeContainerId);
                if (container && quotes.length) {
                    quotes.forEach((q) => {
                        const sym = String(q.symbol || "").toUpperCase();
                        const pill = container.querySelector(`[${symbolAttr}="${CSS.escape(sym)}"]`);
                        if (!pill) return;
                        const pxEl = pill.querySelector(".tape-px");
                        const chgEl = pill.querySelector(".pos, .neg");
                        const prevPx = lastPrices.get(sym);
                        if (pxEl && q.price > 0) {
                            pxEl.textContent = fmtNum(q.price, q.price >= 1000 ? 2 : 2);
                        }
                        if (chgEl && q.day_change_pct !== undefined) {
                            const up = Number(q.day_change_pct) >= 0;
                            chgEl.className = `mono ${up ? "pos" : "neg"}`;
                            chgEl.textContent = fmtPct(q.day_change_pct, 2, true);
                        }
                        if (prevPx !== undefined && Math.abs(q.price - prevPx) > 1e-6) {
                            const flashCls = q.price > prevPx ? "tick-flash-up" : "tick-flash-down";
                            pill.classList.remove("tick-flash-up", "tick-flash-down");
                            void pill.offsetWidth;
                            pill.classList.add(flashCls);
                            window.setTimeout(() => pill.classList.remove(flashCls), 650);
                        }
                        lastPrices.set(sym, q.price);
                        if (q.source) {
                            pill.title = `${sym} · ${q.source.toUpperCase()} (${q.is_live ? "Live" : "Cached"})`;
                        }
                    });
                }
                if (typeof onQuotes === "function") {
                    onQuotes(data);
                }
            };

            es.addEventListener("quotes", (ev) => handlePayload(ev.data));
            es.onerror = () => {
                es.close();
                activeEventSource = null;
                if (!document.hidden && activeStreamKey === key) {
                    reconnectTimer = window.setTimeout(connect, 18000);
                }
            };
        } catch {
            // EventSource unsupported or blocked — degrade silently
        }
    };

    connect();
}

export function stopLiveQuoteStream() {
    if (reconnectTimer) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
    if (activeEventSource) {
        activeEventSource.close();
        activeEventSource = null;
    }
    activeStreamKey = "";
}

/**
 * Load & render the FRED Macro Regime Strip (T10Y2Y, HY Credit OAS, 10Y Treasury, USD Broad).
 */
export async function hydrateFredMacroStrip(containerId, { refresh = false } = {}) {
    const el = document.getElementById(containerId);
    if (!el) return null;
    try {
        const data = await fetchFredMacro(refresh);
        if (!data?.available || !(data.indicators || []).length) {
            el.classList.add("hidden");
            return data;
        }
        el.classList.remove("hidden");
        const toneCls =
            data.backdrop_tone === "positive"
                ? "pos"
                : data.backdrop_tone === "negative"
                ? "neg"
                : "muted-sm";
        const pills = (data.indicators || [])
            .map((ind) => {
                const unit = ind.unit === "%" ? "%" : "";
                const signed = ind.series_id === "T10Y2Y" && ind.latest > 0 ? "+" : "";
                const stCls =
                    ind.tone === "positive" ? "pos" : ind.tone === "negative" ? "neg" : "muted-sm";
                const d20 =
                    ind.delta_20d !== undefined && ind.delta_20d !== null
                        ? `${ind.delta_20d >= 0 ? "+" : ""}${Number(ind.delta_20d).toFixed(2)}${unit} 20D`
                        : "";
                return `<div class="macro-fred-pill" title="${escapeHtml(ind.full_name)} (${escapeHtml(ind.series_id)}) as of ${escapeHtml(ind.as_of_date)} · ${d20}">
                    <span class="macro-fred-lbl">${escapeHtml(ind.label)}</span>
                    <span class="mono macro-fred-val">${signed}${fmtNum(ind.latest, 2)}${unit}</span>
                    <span class="mono macro-fred-st ${stCls}">${escapeHtml(ind.status || "")}</span>
                </div>`;
            })
            .join("");

        const tagLabel = data.fred_api_connected ? "FRED MACRO" : "LIVE MACRO";
        el.innerHTML = `
            <div class="macro-fred-head">
                <span class="macro-fred-tag mono">${tagLabel}</span>
                <span class="mono ${toneCls} macro-fred-backdrop">${escapeHtml(data.backdrop)} (${data.stress_score}/100)</span>
            </div>
            <div class="macro-fred-items">${pills}</div>
        `;
        return data;
    } catch {
        el.classList.add("hidden");
        return null;
    }
}

/**
 * Load & render Finnhub Market Intelligence (Valuation Metrics + Upcoming Earnings + Industry)
 * into a clean compact strip without layout bloat.
 */
export async function hydrateMarketIntelStrip(containerId, { dataset = "", symbol = "" } = {}) {
    const el = document.getElementById(containerId);
    if (!el) return null;
    try {
        const data = await fetchMarketIntelligence({ dataset, symbol });
        const prof = data?.profile || {};
        const m = data?.metrics || {};
        const earn = data?.upcoming_earnings || null;

        const chips = [];
        if (prof.industry) chips.push({ lbl: "SECTOR", val: prof.industry });
        if (prof.market_cap_usd_m) chips.push({ lbl: "MKT CAP", val: formatMcap(prof.market_cap_usd_m) });
        if (m.pe_ttm !== null && m.pe_ttm !== undefined) chips.push({ lbl: "P/E (TTM)", val: `${fmtNum(m.pe_ttm, 1)}x` });
        if (m.beta !== null && m.beta !== undefined) chips.push({ lbl: "BETA", val: fmtNum(m.beta, 2) });
        if (m.dividend_yield_pct !== null && m.dividend_yield_pct !== undefined) {
            chips.push({ lbl: "DIV YIELD", val: `${fmtNum(m.dividend_yield_pct, 2)}%` });
        }
        if (earn && earn.date) {
            const est = earn.eps_estimate !== null && earn.eps_estimate !== undefined ? ` · Est $${fmtNum(earn.eps_estimate, 2)}` : "";
            chips.push({ lbl: "NEXT EARNINGS", val: `${earn.date}${est}`, highlight: true });
        }

        if (!chips.length) {
            el.classList.add("hidden");
            return data;
        }
        el.classList.remove("hidden");
        el.innerHTML = `
            <span class="intel-strip-badge mono">${escapeHtml((data.provider || "FINNHUB").toUpperCase())} · ${escapeHtml(data.finnhub_symbol || data.symbol)}</span>
            <div class="intel-strip-items">
                ${chips
                    .map(
                        (c) => `<span class="intel-chip ${c.highlight ? "intel-chip-earn" : ""}">
                            <span class="intel-chip-lbl">${escapeHtml(c.lbl)}</span>
                            <span class="mono intel-chip-val">${escapeHtml(c.val)}</span>
                        </span>`
                    )
                    .join("")}
            </div>
        `;
        return data;
    } catch {
        el.classList.add("hidden");
        return null;
    }
}
