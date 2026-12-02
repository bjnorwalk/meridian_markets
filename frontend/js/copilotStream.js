/**
 * copilotStream.js
 * ----------------
 * v13.5 Groq-Powered Grounded SSE Streaming Copilot Client & Drawer Controller.
 * Shared across Quant Pro (/) and Guided Investor (/simple).
 */

import { askCopilot, showToast } from "./api.js";

const API_BASE =
    window.location.protocol === "file:"
        ? "http://127.0.0.1:5000"
        : window.location.origin;

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function renderSafeMarkdown(text) {
    const safe = escapeHtml(text || "");
    return safe
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\n/g, "<br/>");
}

function providerLabel(provider, model) {
    if (provider === "groq") {
        const shortM = String(model || "llama-3.3-70b").replace(/-versatile$/i, "").toUpperCase();
        return `GROQ · ${shortM}`;
    }
    if (provider === "deterministic_fallback") return "DETERMINISTIC FALLBACK";
    return "DETERMINISTIC ENGINE";
}

/**
 * Create a streaming Copilot turn inside `feedEl` and consume POST /api/copilot/stream SSE frames.
 */
export async function runStreamingCopilotTurn({
    feedEl,
    query,
    payload,
}) {
    if (!feedEl) return null;
    const cleanQuery = String(query || "").trim();
    if (!cleanQuery) return null;

    const card = document.createElement("div");
    card.className = "copilot-turn";
    card.innerHTML = `
        <div class="copilot-turn-head">
            <div class="copilot-q mono">&gt; ${escapeHtml(cleanQuery)}</div>
            <span class="badge mono copilot-provider-badge">RUNNING TOOLS…</span>
        </div>
        <div class="copilot-a"><span class="muted-sm">Executing live Markov, FRED &amp; portfolio tools…</span></div>
        <div class="copilot-tools"></div>
    `;
    feedEl.appendChild(card);
    feedEl.scrollTop = feedEl.scrollHeight;

    const badgeEl = card.querySelector(".copilot-provider-badge");
    const ansEl = card.querySelector(".copilot-a");
    const toolsEl = card.querySelector(".copilot-tools");

    let accumulated = "";
    let metaData = null;

    try {
        const res = await fetch(`${API_BASE}/api/copilot/stream`, {
            method: "POST",
            credentials: "same-origin",
            headers: {
                "Content-Type": "application/json",
                Accept: "text/event-stream",
            },
            body: JSON.stringify({ ...payload, query: cleanQuery }),
        });

        if (!res.ok) {
            let errMsg = `HTTP ${res.status}`;
            try {
                const j = await res.json();
                if (j?.error) errMsg = j.error;
            } catch {
                // ignore
            }
            throw new Error(errMsg);
        }

        if (!res.body || !res.body.getReader) {
            // Fallback to JSON endpoint on browsers without ReadableStream
            const fallback = await askCopilot({ ...payload, query: cleanQuery });
            badgeEl.textContent = providerLabel(fallback.llm_provider, fallback.llm_model);
            badgeEl.classList.toggle("pos", fallback.llm_provider === "groq");
            ansEl.innerHTML = renderSafeMarkdown(fallback.answer);
            toolsEl.innerHTML = (fallback.tool_runs || [])
                .map((r) => `<span class="badge mono">${escapeHtml(r.tool)} · ${escapeHtml(r.run_id)}</span>`)
                .join(" ");
            feedEl.scrollTop = feedEl.scrollHeight;
            return fallback;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        const processFrame = (rawFrame) => {
            const lines = rawFrame.split(/\r?\n/);
            let evName = "message";
            const dataLines = [];
            for (const ln of lines) {
                if (ln.startsWith("event:")) evName = ln.slice(6).trim();
                else if (ln.startsWith("data:")) dataLines.push(ln.slice(5).trim());
            }
            if (!dataLines.length) return;
            let obj;
            try {
                obj = JSON.parse(dataLines.join("\n"));
            } catch {
                return;
            }

            if (evName === "meta") {
                metaData = obj;
                badgeEl.textContent = providerLabel(obj.llm_provider, obj.llm_model);
                badgeEl.classList.toggle("pos", obj.llm_provider === "groq");
                toolsEl.innerHTML = (obj.tool_runs || [])
                    .map((r) => `<span class="badge mono">${escapeHtml(r.tool)} · ${escapeHtml(r.run_id)}</span>`)
                    .join(" ");
                ansEl.innerHTML = `<span class="muted-sm">Synthesizing verified telemetry…</span>`;
            } else if (evName === "delta") {
                accumulated += obj.text || "";
                ansEl.innerHTML = renderSafeMarkdown(accumulated);
                feedEl.scrollTop = feedEl.scrollHeight;
            } else if (evName === "done") {
                if (obj.answer) accumulated = obj.answer;
                ansEl.innerHTML = renderSafeMarkdown(accumulated);
                const ms = obj.latency_ms ? ` · ${Math.round(obj.latency_ms)}ms` : "";
                badgeEl.textContent = `${providerLabel(obj.llm_provider, obj.llm_model)}${ms}`;
                badgeEl.classList.toggle("pos", obj.llm_provider === "groq");
                feedEl.scrollTop = feedEl.scrollHeight;
            }
        };

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parts = buffer.split(/\r?\n\r?\n/);
            buffer = parts.pop() || "";
            for (const frame of parts) {
                if (frame.trim()) processFrame(frame);
            }
        }
        if (buffer.trim()) processFrame(buffer);

        return { ...(metaData || {}), answer: accumulated };
    } catch (err) {
        ansEl.innerHTML = `<span class="neg">Copilot error: ${escapeHtml(err.message)}</span>`;
        badgeEl.textContent = "ERROR";
        showToast(`Copilot error: ${err.message}`, "error");
        return null;
    }
}
