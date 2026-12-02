/**
 * briefingsModal.js
 * -----------------
 * Shared Phase 14 (v12.0) UI module for BOTH Quant Pro (/) and Guided (/simple):
 *  1. Daily EOD Briefings & Multi-Channel Alert Delivery (Discord, Slack, Telegram, Webhook)
 *  2. Cryptographically Signed Read-Only Shareable Snapshots (with Hide-Dollar Privacy Mode)
 *  3. Automatic ?share=<token> HMAC-Verified Read-Only Snapshot Viewer
 */

import {
    createBriefingChannel,
    createShareSnapshot,
    deleteBriefingChannel,
    fetchBriefingPreview,
    fetchShares,
    fmtCurrency,
    fmtNum,
    fmtPct,
    resolveShareSnapshot,
    revokeShareSnapshot,
    runEodBriefing,
    showToast,
} from "./api.js";

let currentCtx = { dataset: "sp500", portfolioId: "", surface: "pro" };
let activeModalTab = "briefings";
let latestMarkdown = "";

function ensureModalDom() {
    if (document.getElementById("p14-hub-modal")) return;

    const hub = document.createElement("div");
    hub.className = "modal-backdrop hidden";
    hub.id = "p14-hub-modal";
    hub.setAttribute("role", "dialog");
    hub.setAttribute("aria-modal", "true");
    hub.setAttribute("aria-label", "Daily Briefings, Alert Channels and Shareable Snapshots");
    hub.innerHTML = `
        <div class="modal-card modal-card-wide" style="max-width:780px">
            <div class="modal-header">
                <div>
                    <h3>Daily EOD Briefings, Channels &amp; Shareable Snapshots</h3>
                    <p class="panel-subtitle">Automated idempotent Discord/Slack/Telegram alerts &amp; HMAC-SHA256 signed read-only links</p>
                </div>
                <button type="button" class="icon-close" id="p14-close-hub" aria-label="Close">&times;</button>
            </div>
            <div class="modal-body" style="max-height:76vh;overflow-y:auto">
                <div class="segmented" id="p14-tab-bar" style="margin-bottom:14px">
                    <button type="button" class="seg-btn active" data-p14-tab="briefings">Daily EOD Briefing &amp; Channels</button>
                    <button type="button" class="seg-btn" data-p14-tab="shares">Signed Shareable Snapshots</button>
                </div>

                <!-- TAB A: DAILY BRIEFING & ALERT CHANNELS -->
                <div id="p14-panel-briefings">
                    <div class="panel-header" style="padding-bottom:8px;margin-bottom:10px">
                        <div>
                            <div class="control-label">TODAY'S LIVE EOD BRIEFING PREVIEW</div>
                            <div class="muted-sm" id="p14-brief-headline">Loading latest briefing...</div>
                        </div>
                        <div class="inline-form-tight">
                            <button type="button" id="p14-copy-md-btn" class="btn btn-secondary btn-xs">Copy Markdown</button>
                            <button type="button" id="p14-dryrun-btn" class="btn btn-ghost btn-xs">Dry-Run Test</button>
                            <button type="button" id="p14-dispatch-btn" class="btn btn-primary btn-xs">Dispatch Now</button>
                        </div>
                    </div>
                    <pre id="p14-brief-md" class="mono" style="background:var(--bg-input);border:1px solid var(--border-subtle);border-radius:var(--radius-sm);padding:12px;font-size:11px;line-height:1.55;white-space:pre-wrap;max-height:190px;overflow-y:auto;margin:0 0 14px"></pre>

                    <div class="control-label" style="margin-bottom:6px">DELIVERY CHANNELS (DISCORD / SLACK / TELEGRAM / WEBHOOK)</div>
                    <form id="p14-channel-form" class="tx-inline-form" style="grid-template-columns:125px 150px 1fr auto">
                        <select id="p14-ch-type" class="input-field input-sm mono" aria-label="Channel type">
                            <option value="discord">Discord</option>
                            <option value="slack">Slack</option>
                            <option value="telegram">Telegram</option>
                            <option value="webhook">Webhook</option>
                            <option value="digest">In-App Digest</option>
                        </select>
                        <input type="text" id="p14-ch-name" class="input-field input-sm" placeholder="Channel label" required />
                        <input type="text" id="p14-ch-target" class="input-field input-sm mono" placeholder="Webhook URL or bot_token:chat_id" />
                        <button type="submit" class="btn btn-primary btn-xs">+ Add Channel</button>
                    </form>
                    <div id="p14-channels-list" class="record-list" style="max-height:140px;margin-bottom:14px"></div>

                    <div class="control-label" style="margin-bottom:6px">IDEMPOTENT DELIVERY LOG (AT-MOST-ONCE PER DAY)</div>
                    <div id="p14-deliveries-list" class="record-list" style="max-height:140px"></div>
                </div>

                <!-- TAB B: SIGNED READ-ONLY SHAREABLE SNAPSHOTS -->
                <div id="p14-panel-shares" class="hidden">
                    <form id="p14-share-form" class="stack-form" style="margin-bottom:14px;background:var(--bg-input);border:1px solid var(--border-subtle);border-radius:var(--radius-sm);padding:12px">
                        <div class="form-row-2">
                            <div class="field">
                                <label for="p14-share-type">Snapshot Type</label>
                                <select id="p14-share-type" class="input-field input-sm">
                                    <option value="portfolio_brief">Portfolio Health, Weights, X-Ray &amp; Crash Test</option>
                                    <option value="regime_brief">Market Weather &amp; Regime Outlook Brief</option>
                                </select>
                            </div>
                            <div class="field">
                                <label for="p14-share-exp">Link Expiration</label>
                                <select id="p14-share-exp" class="input-field input-sm">
                                    <option value="7">7 Days</option>
                                    <option value="30" selected>30 Days</option>
                                    <option value="0">Never Expires</option>
                                </select>
                            </div>
                        </div>
                        <div class="form-row-2" style="align-items:center">
                            <div class="field">
                                <label for="p14-share-title">Snapshot Title (optional)</label>
                                <input type="text" id="p14-share-title" class="input-field input-sm" placeholder="e.g. Q4 All-Weather Stress Brief" />
                            </div>
                            <label class="asset-check-pill" style="margin-top:16px;justify-content:flex-start">
                                <input type="checkbox" id="p14-share-mask" checked />
                                <span>Hide Dollar Amounts (Percentages Only &mdash; Privacy Mode)</span>
                            </label>
                        </div>
                        <button type="submit" id="p14-mint-share-btn" class="btn btn-primary btn-sm">Generate Signed Read-Only Link</button>
                    </form>

                    <div id="p14-latest-link-box" class="hidden" style="background:var(--bg-elevated);border:1px solid var(--bull);border-radius:var(--radius-sm);padding:10px 12px;margin-bottom:14px">
                        <div class="control-label" style="color:var(--bull);margin-bottom:4px">HMAC-SHA256 SIGNED LINK READY</div>
                        <div class="inline-form-tight" style="width:100%">
                            <input type="text" id="p14-latest-link-input" class="input-field input-sm mono" style="flex:1" readonly />
                            <button type="button" id="p14-copy-link-btn" class="btn btn-primary btn-xs">Copy URL</button>
                            <button type="button" id="p14-preview-link-btn" class="btn btn-secondary btn-xs">Preview</button>
                        </div>
                    </div>

                    <div class="control-label" style="margin-bottom:6px">ACTIVE &amp; REVOKED SHARE LINKS</div>
                    <div id="p14-shares-list" class="record-list" style="max-height:220px"></div>
                </div>
            </div>
        </div>
    `;
    document.body.appendChild(hub);

    // Read-Only Viewer Modal (for ?share=<token> or preview)
    const viewer = document.createElement("div");
    viewer.className = "modal-backdrop hidden";
    viewer.id = "p14-share-viewer-modal";
    viewer.setAttribute("role", "dialog");
    viewer.setAttribute("aria-modal", "true");
    viewer.setAttribute("aria-label", "Verified Read-Only Shared Snapshot");
    viewer.innerHTML = `
        <div class="modal-card modal-card-wide" style="max-width:820px">
            <div class="modal-header">
                <div>
                    <div class="inline-form-tight" style="gap:8px;margin-bottom:4px">
                        <span class="tlh-pill tlh-pill-clear">HMAC-SHA256 VERIFIED &middot; READ-ONLY</span>
                        <span class="badge mono hidden" id="p14-view-privacy-badge">PERCENTAGES ONLY</span>
                    </div>
                    <h3 id="p14-view-title">Shared Snapshot</h3>
                    <p class="panel-subtitle mono" id="p14-view-meta">--</p>
                </div>
                <button type="button" class="icon-close" id="p14-close-viewer" aria-label="Close">&times;</button>
            </div>
            <div class="modal-body" id="p14-view-body" style="max-height:74vh;overflow-y:auto"></div>
        </div>
    `;
    document.body.appendChild(viewer);

    wireHubEvents();
}

function fullShareUrl(shareObj) {
    const path = currentCtx.surface === "guided" ? shareObj.share_path_guided : shareObj.share_path_pro;
    return `${window.location.origin}${path}`;
}

function renderChannelsAndDeliveries(channels = [], deliveries = []) {
    const chBox = document.getElementById("p14-channels-list");
    if (chBox && Array.isArray(channels)) {
        chBox.innerHTML = channels.length
            ? channels
                  .map(
                      (c) => `<div class="record-item">
                          <div>
                              <span class="badge mono" style="margin-right:6px">${c.channel_type.toUpperCase()}</span>
                              <strong>${c.name}</strong>
                              <div class="mono muted-sm" style="font-size:10.5px">${c.target_masked}</div>
                          </div>
                          <button type="button" class="btn btn-ghost btn-xs neg" data-p14-del-ch="${c.id}">Remove</button>
                      </div>`
                  )
                  .join("")
            : `<div class="muted-sm">No external webhook channels yet — Dispatch Now logs an idempotent In-App Daily Digest automatically.</div>`;

        chBox.querySelectorAll("[data-p14-del-ch]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                try {
                    await deleteBriefingChannel(Number(btn.getAttribute("data-p14-del-ch")));
                    showToast("Removed alert delivery channel.", "info");
                    await refreshBriefingsTab();
                } catch (err) {
                    showToast(err.message, "error");
                }
            });
        });
    }

    const delBox = document.getElementById("p14-deliveries-list");
    if (delBox) {
        delBox.innerHTML = deliveries.length
            ? deliveries
                  .slice(0, 15)
                  .map((d) => {
                      const cls = d.status === "delivered" ? "pos" : d.status === "failed" ? "neg" : "neu";
                      return `<div class="record-item">
                          <div>
                              <span class="mono muted-sm">[${d.eval_date}]</span>
                              <strong>${d.channel_name}</strong>
                              <span class="mono ${cls}" style="margin-left:6px;font-size:10.5px">${d.status.toUpperCase()}</span>
                              <div class="muted-sm" style="font-size:10.5px">${d.summary_text}</div>
                          </div>
                          <span class="mono muted-sm" style="font-size:10px">${d.channel_type}</span>
                      </div>`;
                  })
                  .join("")
            : `<div class="muted-sm">No dispatches logged yet. Click Dry-Run Test or Dispatch Now above.</div>`;
    }
}

function renderSharesList(shares = []) {
    const box = document.getElementById("p14-shares-list");
    if (!box) return;
    if (!shares.length) {
        box.innerHTML = `<div class="muted-sm">No shared snapshots created yet. Generate one above to share a read-only brief!</div>`;
        return;
    }
    box.innerHTML = shares
        .map((s) => {
            const url = fullShareUrl(s);
            const statusHtml = s.revoked
                ? `<span class="tlh-pill tlh-pill-wash">REVOKED</span>`
                : `<span class="tlh-pill tlh-pill-clear">ACTIVE &middot; ${s.view_count} views</span>`;
            const maskBadge = s.mask_dollars ? `<span class="badge mono">NO $</span>` : "";
            return `<div class="record-item">
                <div>
                    <div class="inline-form-tight" style="gap:6px">
                        <strong>${s.title}</strong>
                        ${statusHtml}
                        ${maskBadge}
                    </div>
                    <div class="mono muted-sm" style="font-size:10px">${s.snapshot_type} &middot; ${url}</div>
                </div>
                <div class="inline-form-tight" style="gap:4px">
                    ${s.revoked ? "" : `<button type="button" class="btn btn-secondary btn-xs" data-p14-copy-url="${url}">Copy</button>`}
                    ${s.revoked ? "" : `<button type="button" class="btn btn-ghost btn-xs" data-p14-open-tok="${s.token}">View</button>`}
                    ${s.revoked ? "" : `<button type="button" class="btn btn-ghost btn-xs neg" data-p14-revoke="${s.id}">Revoke</button>`}
                </div>
            </div>`;
        })
        .join("");

    box.querySelectorAll("[data-p14-copy-url]").forEach((b) => {
        b.addEventListener("click", () => {
            navigator.clipboard?.writeText(b.getAttribute("data-p14-copy-url")).catch(() => {});
            showToast("Copied signed read-only share URL!", "success");
        });
    });
    box.querySelectorAll("[data-p14-open-tok]").forEach((b) => {
        b.addEventListener("click", () => openReadOnlyShareViewer(b.getAttribute("data-p14-open-tok")));
    });
    box.querySelectorAll("[data-p14-revoke]").forEach((b) => {
        b.addEventListener("click", async () => {
            try {
                const res = await revokeShareSnapshot(b.getAttribute("data-p14-revoke"));
                renderSharesList(res.shares || []);
                showToast("Revoked share link — viewers can no longer access it.", "info");
            } catch (err) {
                showToast(err.message, "error");
            }
        });
    });
}

async function refreshBriefingsTab() {
    try {
        const res = await fetchBriefingPreview({
            dataset: currentCtx.dataset || "sp500",
            portfolio_id: currentCtx.portfolioId || "",
        });
        const br = res.briefing || {};
        latestMarkdown = br.markdown || "";
        const hl = document.getElementById("p14-brief-headline");
        const md = document.getElementById("p14-brief-md");
        if (hl) hl.textContent = br.headline || "Daily Briefing Ready";
        if (md) md.textContent = latestMarkdown;
        renderChannelsAndDeliveries(res.channels || [], res.deliveries || []);
    } catch (err) {
        showToast(`Briefings error: ${err.message}`, "error");
    }
}

async function refreshSharesTab() {
    try {
        const res = await fetchShares();
        renderSharesList(res.shares || []);
    } catch (err) {
        showToast(`Shares error: ${err.message}`, "error");
    }
}

function switchHubTab(tabName) {
    activeModalTab = tabName;
    document.querySelectorAll("#p14-tab-bar .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-p14-tab") === tabName);
    });
    document.getElementById("p14-panel-briefings")?.classList.toggle("hidden", tabName !== "briefings");
    document.getElementById("p14-panel-shares")?.classList.toggle("hidden", tabName !== "shares");
    if (tabName === "briefings") refreshBriefingsTab();
    else refreshSharesTab();
}

function wireHubEvents() {
    const hub = document.getElementById("p14-hub-modal");
    const viewer = document.getElementById("p14-share-viewer-modal");

    document.getElementById("p14-close-hub")?.addEventListener("click", () => hub?.classList.add("hidden"));
    hub?.addEventListener("click", (e) => { if (e.target === hub) hub.classList.add("hidden"); });

    document.getElementById("p14-close-viewer")?.addEventListener("click", () => viewer?.classList.add("hidden"));
    viewer?.addEventListener("click", (e) => { if (e.target === viewer) viewer.classList.add("hidden"); });

    document.querySelectorAll("#p14-tab-bar .seg-btn").forEach((b) => {
        b.addEventListener("click", () => switchHubTab(b.getAttribute("data-p14-tab")));
    });

    document.getElementById("p14-copy-md-btn")?.addEventListener("click", () => {
        if (!latestMarkdown) return;
        navigator.clipboard?.writeText(latestMarkdown).catch(() => {});
        showToast("Copied Markdown EOD briefing to clipboard.", "success");
    });

    const triggerDispatch = async (dryRun) => {
        try {
            const res = await runEodBriefing({
                dataset: currentCtx.dataset || "sp500",
                portfolio_id: currentCtx.portfolioId || "",
                dry_run: dryRun,
            });
            const d = res.dispatch || {};
            await refreshBriefingsTab();
            if (d.sent_count > 0) {
                showToast(
                    `${dryRun ? "Dry-run verified" : "Dispatched"} ${d.sent_count} briefing(s) for ${d.eval_date}.`,
                    "success"
                );
            } else if (d.skipped_duplicate_count > 0) {
                showToast(`Already delivered for ${d.eval_date} — idempotency guard skipped ${d.skipped_duplicate_count} duplicate(s).`, "info");
            }
        } catch (err) {
            showToast(`Dispatch failed: ${err.message}`, "error");
        }
    };
    document.getElementById("p14-dryrun-btn")?.addEventListener("click", () => triggerDispatch(true));
    document.getElementById("p14-dispatch-btn")?.addEventListener("click", () => triggerDispatch(false));

    document.getElementById("p14-channel-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const channel_type = document.getElementById("p14-ch-type")?.value || "discord";
        const name = document.getElementById("p14-ch-name")?.value.trim() || "";
        const target = document.getElementById("p14-ch-target")?.value.trim() || "";
        try {
            await createBriefingChannel({ channel_type, name, target, include_eod_briefing: true });
            document.getElementById("p14-ch-name").value = "";
            document.getElementById("p14-ch-target").value = "";
            showToast(`Added ${channel_type.toUpperCase()} channel "${name}".`, "success");
            await refreshBriefingsTab();
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    let latestShareToken = "";
    document.getElementById("p14-share-form")?.addEventListener("submit", async (e) => {
        e.preventDefault();
        const snapshot_type = document.getElementById("p14-share-type")?.value || "portfolio_brief";
        const expires_in_days = parseInt(document.getElementById("p14-share-exp")?.value || "30", 10);
        const title = document.getElementById("p14-share-title")?.value.trim() || "";
        const mask_dollars = Boolean(document.getElementById("p14-share-mask")?.checked);
        try {
            const res = await createShareSnapshot({
                dataset: currentCtx.dataset || "sp500",
                portfolio_id: currentCtx.portfolioId || "",
                snapshot_type,
                title,
                mask_dollars,
                expires_in_days,
            });
            const sh = res.share;
            latestShareToken = sh.token;
            const url = fullShareUrl(sh);
            document.getElementById("p14-latest-link-input").value = url;
            document.getElementById("p14-latest-link-box")?.classList.remove("hidden");
            document.getElementById("p14-share-title").value = "";
            renderSharesList(res.shares || []);
            showToast("Minted HMAC-SHA256 signed read-only snapshot link!", "success");
        } catch (err) {
            showToast(err.message, "error");
        }
    });

    document.getElementById("p14-copy-link-btn")?.addEventListener("click", () => {
        const val = document.getElementById("p14-latest-link-input")?.value;
        if (val) {
            navigator.clipboard?.writeText(val).catch(() => {});
            showToast("Copied signed URL to clipboard!", "success");
        }
    });
    document.getElementById("p14-preview-link-btn")?.addEventListener("click", () => {
        if (latestShareToken) openReadOnlyShareViewer(latestShareToken);
    });
}

export async function openReadOnlyShareViewer(token) {
    ensureModalDom();
    const viewer = document.getElementById("p14-share-viewer-modal");
    const bodyEl = document.getElementById("p14-view-body");
    const titleEl = document.getElementById("p14-view-title");
    const metaEl = document.getElementById("p14-view-meta");
    const privBadge = document.getElementById("p14-view-privacy-badge");
    if (!viewer || !bodyEl) return;

    try {
        const res = await resolveShareSnapshot(token);
        const snap = res.snapshot || {};
        const createdStr = new Date((res.created_at || 0) * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";
        titleEl.textContent = res.title || "Shared Snapshot";
        metaEl.textContent = `Frozen ${createdStr} · Views: ${res.view_count} · Strictly Read-Only`;
        privBadge?.classList.toggle("hidden", !res.mask_dollars);

        if (res.snapshot_type === "portfolio_brief") {
            const s = snap.summary || {};
            const h = snap.health || {};
            const holdings = snap.holdings || [];
            const crash = snap.crash_test?.scenarios || [];
            const acct = snap.accounting || {};
            const navTxt = res.mask_dollars || s.total_nav === null ? "Hidden (Privacy)" : fmtCurrency(s.total_nav);

            bodyEl.innerHTML = `
                <div class="mc-kpi-strip" style="grid-template-columns: repeat(4, minmax(0, 1fr)); margin-bottom:14px">
                    <div class="mini-kpi">
                        <span class="mini-label">HEALTH GRADE</span>
                        <span class="mini-val mono pos">${h.grade || "--"} (${h.score ?? "--"})</span>
                        <span class="mini-sub">${h.summary || ""}</span>
                    </div>
                    <div class="mini-kpi">
                        <span class="mini-label">PORTFOLIO VALUE</span>
                        <span class="mini-val mono">${navTxt}</span>
                        <span class="mini-sub mono">Cash ${fmtPct(s.cash_weight, 1)}</span>
                    </div>
                    <div class="mini-kpi">
                        <span class="mini-label">TWR / SHARPE</span>
                        <span class="mini-val mono">${fmtPct(acct.twr_xirr?.twr_annualized ?? s.cagr, 1, true)}</span>
                        <span class="mini-sub mono">Sharpe ${fmtNum(s.sharpe, 2)} · Vol ${fmtPct(s.annualized_volatility, 1)}</span>
                    </div>
                    <div class="mini-kpi">
                        <span class="mini-label">OVERLAP X-RAY</span>
                        <span class="mini-val mono">${acct.overlap_xray?.overlap_grade || "Clean"}</span>
                        <span class="mini-sub mono">Score ${acct.overlap_xray?.overlap_score ?? 0}/100</span>
                    </div>
                </div>
                <div class="control-label" style="margin-bottom:6px">ALLOCATION WEIGHTS &amp; RISK SHARE</div>
                <div class="table-scroll" style="margin-bottom:14px">
                    <table class="data-table">
                        <thead><tr><th>Holding</th><th class="num">Weight</th><th class="num">Risk Share</th><th class="num">Return</th></tr></thead>
                        <tbody>
                            ${holdings
                                .map(
                                    (r) => `<tr>
                                        <td><strong>${r.name}</strong></td>
                                        <td class="num mono">${fmtPct(r.weight, 1)}</td>
                                        <td class="num mono">${fmtPct(r.risk_contribution, 1)}</td>
                                        <td class="num mono ${(r.unrealized_pct ?? 0) >= 0 ? "pos" : "neg"}">${fmtPct(r.unrealized_pct, 1, true)}</td>
                                    </tr>`
                                )
                                .join("")}
                        </tbody>
                    </table>
                </div>
                ${
                    crash.length
                        ? `<div class="control-label" style="margin-bottom:6px">HISTORICAL CRASH TEST RESILIENCE</div>
                           <div class="crash-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr))">
                               ${crash
                                   .slice(0, 3)
                                   .map(
                                       (sc) => `<div class="crash-card">
                                           <strong>${sc.name}</strong>
                                           <div class="mono neg" style="font-size:15px;font-weight:700;margin:4px 0">${fmtPct(sc.portfolio_pct, 1, true)}</div>
                                           <div class="mono ${(sc.cushion_vs_sp500 ?? 0) >= 0 ? "pos" : "neg"}" style="font-size:11px">
                                               ${(sc.cushion_vs_sp500 ?? 0) >= 0 ? "+" : ""}${fmtPct(sc.cushion_vs_sp500, 1)} vs S&amp;P 500
                                           </div>
                                       </div>`
                                   )
                                   .join("")}
                           </div>`
                        : ""
                }
            `;
        } else {
            const meta = snap.metadata || {};
            const w = snap.weather || {};
            const ctx = snap.context || {};
            bodyEl.innerHTML = `
                <div class="mc-kpi-strip" style="grid-template-columns: repeat(3, minmax(0, 1fr)); margin-bottom:14px">
                    <div class="mini-kpi">
                        <span class="mini-label">MARKET WEATHER</span>
                        <span class="mini-val" style="color:${w.color || "var(--text-primary)"}">${w.weather || meta.current_state || "--"}</span>
                        <span class="mini-sub">${w.headline || ""}</span>
                    </div>
                    <div class="mini-kpi">
                        <span class="mini-label">LATEST CLOSE</span>
                        <span class="mini-val mono">${fmtNum(meta.latest_close, 2)}</span>
                        <span class="mini-sub mono">${fmtPct(meta.latest_return, 2, true)} (${meta.latest_date || ""})</span>
                    </div>
                    <div class="mini-kpi">
                        <span class="mini-label">RISK / 20D VOL</span>
                        <span class="mini-val">${ctx.risk_tier || "Moderate"}</span>
                        <span class="mini-sub mono">${fmtPct(ctx.vol_20d, 1)} ann. vol</span>
                    </div>
                </div>
                <div class="methodology-box" style="margin-bottom:12px">${w.guidance || ""}</div>
                <ul class="guidance-list">${(snap.recommendations || []).map((r) => `<li>${r}</li>`).join("")}</ul>
            `;
        }

        viewer.classList.remove("hidden");
    } catch (err) {
        showToast(`Shared snapshot error: ${err.message}`, "error");
    }
}

export function openBriefingsModal({ dataset = "sp500", portfolioId = "", surface = "pro", initialTab = "briefings" } = {}) {
    ensureModalDom();
    currentCtx = { dataset, portfolioId, surface };
    document.getElementById("p14-hub-modal")?.classList.remove("hidden");
    switchHubTab(initialTab);
}

export function checkAndRenderSharedSnapshot() {
    const tok = new URLSearchParams(window.location.search).get("share");
    if (tok && tok.includes(".")) {
        openReadOnlyShareViewer(tok);
    }
}
