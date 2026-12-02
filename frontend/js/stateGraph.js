/**
 * stateGraph.js
 * -------------
 * Minimal Cyber-Sigilism SVG State-Transition Astrolabe:
 * - Subtle sacred-geometry orbit rings & crosshair meridians
 * - Elongated needle-dart arrowheads and tapered directional Bézier flows
 * - Chrome-ringed regime nodes with cardinal thorn ticks scaled by stationary π
 * - Hover/click to isolate outgoing sigil flows & inspect expected streak duration
 */

import { fmtPct, hexToRgba } from "./api.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
    if (text !== null) el.textContent = text;
    return el;
}

function getLayoutPositions(n, width, height) {
    const cx = width / 2;
    const cy = height / 2 + 4;
    if (n === 3) {
        return [
            { x: cx - 102, y: cy + 56 },
            { x: cx, y: cy - 66 },
            { x: cx + 102, y: cy + 56 },
        ];
    }
    if (n === 4) {
        return [
            { x: cx - 96, y: cy + 56 },
            { x: cx - 96, y: cy - 56 },
            { x: cx + 96, y: cy - 56 },
            { x: cx + 96, y: cy + 56 },
        ];
    }
    const radius = Math.min(width, height) * 0.29;
    const pts = [];
    for (let i = 0; i < n; i++) {
        const angle = -Math.PI / 2 + (2 * Math.PI * i) / n;
        pts.push({
            x: cx + radius * Math.cos(angle),
            y: cy + radius * Math.sin(angle),
        });
    }
    return pts;
}

export function renderStateGraph(container, inspectorEl, badgeEl, data, onSelectState) {
    container.innerHTML = "";
    const states = data.states || [];
    const matrix = data.matrix || [];
    const stationary = data.stationary || [];
    const regimeStats = data.regime_stats || [];
    const n = states.length;
    if (!n) return;

    const isLight = document.body.classList.contains("theme-light");
    const nodeTextPrimary = isLight ? "#0f1318" : "#eef2f7";
    const nodeTextSub = isLight ? "#475569" : "#98a4b6";
    const edgeLblColor = isLight ? "#334155" : "#cbd5e1";
    const filigreeStroke = isLight ? "rgba(15, 18, 24, 0.12)" : "rgba(216, 228, 245, 0.11)";
    const nodeFillBase = isLight ? "#fbfaf7" : "#07090d";

    const width = 460;
    const height = 316;
    const cx = width / 2;
    const cy = height / 2 + 4;
    const positions = getLayoutPositions(n, width, height);

    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}` });
    const defs = svgEl("defs");

    // Razor-sharp thorn-dart arrowheads per source state
    states.forEach((st, idx) => {
        const marker = svgEl("marker", {
            id: `arrow-state-${idx}`,
            viewBox: "0 0 12 10",
            refX: "10.5",
            refY: "5",
            markerWidth: "6",
            markerHeight: "5",
            orient: "auto-start-reverse",
        });
        marker.appendChild(
            svgEl("path", {
                d: "M 0 2 L 12 5 L 0 8 L 3.2 5 Z",
                fill: st.color,
            })
        );
        defs.appendChild(marker);
    });
    svg.appendChild(defs);

    // Layer 0: Minimal cyber-sigil astrolabe backdrop (concentric orbits + hairline meridians)
    const backdrop = svgEl("g", { fill: "none", stroke: filigreeStroke, "stroke-width": "0.75" });
    backdrop.appendChild(svgEl("circle", { cx, cy, r: 122, "stroke-dasharray": "2 6" }));
    backdrop.appendChild(svgEl("circle", { cx, cy, r: 74, opacity: "0.55" }));
    backdrop.appendChild(svgEl("line", { x1: cx - 175, y1: cy, x2: cx + 175, y2: cy, opacity: "0.45" }));
    backdrop.appendChild(svgEl("line", { x1: cx, y1: cy - 138, x2: cx, y2: cy + 138, opacity: "0.45" }));
    // Center needle diamond
    backdrop.appendChild(
        svgEl("path", {
            d: `M ${cx} ${cy - 8} L ${cx + 5} ${cy} L ${cx} ${cy + 8} L ${cx - 5} ${cy} Z`,
            stroke: filigreeStroke,
            "stroke-width": "0.9",
        })
    );
    svg.appendChild(backdrop);

    const nodeRadii = states.map((_, i) => {
        const pi = stationary[i] ?? 1 / n;
        return Math.round(21 + Math.sqrt(Math.max(0.02, pi)) * 17);
    });

    const edgeGroup = svgEl("g", { class: "graph-edges" });
    const labelGroup = svgEl("g", { class: "graph-labels" });
    const nodeGroup = svgEl("g", { class: "graph-nodes" });

    const edgeEls = [];

    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
            const prob = matrix[i]?.[j] ?? 0;
            if (prob < 0.015) continue;

            const src = positions[i];
            const dst = positions[j];
            const rSrc = nodeRadii[i];
            const rDst = nodeRadii[j];
            const strokeW = 1.0 + prob * 3.2;
            const baseOpacity = Math.min(0.92, 0.24 + prob * 0.78);

            if (i === j) {
                let dx = src.x - cx;
                let dy = src.y - cy;
                const dist = Math.hypot(dx, dy) || 1;
                dx /= dist;
                dy /= dist;
                const perpX = -dy;
                const perpY = dx;

                const startX = src.x + (dx * 0.72 + perpX * 0.5) * rSrc;
                const startY = src.y + (dy * 0.72 + perpY * 0.5) * rSrc;
                const endX = src.x + (dx * 0.72 - perpX * 0.5) * rSrc;
                const endY = src.y + (dy * 0.72 - perpY * 0.5) * rSrc;
                const loopReach = rSrc + 30;
                const c1x = src.x + dx * loopReach + perpX * 22;
                const c1y = src.y + dy * loopReach + perpY * 22;
                const c2x = src.x + dx * loopReach - perpX * 22;
                const c2y = src.y + dy * loopReach - perpY * 22;

                const path = svgEl("path", {
                    d: `M ${startX.toFixed(1)} ${startY.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${endX.toFixed(1)} ${endY.toFixed(1)}`,
                    fill: "none",
                    stroke: states[i].color,
                    "stroke-width": strokeW.toFixed(2),
                    "stroke-opacity": baseOpacity.toFixed(2),
                    "marker-end": `url(#arrow-state-${i})`,
                });
                edgeGroup.appendChild(path);

                const lx = src.x + dx * (rSrc + 25);
                const ly = src.y + dy * (rSrc + 25);
                const lbl = svgEl(
                    "text",
                    {
                        x: lx.toFixed(1),
                        y: (ly + 3).toFixed(1),
                        "text-anchor": "middle",
                        fill: isLight ? nodeTextPrimary : states[i].color,
                        "font-size": "9.5",
                        "font-family": "var(--font-mono)",
                        "font-weight": "700",
                    },
                    `${Math.round(prob * 100)}%`
                );
                labelGroup.appendChild(lbl);
                edgeEls.push({ from: i, to: j, path, lbl, baseOpacity, defaultLblOpacity: 0.95 });
            } else {
                const dx = dst.x - src.x;
                const dy = dst.y - src.y;
                const dist = Math.hypot(dx, dy) || 1;
                const ux = dx / dist;
                const uy = dy / dist;
                const nx = -uy;
                const ny = ux;

                const curveOffset = n <= 3 ? 22 : 16;
                const sx = src.x + ux * (rSrc + 4) + nx * 6;
                const sy = src.y + uy * (rSrc + 4) + ny * 6;
                const ex = dst.x - ux * (rDst + 7) + nx * 6;
                const ey = dst.y - uy * (rDst + 7) + ny * 6;
                const mx = (sx + ex) / 2 + nx * curveOffset;
                const my = (sy + ey) / 2 + ny * curveOffset;

                const path = svgEl("path", {
                    d: `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`,
                    fill: "none",
                    stroke: states[i].color,
                    "stroke-width": strokeW.toFixed(2),
                    "stroke-opacity": baseOpacity.toFixed(2),
                    "marker-end": `url(#arrow-state-${i})`,
                });
                edgeGroup.appendChild(path);

                const lx = 0.25 * sx + 0.5 * mx + 0.25 * ex;
                const ly = 0.25 * sy + 0.5 * my + 0.25 * ey;
                const lbl = svgEl(
                    "text",
                    {
                        x: lx.toFixed(1),
                        y: (ly + 3).toFixed(1),
                        "text-anchor": "middle",
                        fill: edgeLblColor,
                        "font-size": n <= 4 ? "9" : "8.5",
                        "font-family": "var(--font-mono)",
                        "font-weight": "600",
                        opacity: prob >= 0.14 ? "0.9" : "0.0",
                    },
                    `${Math.round(prob * 100)}%`
                );
                labelGroup.appendChild(lbl);
                edgeEls.push({ from: i, to: j, path, lbl, baseOpacity, defaultLblOpacity: prob >= 0.14 ? 0.9 : 0 });
            }
        }
    }

    let pinnedIdx = null;

    function applyHighlight(activeIdx) {
        edgeEls.forEach((edge) => {
            if (activeIdx === null) {
                edge.path.setAttribute("stroke-opacity", edge.baseOpacity.toFixed(2));
                edge.lbl.setAttribute("opacity", String(edge.defaultLblOpacity ?? 0.9));
            } else if (edge.from === activeIdx) {
                edge.path.setAttribute("stroke-opacity", "0.98");
                edge.lbl.setAttribute("opacity", "1");
            } else {
                edge.path.setAttribute("stroke-opacity", "0.06");
                edge.lbl.setAttribute("opacity", "0.06");
            }
        });

        if (activeIdx === null) {
            if (badgeEl) badgeEl.textContent = "All Flows";
            if (inspectorEl) {
                inspectorEl.innerHTML =
                    "Hover any regime sigil to isolate outgoing transition vectors &amp; expected streak duration. Click to pin &amp; sync forecast.";
            }
            return;
        }

        const st = states[activeIdx];
        const stat = regimeStats[activeIdx];
        const row = matrix[activeIdx] || [];
        const topOuts = row
            .map((p, j) => ({ name: states[j].short_name, color: states[j].color, p }))
            .sort((a, b) => b.p - a.p)
            .slice(0, 3)
            .map(
                (item) =>
                    `<span style="color:${item.color};font-weight:700">${item.name}</span> ${fmtPct(item.p, 1)}`
            )
            .join(" &middot; ");

        if (badgeEl) badgeEl.textContent = `From ${st.short_name}`;
        if (inspectorEl) {
            const sojourn = stat ? `${stat.theoretical_sojourn.toFixed(2)}d` : "--";
            const piShare = fmtPct(stationary[activeIdx], 1);
            inspectorEl.innerHTML =
                `<strong style="color:${st.color}">${st.name}</strong> ` +
                `<span class="mono">(&pi;=${piShare}, E[streak]=${sojourn})</span><br/>` +
                `Next-day odds: <span class="mono">${topOuts}</span>`;
        }
    }

    const currentStateName = data.metadata?.current_state;
    states.forEach((st, i) => {
        const pos = positions[i];
        const r = nodeRadii[i];
        const isCurrent = st.name === currentStateName;

        const g = svgEl("g", { style: "cursor:pointer;" });

        // Outer fine sigil halo for current state
        if (isCurrent) {
            g.appendChild(
                svgEl("circle", {
                    cx: pos.x.toFixed(1),
                    cy: pos.y.toFixed(1),
                    r: (r + 6).toFixed(1),
                    fill: "none",
                    stroke: st.color,
                    "stroke-width": "1.1",
                    "stroke-dasharray": "2 4",
                    opacity: "0.9",
                })
            );
        }

        // Cardinal needle thorn-ticks around node circumference
        const tickLen = 4.5;
        const tickDirs = [[0, -1], [1, 0], [0, 1], [-1, 0]];
        tickDirs.forEach(([tx, ty]) => {
            g.appendChild(
                svgEl("line", {
                    x1: (pos.x + tx * (r + 1)).toFixed(1),
                    y1: (pos.y + ty * (r + 1)).toFixed(1),
                    x2: (pos.x + tx * (r + 1 + tickLen)).toFixed(1),
                    y2: (pos.y + ty * (r + 1 + tickLen)).toFixed(1),
                    stroke: st.color,
                    "stroke-width": "1",
                    opacity: "0.75",
                })
            );
        });

        // Core obsidian/alabaster disc with crisp metallic/regime border
        g.appendChild(
            svgEl("circle", {
                cx: pos.x.toFixed(1),
                cy: pos.y.toFixed(1),
                r: r.toFixed(1),
                fill: nodeFillBase,
                stroke: st.color,
                "stroke-width": isCurrent ? "1.9" : "1.35",
            })
        );

        // Subtle inner tint ring
        g.appendChild(
            svgEl("circle", {
                cx: pos.x.toFixed(1),
                cy: pos.y.toFixed(1),
                r: Math.max(4, r - 3).toFixed(1),
                fill: hexToRgba(st.color, isLight ? 0.1 : 0.14),
                stroke: hexToRgba(st.color, 0.3),
                "stroke-width": "0.6",
            })
        );

        g.appendChild(
            svgEl(
                "text",
                {
                    x: pos.x.toFixed(1),
                    y: (pos.y - 1.5).toFixed(1),
                    "text-anchor": "middle",
                    fill: nodeTextPrimary,
                    "font-size": n <= 3 ? "10.5" : "9",
                    "font-family": "var(--font-mono)",
                    "font-weight": "700",
                    "letter-spacing": "0.06em",
                },
                st.short_name
            )
        );

        g.appendChild(
            svgEl(
                "text",
                {
                    x: pos.x.toFixed(1),
                    y: (pos.y + 10.5).toFixed(1),
                    "text-anchor": "middle",
                    fill: nodeTextSub,
                    "font-size": "8.5",
                    "font-family": "var(--font-mono)",
                },
                `π ${Math.round((stationary[i] || 0) * 100)}%`
            )
        );

        g.addEventListener("mouseenter", () => applyHighlight(i));
        g.addEventListener("mouseleave", () => applyHighlight(pinnedIdx));
        g.addEventListener("click", () => {
            pinnedIdx = pinnedIdx === i ? null : i;
            applyHighlight(pinnedIdx);
            if (pinnedIdx !== null && typeof onSelectState === "function") {
                onSelectState(st.name);
            }
        });

        nodeGroup.appendChild(g);
    });

    svg.appendChild(edgeGroup);
    svg.appendChild(labelGroup);
    svg.appendChild(nodeGroup);
    container.appendChild(svg);
    applyHighlight(null);
}
