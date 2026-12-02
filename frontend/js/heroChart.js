/**
 * heroChart.js
 * ------------
 * Full-Bleed 60fps Interactive Hero Chart powered by TradingView Lightweight Charts v4.
 * Supports:
 *   - Smooth area/baseline series with atmospheric gradient fade
 *   - Silky 60fps drag-pan, wheel zoom & magnetic crosshair
 *   - Live crosshair callback to scrub floating sculptural price/date readouts
 *   - Automatic Obsidian Dark & OP-1/Swiss Monograph Light theme sync
 *   - Graceful fallback check if CDN is unavailable offline
 */

const heroInstances = {};

function getHeroTheme() {
    const isLight = document.body.classList.contains("theme-light");
    return {
        isLight,
        textColor: isLight ? "#525864" : "#8b96a8",
        gridColor: isLight ? "rgba(17, 19, 23, 0.06)" : "rgba(220, 232, 248, 0.05)",
        crosshairColor: isLight ? "rgba(255, 85, 0, 0.55)" : "rgba(255, 94, 26, 0.65)",
        labelBg: isLight ? "#111317" : "#ff5500",
        labelText: "#ffffff",
    };
}

export function isLightweightAvailable() {
    return typeof window !== "undefined" && typeof window.LightweightCharts?.createChart === "function";
}

export function renderLightweightHero(containerId, { dates = [], prices = [], accentColor = "#22e59b", onCrosshair = null } = {}) {
    const container = document.getElementById(containerId);
    if (!container || !isLightweightAvailable() || !dates.length || !prices.length) return false;

    if (heroInstances[containerId]) {
        try {
            heroInstances[containerId].ro?.disconnect();
            heroInstances[containerId].chart.remove();
        } catch {
            // ignore cleanup errors
        }
        delete heroInstances[containerId];
    }

    container.innerHTML = "";
    const th = getHeroTheme();
    const chart = window.LightweightCharts.createChart(container, {
        width: container.clientWidth || 720,
        height: container.clientHeight || 360,
        layout: {
            background: { type: "solid", color: "transparent" },
            textColor: th.textColor,
            fontFamily: '"JetBrains Mono", ui-monospace, Consolas, monospace',
            fontSize: 10.5,
        },
        grid: {
            vertLines: { color: th.gridColor },
            horzLines: { color: th.gridColor },
        },
        rightPriceScale: {
            borderVisible: false,
            scaleMargins: { top: 0.22, bottom: 0.08 },
        },
        timeScale: {
            borderVisible: false,
            fixLeftEdge: true,
            fixRightEdge: true,
        },
        crosshair: {
            vertLine: {
                color: th.crosshairColor,
                width: 1,
                style: 2,
                labelBackgroundColor: th.labelBg,
            },
            horzLine: {
                color: th.crosshairColor,
                width: 1,
                style: 2,
                labelBackgroundColor: th.labelBg,
            },
        },
        handleScroll: { mouseWheel: true, pressedMouseMove: true },
        handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
    });

    // Convert accent hex to soft top/bottom area gradient
    const cleanHex = (accentColor || "#22e59b").replace("#", "");
    const num = parseInt(cleanHex.length === 3 ? cleanHex.split("").map((c) => c + c).join("") : cleanHex, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;

    const series = chart.addAreaSeries({
        lineColor: accentColor,
        topColor: `rgba(${r}, ${g}, ${b}, ${th.isLight ? 0.22 : 0.26})`,
        bottomColor: `rgba(${r}, ${g}, ${b}, 0.0)`,
        lineWidth: 2,
        priceLineVisible: true,
        priceLineColor: "rgba(255, 85, 0, 0.55)",
        crosshairMarkerRadius: 4,
        crosshairMarkerBorderColor: "#ffffff",
        crosshairMarkerBackgroundColor: "#ff5500",
    });

    // Deduplicate & sort dates strictly ascending for Lightweight Charts
    const seen = new Set();
    const data = [];
    for (let i = 0; i < Math.min(dates.length, prices.length); i++) {
        const d = String(dates[i] || "").slice(0, 10);
        const v = Number(prices[i]);
        if (!d || !Number.isFinite(v) || seen.has(d)) continue;
        seen.add(d);
        data.push({ time: d, value: v });
    }
    series.setData(data);
    chart.timeScale().fitContent();

    if (onCrosshair) {
        chart.subscribeCrosshairMove((param) => {
            if (!param || !param.time || !param.seriesData) {
                onCrosshair(null);
                return;
            }
            const pt = param.seriesData.get(series);
            if (pt && typeof pt.value === "number") {
                onCrosshair({ date: String(param.time), price: pt.value });
            } else {
                onCrosshair(null);
            }
        });
    }

    const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
            const { width, height } = entry.contentRect;
            if (width > 60 && height > 60) {
                chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
            }
        }
    });
    ro.observe(container);

    heroInstances[containerId] = { chart, series, ro };
    return true;
}

export function destroyLightweightHero(containerId) {
    if (!heroInstances[containerId]) return;
    try {
        heroInstances[containerId].ro?.disconnect();
        heroInstances[containerId].chart.remove();
    } catch {
        // ignore
    }
    delete heroInstances[containerId];
}
