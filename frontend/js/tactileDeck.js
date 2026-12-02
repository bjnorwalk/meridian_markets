/**
 * tactileDeck.js
 * --------------
 * Teenage Engineering x Swiss Horology Tactile Instrument Components:
 *  - Web Audio Mechanical Detent Click Synthesizer (muted by default, toggleable via SFX)
 *  - CNC Rotary Detented Encoder Dial (drag / wheel / arrow keys, synced with range input)
 *  - Split-Flap / Odometer Mechanical Digit Rollup Animator
 *  - Edward Tufte Inline Micro-Sparkline SVG Generator
 */

let audioCtx = null;
let sfxEnabled = localStorage.getItem("regime_sfx") === "on";

export function isSfxEnabled() {
    return sfxEnabled;
}

export function setSfxEnabled(flag) {
    sfxEnabled = Boolean(flag);
    localStorage.setItem("regime_sfx", sfxEnabled ? "on" : "off");
    if (sfxEnabled) playSwitchClick();
    return sfxEnabled;
}

function getAudioCtx() {
    if (!audioCtx && typeof window !== "undefined") {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (Ctx) audioCtx = new Ctx();
    }
    if (audioCtx && audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
    }
    return audioCtx;
}

/** Crisp 12ms Teenage-Engineering-style mechanical encoder detent tick */
export function playDetentClick(pitch = 1650) {
    if (!sfxEnabled) return;
    const ctx = getAudioCtx();
    if (!ctx) return;
    try {
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(pitch, now);
        osc.frequency.exponentialRampToValueAtTime(280, now + 0.014);
        gain.gain.setValueAtTime(0.055, now);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.015);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now);
        osc.stop(now + 0.016);
    } catch {
        // Ignore audio autoplay blocks
    }
}

/** Tactile mechanical toggle switch snap */
export function playSwitchClick() {
    if (!sfxEnabled) return;
    playDetentClick(1180);
}

/**
 * Render & wire a CNC Rotary Detented Encoder synchronized with a numeric range.
 * Supports vertical/horizontal drag, mousewheel, and keyboard arrows.
 */
export function mountRotaryEncoder(containerId, opts = {}) {
    const el = document.getElementById(containerId);
    if (!el) return null;

    const min = opts.min ?? 0.1;
    const max = opts.max ?? 2.0;
    const step = opts.step ?? 0.05;
    let value = opts.value ?? 0.5;
    let disabled = false;

    // Build 15 radial tick marks (-135 deg to +135 deg)
    const ticks = Array.from({ length: 15 }, (_, i) => {
        const deg = -135 + (i / 14) * 270;
        const rad = ((deg - 90) * Math.PI) / 180;
        const x1 = (24 + Math.cos(rad) * 19.5).toFixed(1);
        const y1 = (24 + Math.sin(rad) * 19.5).toFixed(1);
        const x2 = (24 + Math.cos(rad) * 22.8).toFixed(1);
        const y2 = (24 + Math.sin(rad) * 22.8).toFixed(1);
        return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="te-knob-tick" />`;
    }).join("");

    el.innerHTML = `
        <div class="te-encoder" tabindex="0" role="slider" aria-label="${opts.label || "Threshold Dial"}" aria-valuemin="${min}" aria-valuemax="${max}" aria-valuenow="${value}">
            <svg class="te-knob-svg" viewBox="0 0 48 48" aria-hidden="true">
                ${ticks}
                <circle cx="24" cy="24" r="15.5" class="te-knob-ring" />
                <g class="te-knob-rotor">
                    <circle cx="24" cy="24" r="13.5" class="te-knob-cap" />
                    <line x1="24" y1="12.5" x2="24" y2="18.2" class="te-knob-notch" />
                </g>
            </svg>
        </div>
    `;

    const knob = el.querySelector(".te-encoder");
    const rotor = el.querySelector(".te-knob-rotor");

    const updateVisual = () => {
        const frac = (value - min) / Math.max(max - min, 1e-6);
        const deg = -135 + frac * 270;
        if (rotor) rotor.setAttribute("transform", `rotate(${deg.toFixed(1)} 24 24)`);
        knob?.setAttribute("aria-valuenow", value.toFixed(2));
        knob?.classList.toggle("disabled", disabled);
    };

    const setValue = (nextVal, emit = false) => {
        const snapped = Math.round(Math.max(min, Math.min(max, nextVal)) / step) * step;
        const fixed = Number(snapped.toFixed(2));
        if (fixed === value) return;
        value = fixed;
        updateVisual();
        if (emit) {
            playDetentClick(1350 + ((value - min) / (max - min)) * 650);
            opts.onChange?.(value);
        }
    };

    let dragging = false;
    let startY = 0;
    let startX = 0;
    let startVal = value;

    knob.addEventListener("pointerdown", (e) => {
        if (disabled) return;
        dragging = true;
        startY = e.clientY;
        startX = e.clientX;
        startVal = value;
        knob.setPointerCapture?.(e.pointerId);
        e.preventDefault();
    });

    knob.addEventListener("pointermove", (e) => {
        if (!dragging || disabled) return;
        const deltaPx = (startY - e.clientY) + (e.clientX - startX) * 0.65;
        const nextVal = startVal + (deltaPx / 95) * (max - min);
        setValue(nextVal, true);
    });

    const endDrag = () => { dragging = false; };
    knob.addEventListener("pointerup", endDrag);
    knob.addEventListener("pointercancel", endDrag);

    knob.addEventListener("wheel", (e) => {
        if (disabled) return;
        e.preventDefault();
        const dir = e.deltaY < 0 ? 1 : -1;
        setValue(value + dir * step, true);
    }, { passive: false });

    knob.addEventListener("keydown", (e) => {
        if (disabled) return;
        if (e.key === "ArrowUp" || e.key === "ArrowRight") {
            e.preventDefault();
            setValue(value + step, true);
        } else if (e.key === "ArrowDown" || e.key === "ArrowLeft") {
            e.preventDefault();
            setValue(value - step, true);
        }
    });

    updateVisual();
    return {
        setValue: (v) => setValue(v, false),
        setDisabled: (flag) => {
            disabled = Boolean(flag);
            updateVisual();
        },
    };
}

/**
 * Odometer / Split-Flap Mechanical Digit Rollup.
 * Smoothly rolls changing numeric characters vertically without breaking layout.
 */
export function setOdometerText(el, nextText) {
    if (!el) return;
    const str = String(nextText ?? "--");
    const prev = el.dataset.odoValue;
    if (prev === str) return;
    el.dataset.odoValue = str;

    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced || !prev) {
        el.textContent = str;
        return;
    }

    el.innerHTML = Array.from(str)
        .map((ch, idx) => {
            const changed = prev[idx] !== ch && /[0-9]/.test(ch);
            const cls = changed ? "odo-char odo-roll" : "odo-char";
            return `<span class="${cls}" style="animation-delay:${Math.min(idx * 18, 120)}ms">${ch === " " ? "&nbsp;" : ch}</span>`;
        })
        .join("");
}

/** Edward Tufte Inline Micro-Sparkline embedded inside editorial sentences */
export function inlineSparklineSvg(points = [], color = "#22e59b") {
    if (!Array.isArray(points) || points.length < 2) return "";
    const min = Math.min(...points);
    const max = Math.max(...points);
    const span = Math.max(max - min, 1e-6);
    const w = 52;
    const h = 15;
    const pts = points
        .map((v, i) => `${((i / (points.length - 1)) * w).toFixed(1)},${(h - 2 - ((v - min) / span) * (h - 4)).toFixed(1)}`)
        .join(" ");
    const lastY = (h - 2 - ((points[points.length - 1] - min) / span) * (h - 4)).toFixed(1);
    return `<svg class="tufte-spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline fill="none" stroke="${color}" stroke-width="1.4" points="${pts}" /><circle cx="${w}" cy="${lastY}" r="1.8" fill="${color}" /></svg>`;
}
