/**
 * regimeShader.js
 * ---------------
 * Pure WebGL (~110 LOC, zero external deps) Fluid Market-Weather Shader.
 * Renders a living topographic contour / silk plasma field mathematically
 * modulated in real time by:
 *   - uVolatility (20D realized vol / VIX): drives wave frequency & turbulence
 *   - uTone       (0 = Calm Bull, 1 = Sideways, 2 = Storm/Crisis): shifts palette
 *   - uLight      (0 = Dark Obsidian, 1 = Aluminum/Alabaster Light)
 * Gracefully degrades to a static CSS fallback if WebGL is unavailable or
 * prefers-reduced-motion is enabled.
 */

const VERT_SRC = `
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision mediump float;
varying vec2 v_uv;
uniform float u_time;
uniform float u_vol;
uniform float u_tone;
uniform float u_light;
uniform vec2 u_res;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        v += amp * noise(p);
        p = p * 2.03 + vec2(1.7, 9.2);
        amp *= 0.5;
    }
    return v;
}

void main() {
    vec2 uv = v_uv;
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 p = vec2((uv.x - 0.5) * aspect, uv.y - 0.5);

    float speed = 0.08 + clamp(u_vol, 0.06, 0.65) * 0.28;
    float freq = 1.8 + clamp(u_vol, 0.06, 0.65) * 3.2;
    float t = u_time * speed;

    vec2 q = vec2(fbm(p * freq + vec2(t, -t * 0.6)), fbm(p * freq + vec2(-t * 0.5, t * 0.8) + 4.2));
    float f = fbm(p * freq + 1.35 * q + vec2(t * 0.35, 0.0));

    // Precision topographic contour lines (horology/Braun elevation lines)
    float contour = smoothstep(0.045, 0.0, abs(fract(f * 7.5) - 0.5));

    // Regime palette interpolation: Bull (emerald-silver), Neutral (amber-titanium), Bear (TE orange-crimson)
    vec3 colBull = vec3(0.13, 0.88, 0.61);
    vec3 colNeu  = vec3(0.95, 0.71, 0.24);
    vec3 colBear = vec3(1.00, 0.31, 0.14);

    vec3 accent = u_tone < 1.0
        ? mix(colBull, colNeu, clamp(u_tone, 0.0, 1.0))
        : mix(colNeu, colBear, clamp(u_tone - 1.0, 0.0, 1.0));

    // Soft radial mask anchored near upper-left / top horizon
    float radial = exp(-2.4 * length(p - vec2(-0.18 * aspect, 0.16)));
    float topFade = smoothstep(0.0, 0.92, uv.y);

    vec3 baseBg = u_light > 0.5 ? vec3(0.93, 0.92, 0.89) : vec3(0.035, 0.039, 0.052);
    float washAmp = u_light > 0.5 ? 0.14 : 0.24;
    float lineAmp = u_light > 0.5 ? 0.12 : 0.19;

    vec3 col = baseBg;
    col = mix(col, accent, f * radial * topFade * washAmp);
    col += accent * contour * (0.25 + 0.75 * radial) * topFade * lineAmp;

    gl_FragColor = vec4(col, 1.0);
}
`;

export class RegimeFluidShader {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.gl = null;
        this.program = null;
        this.rafId = null;
        this.enabled = true;
        this.startTime = performance.now();
        this.targetVol = 0.16;
        this.curVol = 0.16;
        this.targetTone = 0.0; // 0=bull, 1=neutral, 2=bear
        this.curTone = 0.0;
        this.reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches || false;

        if (this.canvas) this._init();
    }

    _compile(type, src) {
        const gl = this.gl;
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
            gl.deleteShader(sh);
            return null;
        }
        return sh;
    }

    _init() {
        const gl = this.canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" });
        if (!gl) return;
        this.gl = gl;

        const vs = this._compile(gl.VERTEX_SHADER, VERT_SRC);
        const fs = this._compile(gl.FRAGMENT_SHADER, FRAG_SRC);
        if (!vs || !fs) return;

        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
        this.program = prog;

        const buf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

        const posLoc = gl.getAttribLocation(prog, "a_pos");
        gl.enableVertexAttribArray(posLoc);
        gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

        this.uTime = gl.getUniformLocation(prog, "u_time");
        this.uVol = gl.getUniformLocation(prog, "u_vol");
        this.uTone = gl.getUniformLocation(prog, "u_tone");
        this.uLight = gl.getUniformLocation(prog, "u_light");
        this.uRes = gl.getUniformLocation(prog, "u_res");

        this._resize();
        window.addEventListener("resize", () => this._resize());
        this._loop();
    }

    _resize() {
        if (!this.canvas || !this.gl) return;
        const rect = this.canvas.parentElement?.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        const w = Math.max(300, Math.floor((rect?.width || 1200) * dpr * 0.65));
        const h = Math.max(160, Math.floor((rect?.height || 420) * dpr * 0.65));
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w;
            this.canvas.height = h;
            this.gl.viewport(0, 0, w, h);
        }
    }

    setState({ vol = 0.16, tone = "bull" } = {}) {
        const v = Number(vol);
        if (Number.isFinite(v) && v > 0) this.targetVol = Math.max(0.06, Math.min(0.65, v));
        this.targetTone = tone === "bear" ? 2.0 : tone === "neutral" ? 1.0 : 0.0;
    }

    setEnabled(flag) {
        this.enabled = Boolean(flag);
        if (this.canvas) this.canvas.style.opacity = this.enabled ? "1" : "0";
    }

    _loop() {
        if (!this.gl || !this.program) return;
        const render = () => {
            if (this.enabled && !document.hidden) {
                this.curVol += (this.targetVol - this.curVol) * 0.05;
                this.curTone += (this.targetTone - this.curTone) * 0.05;
                const gl = this.gl;
                gl.useProgram(this.program);
                const elapsed = this.reducedMotion ? 1.5 : (performance.now() - this.startTime) / 1000.0;
                const isLight = document.body.classList.contains("theme-light") ? 1.0 : 0.0;
                gl.uniform1f(this.uTime, elapsed);
                gl.uniform1f(this.uVol, this.curVol);
                gl.uniform1f(this.uTone, this.curTone);
                gl.uniform1f(this.uLight, isLight);
                gl.uniform2f(this.uRes, this.canvas.width, this.canvas.height);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }
            this.rafId = requestAnimationFrame(render);
        };
        this.rafId = requestAnimationFrame(render);
    }
}
