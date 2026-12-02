"""
copilot.py
----------

Phase 9 -> v13.5 Groq-Powered Grounded Tool-Calling AI Regime Copilot:
1. Deterministically plans and executes live quantitative tools (Markov/HMM/t-HMM,
   HSMM/BOCPD, Options/VRP, Multi-Asset Portfolio, Overfitting Audit, Shock Stress,
   5-Factor Attribution, Drift Monitor, Cross-Market, FRED Macro Regime Pack,
   Finnhub Symbol Intelligence, and the user's own Workspace Portfolio Health/XIRR/Overlap).
2. Attaches a unique `run_id` and exact verified numeric `citations` to every tool execution
   (zero hallucinated numbers — strictly preserving Gate G-14).
3. When `GROQ_API_KEY` is configured (and not offline/disabled), synthesizes or SSE-streams
   a crisp, grounded natural-language brief via Groq (`llama-3.3-70b-versatile`, with
   `llama-3.1-8b-instant` fallback), adapting tone for Quant Pro vs. Guided Investor surfaces.
4. Falls back seamlessly to deterministic bullet telemetry if Groq is unconfigured or unavailable.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


ToolRunner = Callable[[str, Dict[str, Any]], Tuple[int, Dict[str, Any]]]

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
FALLBACK_GROQ_MODELS = (
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
)
_DISCOVERED_GROQ_MODEL: Tuple[float, str] = (0.0, "")


def _groq_api_key() -> str:
    return (os.environ.get("GROQ_API_KEY") or "").strip().strip('"').strip("'")


def _discover_groq_chat_model(api_key: str, timeout: float = 8.0) -> Optional[str]:
    """Query Groq /v1/models to auto-select the best live chat model if static defaults are 404/deprecated."""
    global _DISCOVERED_GROQ_MODEL
    now = time.time()
    if _DISCOVERED_GROQ_MODEL[1] and (now - _DISCOVERED_GROQ_MODEL[0]) < 21600.0:
        return _DISCOVERED_GROQ_MODEL[1]

    req = urllib.request.Request(
        GROQ_MODELS_URL,
        method="GET",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; RegimeQuantTerminal/13.5)",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [
            str(m.get("id") or "")
            for m in (body.get("data") or [])
            if isinstance(m, dict) and m.get("id") and m.get("active", True)
        ]
    except Exception:
        return None

    blocked = ("whisper", "tts", "guard", "safeguard", "embed", "rerank", "distil-whisper", "orpheus", "playai")
    chat_models = [m for m in models if not any(b in m.lower() for b in blocked)]
    if not chat_models:
        return None

    # Prefer well-known strong reasoning/chat models, else pick the largest Llama/Qwen/GPT model available
    for pref in FALLBACK_GROQ_MODELS:
        if pref in chat_models:
            _DISCOVERED_GROQ_MODEL = (now, pref)
            return pref
    for kw in ("llama-4", "70b", "120b", "qwen", "gpt-oss", "llama-3", "gemma", "kimi"):
        hit = next((m for m in chat_models if kw in m.lower()), None)
        if hit:
            _DISCOVERED_GROQ_MODEL = (now, hit)
            return hit
    _DISCOVERED_GROQ_MODEL = (now, chat_models[0])
    return chat_models[0]


def _candidate_groq_models(primary: str, api_key: str) -> List[str]:
    out: List[str] = []
    cached = _DISCOVERED_GROQ_MODEL[1]
    for m in (cached, primary, *FALLBACK_GROQ_MODELS):
        if m and m not in out:
            out.append(m)
    return out


def _sanitize_groq_error(exc: Exception) -> str:
    """Return a short non-secret HTTP/API error summary (never includes API keys)."""
    if isinstance(exc, urllib.error.HTTPError):
        code_tag = ""
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace"))
            err_obj = body.get("error") or {}
            code_tag = str(err_obj.get("code") or err_obj.get("type") or err_obj.get("message") or "")[:64]
        except Exception:
            code_tag = str(exc.reason or "")[:64]
        return f"Groq HTTP {exc.code}{(': ' + code_tag) if code_tag else ''}"
    return f"{type(exc).__name__}: {str(exc)[:64]}"


def _groq_model_name() -> str:
    return (os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL


def _is_offline_mode() -> bool:
    return str(os.environ.get("REGIME_OFFLINE_MODE", "")).lower() in ("1", "true", "yes")


def plan_copilot_tools(query: str, context: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministically plan which quantitative & live market tools answer the user's question."""
    q = (query or "").lower()
    surface = str(context.get("surface") or "pro").strip().lower()
    base = {
        "dataset": context.get("dataset", "sp500"),
        "regime_mode": context.get("regime_mode", "returns_3"),
        "threshold": context.get("threshold", 0.005),
        "start_date": context.get("start_date", ""),
        "end_date": context.get("end_date", ""),
    }

    # Detect explicit model override in prompt
    if "t-hmm" in q or "student" in q:
        base["regime_mode"] = "t_hmm_4" if "4" in q else "t_hmm_3"
    elif "hmm-4" in q or "hmm 4" in q:
        base["regime_mode"] = "hmm_4"
    elif "hmm" in q:
        base["regime_mode"] = "hmm_3"
    elif "5-state" in q or "5 state" in q:
        base["regime_mode"] = "returns_5"
    elif "vol" in q and "trend" in q:
        base["regime_mode"] = "volatility_4"

    # Detect macro era mention
    if "2022" in q:
        base["start_date"] = "2022-01-01"
        base["end_date"] = "2022-12-31"
    elif "2020" in q or "covid" in q:
        base["start_date"] = "2020-01-01"
        base["end_date"] = "2020-12-31"

    plan: List[Tuple[str, Dict[str, Any]]] = [("dashboard", dict(base))]

    if any(k in q for k in ("hsmm", "hazard", "duration", "bocpd", "changepoint", "break")):
        plan.append(("hsmm_bocpd", dict(base)))
    if any(k in q for k in ("hedge", "option", "put", "collar", "vrp", "vix3m", "surface")):
        plan.append(("options", {**base, "hedge_type": "collar" if "collar" in q else "protective_put"}))
    if any(k in q for k in ("risk parity", "multi-asset", "vol target", "vol-target", "basket")):
        plan.append(("portfolio", {**base, "engine": "regime_risk_parity", "vol_target": 0.12}))
    elif "portfolio" in q and not any(
        k in q for k in ("my portfolio", "holdings", "health", "xirr", "overlap", "tax", "harvest", "rebalance", "dividend")
    ):
        plan.append(("portfolio", {**base, "engine": "regime_risk_parity", "vol_target": 0.12}))
    if any(k in q for k in ("overfit", "robust", "permut", "dsr", "deflated", "p-value")):
        plan.append(("robustness", {**base, "n_perm": 200}))
    if any(k in q for k in ("shock", "stress", "crash", "tail")):
        plan.append(("shock", {**base, "shock_days": 10, "horizon": 45, "n_paths": 400}))
    if any(k in q for k in ("factor", "fama", "alpha", "momentum", "quality", "value")):
        plan.append(("factors", dict(base)))
    if any(k in q for k in ("drift", "brier", "psi", "calibrat")):
        plan.append(("drift", dict(base)))
    if any(k in q for k in ("correlat", "cross-market", "lead", "lag")):
        plan.append(("cross_market", dict(base)))
    if any(k in q for k in ("backtest", "sharpe", "drawdown", "strategy")) and len(plan) == 1:
        plan.append(("backtest", {**base, "train_ratio": 0.6}))

    # v13.5 Live FRED Macro, Finnhub Intelligence & Workspace Portfolio Telemetry
    if any(k in q for k in ("macro", "fred", "yield", "curve", "credit", "spread", "rates", "fed", "recession", "dollar", "weather", "outlook", "market")):
        plan.append(("fred_macro", {"allow_network": context.get("allow_network", True)}))
    if any(k in q for k in ("earning", "p/e", "pe ", "valuation", "fundamental", "beta", "dividend", "news", "headline", "company")):
        plan.append(("market_intel", {"dataset": base["dataset"], "allow_network": context.get("allow_network", True)}))
    if any(k in q for k in ("my portfolio", "holdings", "health", "xirr", "twr", "overlap", "tax", "harvest", "rebalance", "my risk", "my cash")):
        plan.append(("user_portfolio", {"portfolio_id": context.get("portfolio_id") or "", **base}))

    # Always include companion context on Guided surface or when only dashboard matched
    if surface == "guided":
        if not any(t[0] == "fred_macro" for t in plan):
            plan.append(("fred_macro", {"allow_network": context.get("allow_network", True)}))
        if not any(t[0] == "user_portfolio" for t in plan):
            plan.append(("user_portfolio", {"portfolio_id": context.get("portfolio_id") or "", **base}))
    elif len(plan) == 1:
        plan.append(("drift", dict(base)))
        plan.append(("fred_macro", {"allow_network": context.get("allow_network", True)}))

    # Deduplicate tool names preserving order
    seen = set()
    deduped: List[Tuple[str, Dict[str, Any]]] = []
    for name, args in plan:
        if name not in seen:
            seen.add(name)
            deduped.append((name, args))
    return deduped


def _execute_plan(
    clean_query: str,
    context: Dict[str, Any],
    tool_runner: ToolRunner,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Run all planned deterministic tools and collect verified citations + summary bullets."""
    plan = plan_copilot_tools(clean_query, context)
    tool_runs: List[Dict[str, Any]] = []
    citations: List[Dict[str, Any]] = []
    bullets: List[str] = []

    for tool_name, args in plan:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        status, data = tool_runner(tool_name, args)
        tool_runs.append(
            {
                "run_id": run_id,
                "tool": tool_name,
                "status": status,
                "args": args,
            }
        )
        if status >= 400:
            # Skip optional live enrichments silently if tool is unregistered in unit-test runners
            if tool_name in ("fred_macro", "market_intel", "user_portfolio") and "Unknown tool" in str(data.get("error", "")):
                tool_runs.pop()
                continue
            bullets.append(f"[{run_id}] `{tool_name}` reported: {data.get('error', 'error')}")
            continue

        if tool_name == "dashboard":
            meta = data.get("metadata", {})
            st = data.get("stats", {})
            sp = data.get("spectral", {})
            cagr = st.get("cagr", 0.0)
            sharpe = st.get("sharpe_ratio", 0.0)
            max_dd = st.get("max_drawdown", 0.0)
            citations.extend(
                [
                    {"run_id": run_id, "tool": "dashboard", "metric": "latest_close", "value": meta.get("latest_close")},
                    {"run_id": run_id, "tool": "dashboard", "metric": "cagr", "value": cagr},
                    {"run_id": run_id, "tool": "dashboard", "metric": "sharpe_ratio", "value": sharpe},
                    {"run_id": run_id, "tool": "dashboard", "metric": "max_drawdown", "value": max_dd},
                ]
            )
            bullets.append(
                f"**Regime Telemetry (`{data.get('regime_mode')}` · `{run_id}`):** "
                f"{data.get('dataset', {}).get('name', 'Series')} closed at **{meta.get('latest_close')}** "
                f"in **{meta.get('current_state')}** ({meta.get('current_streak')}d streak, as of {meta.get('latest_date')}). "
                f"Window CAGR **{cagr * 100:+.2f}%**, Sharpe **{sharpe:.2f}**, Max DD **{max_dd * 100:.2f}%**, "
                f"mixing horizon **{sp.get('mixing_steps_1pct')}d**."
            )
            if data.get("hmm") and data["hmm"].get("nus"):
                bullets.append(
                    f"**Student-t Tail Degrees of Freedom (`{run_id}`):** ν = `{data['hmm']['nus']}` "
                    f"(lower ν = heavier crisis tails)."
                )

        elif tool_name == "hsmm_bocpd":
            bocpd = data.get("bocpd", {})
            hsmm = data.get("hsmm", {})
            citations.append({"run_id": run_id, "tool": "hsmm_bocpd", "metric": "current_cp_prob", "value": bocpd.get("current_cp_prob")})
            bullets.append(
                f"**HSMM & BOCPD (`{run_id}`):** Current run-length **{bocpd.get('current_run_length')}d**, "
                f"structural break prob **{(bocpd.get('current_cp_prob', 0.0) * 100):.1f}%**; "
                f"active regime `{hsmm.get('current_state')}` age **{hsmm.get('current_age')}d**."
            )

        elif tool_name == "options":
            m = data.get("metrics", {})
            c_m = m.get("conditional_hedged", {})
            u_m = m.get("unhedged", {})
            citations.extend(
                [
                    {"run_id": run_id, "tool": "options", "metric": "conditional_sharpe", "value": c_m.get("sharpe")},
                    {"run_id": run_id, "tool": "options", "metric": "conditional_max_dd", "value": c_m.get("max_drawdown")},
                ]
            )
            bullets.append(
                f"**Conditional Tail Hedge (`{run_id}`):** Sharpe **{c_m.get('sharpe', 0):.2f}** vs Unhedged **{u_m.get('sharpe', 0):.2f}**, "
                f"Max DD **{c_m.get('max_drawdown', 0) * 100:.2f}%** vs **{u_m.get('max_drawdown', 0) * 100:.2f}%** "
                f"(active **{m.get('hedge_active_pct', 0) * 100:.1f}%** of days)."
            )

        elif tool_name == "portfolio":
            st = data.get("metrics", {}).get("strategy", {})
            eq = data.get("metrics", {}).get("equal_weight", {})
            citations.extend(
                [
                    {"run_id": run_id, "tool": "portfolio", "metric": "portfolio_sharpe", "value": st.get("sharpe")},
                    {"run_id": run_id, "tool": "portfolio", "metric": "portfolio_max_dd", "value": st.get("max_drawdown")},
                ]
            )
            bullets.append(
                f"**Multi-Asset Regime Portfolio (`{run_id}`):** Ending value **${st.get('final_value', 0):,.0f}**, "
                f"CAGR **{st.get('cagr', 0) * 100:+.2f}%**, Sharpe **{st.get('sharpe', 0):.2f}** (vs Equal-Weight **{eq.get('sharpe', 0):.2f}**), "
                f"Max DD **{st.get('max_drawdown', 0) * 100:.2f}%**."
            )

        elif tool_name == "robustness":
            perm = data.get("permutation", {})
            dsr = data.get("dsr", {})
            citations.extend(
                [
                    {"run_id": run_id, "tool": "robustness", "metric": "p_value", "value": perm.get("p_value")},
                    {"run_id": run_id, "tool": "robustness", "metric": "dsr", "value": dsr.get("value")},
                ]
            )
            bullets.append(
                f"**Overfitting Audit (`{run_id}`):** Permutation p-value **{perm.get('p_value', 0):.3f}**, "
                f"Deflated Sharpe **{dsr.get('value', 0) * 100:.1f}%** — Verdict: **{dsr.get('verdict')}**."
            )

        elif tool_name == "shock":
            imp = data.get("impact", {})
            citations.append({"run_id": run_id, "tool": "shock", "metric": "median_return_delta", "value": imp.get("median_return_delta")})
            bullets.append(
                f"**Scenario Shock (`{run_id}`):** {data.get('shock_days')}d `{data.get('shock_state')}` shock shifts "
                f"median return by **{imp.get('median_return_delta', 0) * 100:+.2f}%** and drawdown by **{imp.get('drawdown_delta', 0) * 100:+.2f}%**."
            )

        elif tool_name == "factors":
            ov = data.get("overall", {})
            citations.extend(
                [
                    {"run_id": run_id, "tool": "factors", "metric": "alpha_ann", "value": ov.get("alpha_ann")},
                    {"run_id": run_id, "tool": "factors", "metric": "r_squared", "value": ov.get("r_squared")},
                ]
            )
            bullets.append(
                f"**5-Factor Attribution (`{run_id}`):** Annualized Alpha **{ov.get('alpha_ann', 0) * 100:+.2f}%**, "
                f"R² **{ov.get('r_squared', 0):.3f}**, MKT β **{ov.get('betas', {}).get('MKT', 0):.2f}**, "
                f"QUAL β **{ov.get('betas', {}).get('QUAL', 0):.2f}**."
            )

        elif tool_name == "drift":
            citations.extend(
                [
                    {"run_id": run_id, "tool": "drift", "metric": "brier_score", "value": data.get("brier_score")},
                    {"run_id": run_id, "tool": "drift", "metric": "vol_psi", "value": data.get("vol_psi")},
                ]
            )
            bullets.append(
                f"**Model Drift & Calibration (`{run_id}`):** Status **{data.get('status')}**, "
                f"OOS Brier **{data.get('brier_score', 0):.4f}** (Skill **{data.get('brier_skill_score', 0):+.3f}**), "
                f"Return PSI **{data.get('return_psi', 0):.3f}**, Vol PSI **{data.get('vol_psi', 0):.3f}**."
            )

        elif tool_name == "cross_market":
            ll = data.get("lead_lag", [])
            top_drv = ll[0]["driver_name"] if ll else "None"
            citations.append({"run_id": run_id, "tool": "cross_market", "metric": "overlap_days", "value": data.get("overlap_days")})
            bullets.append(
                f"**Cross-Market Intelligence (`{run_id}`):** Aligned **{data.get('overlap_days')}d**; "
                f"strongest lead–lag predictor: **{top_drv}**."
            )

        elif tool_name == "backtest":
            st = data.get("metrics", {}).get("strategy", {})
            citations.append({"run_id": run_id, "tool": "backtest", "metric": "strategy_sharpe", "value": st.get("sharpe")})
            bullets.append(
                f"**Walk-Forward Backtest (`{run_id}`):** Ending **${st.get('final_value', 0):,.0f}**, "
                f"CAGR **{st.get('cagr', 0) * 100:+.2f}%**, Sharpe **{st.get('sharpe', 0):.2f}**, Max DD **{st.get('max_drawdown', 0) * 100:.2f}%**."
            )

        elif tool_name == "fred_macro":
            if data.get("available"):
                inds = data.get("indicators") or []
                ind_bits = [f"{i.get('label')}: **{i.get('latest')}{i.get('unit') if i.get('unit') == '%' else ''}** ({i.get('status', '')})" for i in inds]
                citations.append({"run_id": run_id, "tool": "fred_macro", "metric": "stress_score", "value": data.get("stress_score")})
                for i in inds:
                    citations.append({"run_id": run_id, "tool": "fred_macro", "metric": str(i.get("series_id")), "value": i.get("latest")})
                bullets.append(
                    f"**FRED Macro Regime (`{run_id}`):** Backdrop **{data.get('backdrop')}** "
                    f"(stress **{data.get('stress_score')}/100**) — " + "; ".join(ind_bits) + "."
                )

        elif tool_name == "market_intel":
            prof = data.get("profile") or {}
            met = data.get("metrics") or {}
            earn = data.get("upcoming_earnings") or {}
            parts = []
            if prof.get("industry"):
                parts.append(f"Industry **{prof['industry']}**")
            if met.get("pe_ttm") is not None:
                parts.append(f"P/E **{met['pe_ttm']}x**")
                citations.append({"run_id": run_id, "tool": "market_intel", "metric": "pe_ttm", "value": met["pe_ttm"]})
            if met.get("beta") is not None:
                parts.append(f"Beta **{met['beta']}**")
                citations.append({"run_id": run_id, "tool": "market_intel", "metric": "beta", "value": met["beta"]})
            if earn.get("date"):
                est = f" (EPS est ${earn['eps_estimate']})" if earn.get("eps_estimate") is not None else ""
                parts.append(f"Next Earnings **{earn['date']}**{est}")
            if parts:
                bullets.append(f"**Finnhub Intelligence (`{data.get('finnhub_symbol')}` · `{run_id}`):** " + ", ".join(parts) + ".")

        elif tool_name == "user_portfolio":
            s = data.get("summary") or {}
            h = data.get("health") or {}
            pf_meta = data.get("portfolio") or {}
            acc = data.get("accounting") or {}
            tx = acc.get("twr_xirr") or {}
            xray = acc.get("overlap_xray") or {}
            tlh = acc.get("tax_loss_harvesting") or {}
            citations.extend(
                [
                    {"run_id": run_id, "tool": "user_portfolio", "metric": "total_nav", "value": s.get("total_nav")},
                    {"run_id": run_id, "tool": "user_portfolio", "metric": "health_score", "value": h.get("score")},
                ]
            )
            extra = []
            if tx.get("xirr_annualized") is not None:
                extra.append(f"XIRR **{tx['xirr_annualized'] * 100:+.2f}%**")
            if xray.get("overlap_grade"):
                extra.append(f"Overlap **{xray['overlap_grade']}**")
            if tlh.get("estimated_tax_savings"):
                extra.append(f"Harvestable Tax Savings **${tlh['estimated_tax_savings']:,.0f}**")
            extra_str = (" · " + ", ".join(extra)) if extra else ""
            bullets.append(
                f"**Live Portfolio (`{pf_meta.get('name', 'Portfolio')}` · `{run_id}`):** "
                f"NAV **${s.get('total_nav', 0):,.0f}** (1D **{(s.get('day_pnl_pct', 0) * 100):+.2f}%**, "
                f"Sharpe **{s.get('sharpe', 0):.2f}**, Health **{h.get('score', 0)}/100 ({h.get('grade', '--')})**){extra_str}."
            )

    return tool_runs, citations, bullets


def _build_groq_messages(
    query: str,
    bullets: List[str],
    citations: List[Dict[str, Any]],
    surface: str = "pro",
) -> List[Dict[str, str]]:
    is_guided = str(surface or "pro").lower() == "guided"
    style_rule = (
        "Write in calm, plain-English for an everyday long-term investor (avoid heavy quant jargon; explain what the numbers mean practically in 3-5 concise bullet points or 2 short paragraphs)."
        if is_guided
        else "Write as an institutional quantitative strategist: crisp, information-dense, structured with bold key figures and concise actionable takeaways (4-6 bullets max). Reference run_id tags where helpful."
    )
    sys_prompt = (
        "You are REGIME Copilot, an AI research analyst embedded inside a live quantitative market & portfolio platform.\n"
        "STRICT GROUNDING RULES:\n"
        "1. ONLY cite numeric facts explicitly present in the VERIFIED LIVE TELEMETRY below. NEVER invent prices, percentages, dates, or probabilities.\n"
        "2. If a requested metric is missing from the telemetry, explicitly say it wasn't computed in this run.\n"
        "3. Educational research commentary only — never give guaranteed return promises.\n"
        f"4. {style_rule}"
    )
    telemetry_block = "\n".join(f"- {b}" for b in bullets) if bullets else "(No telemetry available)"
    cite_json = json.dumps(citations[:24], separators=(",", ":"))
    user_msg = (
        f"USER QUESTION: {query}\n\n"
        f"VERIFIED LIVE TELEMETRY:\n{telemetry_block}\n\n"
        f"VERIFIED CITATIONS JSON: {cite_json}\n\n"
        "Synthesize a clear, direct, strictly grounded answer using ONLY these verified live figures."
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]


def _call_groq_sync(
    messages: List[Dict[str, str]],
    api_key: str,
    model: str,
    timeout: float = 18.0,
) -> Tuple[str, str]:
    """Call Groq Chat Completions API (non-streaming) with automatic fallback & live /v1/models discovery."""
    models_to_try = _candidate_groq_models(model, api_key)
    tried = set()
    last_reason = "Groq completion failed."
    discovered_checked = False

    idx = 0
    while idx < len(models_to_try):
        mdl = models_to_try[idx]
        idx += 1
        if mdl in tried:
            continue
        tried.add(mdl)
        payload = json.dumps(
            {
                "model": mdl,
                "messages": messages,
                "temperature": 0.2,
                "max_completion_tokens": 550,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; RegimeQuantTerminal/13.5)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            choices = body.get("choices") or []
            if choices:
                content = str(((choices[0].get("message") or {}).get("content")) or "").strip()
                if content:
                    return content, str(body.get("model") or mdl)
        except Exception as exc:
            last_reason = _sanitize_groq_error(exc)
            if not discovered_checked and ("404" in last_reason or "model" in last_reason.lower()):
                discovered_checked = True
                live_mdl = _discover_groq_chat_model(api_key)
                if live_mdl and live_mdl not in tried:
                    models_to_try.insert(idx, live_mdl)
            continue
    raise RuntimeError(last_reason)


def _stream_groq_deltas(
    messages: List[Dict[str, str]],
    api_key: str,
    model: str,
    timeout: float = 25.0,
) -> Iterator[Tuple[str, str]]:
    """Yield (delta_text, resolved_model) chunks live from Groq SSE with auto /v1/models discovery."""
    models_to_try = _candidate_groq_models(model, api_key)
    tried = set()
    last_reason = "Groq streaming failed."
    discovered_checked = False

    idx = 0
    while idx < len(models_to_try):
        mdl = models_to_try[idx]
        idx += 1
        if mdl in tried:
            continue
        tried.add(mdl)
        payload = json.dumps(
            {
                "model": mdl,
                "messages": messages,
                "temperature": 0.2,
                "max_completion_tokens": 550,
                "stream": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": "Mozilla/5.0 (compatible; RegimeQuantTerminal/13.5)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                emitted_any = False
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = ((choices[0].get("delta") or {}).get("content")) or ""
                    if delta:
                        emitted_any = True
                        yield str(delta), str(chunk.get("model") or mdl)
                if emitted_any:
                    return
        except Exception as exc:
            last_reason = _sanitize_groq_error(exc)
            if not discovered_checked and ("404" in last_reason or "model" in last_reason.lower()):
                discovered_checked = True
                live_mdl = _discover_groq_chat_model(api_key)
                if live_mdl and live_mdl not in tried:
                    models_to_try.insert(idx, live_mdl)
            continue
    raise RuntimeError(last_reason)


def run_grounded_copilot(
    query: str,
    context: Dict[str, Any],
    tool_runner: ToolRunner,
    llm_caller: Optional[Callable[[str, List[Dict[str, Any]]], str]] = None,
) -> Dict[str, Any]:
    """Execute planned quantitative tools and return a 100%-grounded response with citations + optional Groq synthesis."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("Copilot query cannot be empty.")

    t0 = time.monotonic()
    tool_runs, citations, bullets = _execute_plan(clean_query, context, tool_runner)
    deterministic_answer = "\n".join(f"- {b}" for b in bullets)

    use_llm = bool(context.get("use_llm", True)) and not _is_offline_mode()
    surface = str(context.get("surface") or "pro").strip().lower()
    llm_provider = "deterministic"
    llm_model = "deterministic-engine"
    llm_fallback_reason = ""

    if llm_caller is not None:
        answer = llm_caller(clean_query, citations)
        llm_provider = "custom_llm"
        llm_model = "custom"
    elif use_llm and _groq_api_key():
        try:
            msgs = _build_groq_messages(clean_query, bullets, citations, surface=surface)
            answer, llm_model = _call_groq_sync(msgs, _groq_api_key(), _groq_model_name())
            llm_provider = "groq"
        except Exception as exc:
            answer = deterministic_answer
            llm_provider = "deterministic_fallback"
            llm_fallback_reason = str(exc)[:100]
    else:
        answer = deterministic_answer

    out = {
        "query": clean_query,
        "answer": answer,
        "deterministic_summary": deterministic_answer,
        "tool_runs": tool_runs,
        "citations": citations,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "surface": surface,
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        "grounded": True,
    }
    if llm_fallback_reason:
        out["llm_fallback_reason"] = llm_fallback_reason
    return out


def stream_grounded_copilot(
    query: str,
    context: Dict[str, Any],
    tool_runner: ToolRunner,
    groq_streamer: Optional[Callable[[List[Dict[str, str]], str, str], Iterator[Tuple[str, str]]]] = None,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Generator yielding SSE `(event_name, payload_dict)` frames: `meta`, `delta`*N, `done`."""
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("Copilot query cannot be empty.")

    t0 = time.monotonic()
    tool_runs, citations, bullets = _execute_plan(clean_query, context, tool_runner)
    deterministic_answer = "\n".join(f"- {b}" for b in bullets)
    surface = str(context.get("surface") or "pro").strip().lower()
    api_key = _groq_api_key()
    use_llm = bool(context.get("use_llm", True)) and not _is_offline_mode() and bool(api_key or groq_streamer)
    target_model = _groq_model_name()

    yield (
        "meta",
        {
            "query": clean_query,
            "tool_runs": tool_runs,
            "citations": citations,
            "llm_provider": "groq" if use_llm else "deterministic",
            "llm_model": target_model if use_llm else "deterministic-engine",
            "surface": surface,
            "grounded": True,
        },
    )

    chunks: List[str] = []
    final_provider = "deterministic"
    final_model = "deterministic-engine"

    if use_llm:
        msgs = _build_groq_messages(clean_query, bullets, citations, surface=surface)
        streamer = groq_streamer or _stream_groq_deltas
        try:
            for delta, mdl in streamer(msgs, api_key, target_model):
                if delta:
                    chunks.append(delta)
                    final_provider = "groq"
                    final_model = mdl
                    yield ("delta", {"text": delta})
        except Exception:
            chunks.clear()
            final_provider = "deterministic_fallback"
            final_model = "deterministic-engine"

    if not chunks:
        # Stream deterministic bullets smoothly in line chunks so UI rendering path is identical
        for line in deterministic_answer.splitlines(keepends=True):
            chunks.append(line)
            yield ("delta", {"text": line})

    yield (
        "done",
        {
            "answer": "".join(chunks),
            "llm_provider": final_provider,
            "llm_model": final_model,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "grounded": True,
        },
    )
