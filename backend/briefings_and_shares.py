"""
briefings_and_shares.py
-----------------------

Phase 14 (v12.0) Automated Daily Alerts, Multi-Channel EOD Briefings &
Cryptographically Signed Read-Only Shareable Snapshots (Gate G-22):

1. Multi-Channel Alert & EOD Delivery Store (SQLite, workspace-isolated):
   - Supports Discord (Rich Embeds), Slack (Block Kit), Telegram Bot API,
     Generic JSON Webhook, and In-App Digest.
   - Strict daily idempotency enforced via SQLite
     UNIQUE(workspace_id, channel_id, eval_date, delivery_kind).
2. Automated EOD Briefing Composer & Background Post-Close Scheduler:
   - Combines live Market Weather, active Markov/HMM Regime, Portfolio Health,
     Drift, Overlap X-Ray, Tax-Loss Savings, and triggered alert rules.
3. HMAC-SHA256 Signed Read-Only Shareable Snapshots:
   - Freezes point-in-time Portfolio or Regime briefs with optional
     mask_dollars privacy mode (strips exact dollar net worth before storage).
   - Tamper-evident constant-time HMAC verification, TTL expiration, and
     instant revocation; viewers have strictly read-only access with zero
     mutation capability against the creator's workspace.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse
import urllib.request


PHASE14_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS briefing_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alert_channels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    name TEXT NOT NULL,
    channel_type TEXT NOT NULL,
    target TEXT NOT NULL,
    include_eod_briefing INTEGER NOT NULL DEFAULT 1,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS briefing_deliveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace_id TEXT NOT NULL,
    channel_id INTEGER NOT NULL,
    eval_date TEXT NOT NULL,
    delivery_kind TEXT NOT NULL DEFAULT 'eod_briefing',
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL DEFAULT 0,
    summary_text TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    delivered_at REAL NOT NULL,
    UNIQUE(workspace_id, channel_id, eval_date, delivery_kind)
);

CREATE TABLE IF NOT EXISTS share_snapshots (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    title TEXT NOT NULL,
    snapshot_type TEXT NOT NULL,
    mask_dollars INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL,
    revoked INTEGER NOT NULL DEFAULT 0,
    view_count INTEGER NOT NULL DEFAULT 0
);
"""

ALLOWED_CHANNEL_TYPES = {"discord", "slack", "telegram", "webhook", "digest"}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _validate_channel_target(channel_type: str, target: str) -> str:
    clean = str(target or "").strip()
    if channel_type == "digest":
        return clean or "in-app"
    if not clean:
        raise ValueError(f"Target destination is required for {channel_type} channel.")
    if channel_type == "telegram":
        if ":" not in clean:
            raise ValueError("Telegram target must use format '<bot_token>:<chat_id>'.")
        return clean[:256]
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{channel_type.title()} target must be a valid http(s) webhook URL.")
    return clean[:500]


def _mask_target_for_display(channel_type: str, target: str) -> str:
    if channel_type == "digest":
        return "In-App Daily Digest"
    if channel_type == "telegram":
        parts = target.rsplit(":", 1)
        chat_id = parts[-1] if len(parts) == 2 else "***"
        return f"Telegram chat {chat_id}"
    parsed = urlparse(target)
    tail = parsed.path[-8:] if len(parsed.path) > 8 else parsed.path
    return f"{parsed.scheme}://{parsed.netloc}/…{tail}"


# ---------------- EOD Briefing Composer & Channel Formatters ----------------

def compose_eod_briefing(
    pulse: Dict[str, Any],
    portfolio_overview: Optional[Dict[str, Any]] = None,
    accounting: Optional[Dict[str, Any]] = None,
    triggered_alerts: Optional[List[Dict[str, Any]]] = None,
    eval_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble structured EOD Regime + Portfolio Briefing + Markdown copy."""
    meta = pulse.get("metadata") or {}
    weather = pulse.get("weather") or {}
    ctx = pulse.get("context") or {}
    ds_name = (pulse.get("dataset") or {}).get("name") or "S&P 500"

    as_of = str(eval_date or meta.get("latest_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
    latest_close = _safe_float(meta.get("latest_close"), 0.0)
    latest_ret = _safe_float(meta.get("latest_return"), 0.0)
    vol_20d = _safe_float(ctx.get("vol_20d"), 0.0)
    regime_name = str(meta.get("current_state") or weather.get("weather") or "Neutral")
    streak = int(meta.get("current_streak") or 1)
    tone = str(weather.get("tone") or "neutral")

    pf_block: Dict[str, Any] = {}
    if portfolio_overview:
        s = portfolio_overview.get("summary") or {}
        h = portfolio_overview.get("health") or {}
        pf_meta = portfolio_overview.get("portfolio") or {}
        ticket = portfolio_overview.get("rebalance_ticket") or {}
        xray = (accounting or {}).get("overlap_xray") or {}
        tlh = (accounting or {}).get("tax_loss_harvesting") or {}
        tx = (accounting or {}).get("twr_xirr") or {}
        pf_block = {
            "name": str(pf_meta.get("name") or "Portfolio"),
            "total_nav": round(_safe_float(s.get("total_nav")), 2),
            "day_pnl": round(_safe_float(s.get("day_pnl")), 2),
            "day_pnl_pct": round(_safe_float(s.get("day_pnl_pct")), 5),
            "unrealized_pct": round(_safe_float(s.get("unrealized_pnl_pct")), 5),
            "health_score": int(h.get("score") or 0),
            "health_grade": str(h.get("grade") or "--"),
            "rebalance_orders": int(ticket.get("order_count") or 0),
            "max_drift": round(_safe_float(ticket.get("max_abs_drift")), 4),
            "overlap_grade": str(xray.get("overlap_grade") or "Clean"),
            "overlap_score": int(xray.get("overlap_score") or 0),
            "tlh_savings": round(_safe_float(tlh.get("estimated_tax_savings")), 2),
            "twr_annualized": round(_safe_float(tx.get("twr_annualized")), 5),
            "xirr_annualized": round(_safe_float(tx.get("xirr_annualized")), 5),
        }

    alerts = list(triggered_alerts or [])
    headline = (
        f"REGIME EOD Brief ({as_of}) — {weather.get('weather', regime_name)}: "
        f"{ds_name} {latest_close:,.2f} ({latest_ret * 100:+.2f}%)"
    )

    md_lines = [
        f"# REGIME Daily EOD Briefing — {as_of}",
        "",
        f"**Market Weather:** {weather.get('weather', regime_name)} ({weather.get('headline', '')})",
        f"- **{ds_name}:** `{latest_close:,.2f}` ({latest_ret * 100:+.2f}% 1D) · Regime `{regime_name}` ({streak}d streak)",
        f"- **Risk / 20D Vol:** `{ctx.get('risk_tier', 'Moderate')}` ({vol_20d * 100:.1f}% ann. vol)",
    ]
    if pf_block:
        md_lines.extend([
            "",
            f"## Portfolio Checkup — {pf_block['name']}",
            f"- **Total Value:** `${pf_block['total_nav']:,.2f}` (`{pf_block['day_pnl']:+,.2f}` / `{pf_block['day_pnl_pct'] * 100:+.2f}%` today)",
            f"- **Health Score:** `{pf_block['health_score']}/100` (`{pf_block['health_grade']}`) · **Overlap X-Ray:** `{pf_block['overlap_grade']}` ({pf_block['overlap_score']}/100)",
            f"- **TWR / XIRR:** `{pf_block['twr_annualized'] * 100:+.1f}%` / `{pf_block['xirr_annualized'] * 100:+.1f}%` · **Tax-Loss Savings:** `${pf_block['tlh_savings']:,.0f}`",
            f"- **Rebalance Status:** `{pf_block['rebalance_orders']}` order(s) suggested (max drift `{pf_block['max_drift'] * 100:.1f}%`)",
        ])
    if alerts:
        md_lines.extend(["", "## Triggered Alert Rules"])
        for a in alerts[:10]:
            md_lines.append(f"- **{a.get('rule_name', 'Alert')}:** {a.get('message', '')}")
    else:
        md_lines.extend(["", "_No custom threshold alert rules tripped on this session._"])

    return {
        "eval_date": as_of,
        "headline": headline,
        "tone": tone,
        "market": {
            "dataset_name": ds_name,
            "latest_close": round(latest_close, 2),
            "latest_return": round(latest_ret, 5),
            "regime": regime_name,
            "streak_days": streak,
            "vol_20d": round(vol_20d, 5),
            "weather": str(weather.get("weather") or regime_name),
            "guidance": str(weather.get("guidance") or ""),
            "risk_tier": str(ctx.get("risk_tier") or "Moderate"),
        },
        "portfolio": pf_block,
        "triggered_alerts": alerts,
        "markdown": "\n".join(md_lines),
    }


def format_channel_payload(channel_type: str, target: str, briefing: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Format an EOD briefing into native Discord, Slack, Telegram, or generic JSON webhook payloads."""
    mkt = briefing.get("market") or {}
    pf = briefing.get("portfolio") or {}
    alerts = briefing.get("triggered_alerts") or []
    tone = briefing.get("tone", "neutral")

    if channel_type == "discord":
        color = 0x2DD4A0 if tone == "positive" else 0xFB4B6E if tone == "caution" else 0xE6B35C
        fields = [
            {
                "name": mkt.get("dataset_name", "Market"),
                "value": f"`{mkt.get('latest_close', 0):,.2f}` ({mkt.get('latest_return', 0) * 100:+.2f}% 1D)",
                "inline": True,
            },
            {
                "name": "Regime / Vol",
                "value": f"{mkt.get('regime', '--')} ({mkt.get('streak_days', 1)}d) · {mkt.get('vol_20d', 0) * 100:.1f}% vol",
                "inline": True,
            },
        ]
        if pf:
            fields.append({
                "name": f"Portfolio ({pf.get('name', 'Core')})",
                "value": (
                    f"NAV `${pf.get('total_nav', 0):,.0f}` ({pf.get('day_pnl_pct', 0) * 100:+.2f}%) · "
                    f"Health `{pf.get('health_grade', '--')}` · TLH `${pf.get('tlh_savings', 0):,.0f}`"
                ),
                "inline": False,
            })
        if alerts:
            fields.append({
                "name": f"Triggered Alerts ({len(alerts)})",
                "value": "\n".join(f"• {a.get('message', '')}" for a in alerts[:5])[:1000],
                "inline": False,
            })
        return target, {
            "username": "REGIME Quant Desk",
            "embeds": [{
                "title": briefing.get("headline", "REGIME Daily Briefing"),
                "description": mkt.get("guidance", ""),
                "color": color,
                "fields": fields,
                "footer": {"text": f"REGIME v12.0 · {briefing.get('eval_date', '')}"},
            }],
        }

    if channel_type == "slack":
        blocks: List[Dict[str, Any]] = [
            {"type": "header", "text": {"type": "plain_text", "text": briefing.get("headline", "REGIME EOD Brief")[:150]}},
            {
                "type": "section",
                "fields": [
                    {"type": "mrkdwn", "text": f"*{mkt.get('dataset_name', 'Market')}*\n`{mkt.get('latest_close', 0):,.2f}` ({mkt.get('latest_return', 0) * 100:+.2f}%)"},
                    {"type": "mrkdwn", "text": f"*Regime & Risk*\n{mkt.get('weather', '--')} · {mkt.get('risk_tier', 'Moderate')} ({mkt.get('vol_20d', 0) * 100:.1f}%)"},
                ],
            },
        ]
        if pf:
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"*{pf.get('name', 'Portfolio')}*: `${pf.get('total_nav', 0):,.2f}` "
                        f"(`{pf.get('day_pnl_pct', 0) * 100:+.2f}%` 1D) · Grade *{pf.get('health_grade', '--')}* · "
                        f"Tax Savings `${pf.get('tlh_savings', 0):,.0f}`"
                    ),
                },
            })
        if alerts:
            blocks.append({
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": "*Triggered Alerts:*\n" + "\n".join(f"• {a.get('message', '')}" for a in alerts[:5]),
                },
            })
        return target, {"text": briefing.get("headline", "REGIME EOD Brief"), "blocks": blocks}

    if channel_type == "telegram":
        bot_token, chat_id = target.rsplit(":", 1)
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        return url, {
            "chat_id": chat_id,
            "text": briefing.get("markdown", briefing.get("headline", ""))[:4000],
            "parse_mode": "Markdown",
        }

    # Generic JSON Webhook or In-App Digest
    return target, {
        "event": "regime_eod_briefing",
        "eval_date": briefing.get("eval_date"),
        "headline": briefing.get("headline"),
        "market": mkt,
        "portfolio": pf,
        "triggered_alerts": alerts,
        "markdown": briefing.get("markdown"),
    }


def _strip_dollars_from_snapshot(snapshot_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Privacy scrubber: when mask_dollars=True, removes exact dollar net worth &
    position dollar sizes BEFORE persisting the frozen snapshot to SQLite.
    """
    clean = json.loads(json.dumps(payload))
    if snapshot_type != "portfolio_brief":
        return clean

    pf = clean.get("portfolio")
    if isinstance(pf, dict):
        pf["cash"] = None
        pf["masked"] = True

    summary = clean.get("summary")
    if isinstance(summary, dict):
        for k in ("total_nav", "invested_value", "cash", "cost_basis", "day_pnl", "unrealized_pnl", "var_21d_95_dollars"):
            if k in summary:
                summary[k] = None

    for h in clean.get("holdings") or []:
        if isinstance(h, dict):
            for k in ("shares", "market_value", "cost_basis", "day_pnl", "unrealized_pnl"):
                if k in h:
                    h[k] = None

    for sc in (clean.get("crash_test") or {}).get("scenarios") or []:
        if isinstance(sc, dict) and "portfolio_dollars" in sc:
            sc["portfolio_dollars"] = None

    acct = clean.get("accounting")
    if isinstance(acct, dict):
        tx = acct.get("twr_xirr")
        if isinstance(tx, dict):
            for k in ("ending_nav", "net_invested", "explicit_deposits", "explicit_withdrawals", "dividends_received", "total_dollar_gain"):
                if k in tx:
                    tx[k] = None
        tlh = acct.get("tax_loss_harvesting")
        if isinstance(tlh, dict):
            tlh["total_harvestable_loss"] = None
            tlh["estimated_tax_savings"] = None
            for c in tlh.get("candidates") or []:
                if isinstance(c, dict):
                    for k in ("market_value", "cost_basis", "unrealized_loss", "estimated_tax_savings"):
                        if k in c:
                            c[k] = None

    return clean


# ---------------- Persistent SQLite Manager ----------------

class BriefingAndShareManager:
    """Thread-safe SQLite manager for alert channels, idempotent EOD deliveries, and HMAC signed snapshots."""

    def __init__(self, db_path: str, secret_key: Optional[str] = None) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.executescript(PHASE14_SCHEMA_SQL)
        self._secret = self._load_or_create_secret(secret_key)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _load_or_create_secret(self, explicit: Optional[str]) -> bytes:
        env_secret = (explicit or os.environ.get("REGIME_SHARE_SECRET") or "").strip()
        if env_secret:
            return env_secret.encode("utf-8")
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT value FROM briefing_config WHERE key = 'share_hmac_secret'").fetchone()
                if row and row["value"]:
                    return str(row["value"]).encode("utf-8")
                generated = secrets.token_hex(32)
                conn.execute(
                    "INSERT OR REPLACE INTO briefing_config (key, value) VALUES ('share_hmac_secret', ?)",
                    (generated,),
                )
                return generated.encode("utf-8")

    # ---------------- Channels CRUD ----------------

    def create_channel(
        self,
        workspace_id: str,
        name: str,
        channel_type: str,
        target: str,
        include_eod_briefing: bool = True,
    ) -> Dict[str, Any]:
        ctype = str(channel_type or "").strip().lower()
        if ctype not in ALLOWED_CHANNEL_TYPES:
            raise ValueError(f"channel_type must be one of {sorted(ALLOWED_CHANNEL_TYPES)}.")
        clean_target = _validate_channel_target(ctype, target)
        clean_name = (str(name or "").strip() or f"{ctype.title()} Channel")[:80]
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO alert_channels
                    (workspace_id, name, channel_type, target, include_eod_briefing, enabled, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (workspace_id, clean_name, ctype, clean_target, 1 if include_eod_briefing else 0, now),
                )
                cid = int(cur.lastrowid)
        return {
            "id": cid,
            "workspace_id": workspace_id,
            "name": clean_name,
            "channel_type": ctype,
            "target_masked": _mask_target_for_display(ctype, clean_target),
            "include_eod_briefing": bool(include_eod_briefing),
            "enabled": True,
            "created_at": now,
        }

    def list_channels(self, workspace_id: str, include_secrets: bool = False) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM alert_channels WHERE workspace_id = ? ORDER BY id DESC",
                    (workspace_id,),
                ).fetchall()
                out = []
                for r in rows:
                    item = {
                        "id": int(r["id"]),
                        "workspace_id": str(r["workspace_id"]),
                        "name": str(r["name"]),
                        "channel_type": str(r["channel_type"]),
                        "target_masked": _mask_target_for_display(str(r["channel_type"]), str(r["target"])),
                        "include_eod_briefing": bool(r["include_eod_briefing"]),
                        "enabled": bool(r["enabled"]),
                        "created_at": float(r["created_at"]),
                    }
                    if include_secrets:
                        item["target"] = str(r["target"])
                    out.append(item)
                return out

    def list_all_enabled_workspaces(self) -> List[str]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT workspace_id FROM alert_channels WHERE enabled = 1"
                ).fetchall()
                return [str(r["workspace_id"]) for r in rows]

    def delete_channel(self, workspace_id: str, channel_id: int) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM alert_channels WHERE id = ? AND workspace_id = ?",
                    (int(channel_id), workspace_id),
                )
                return cur.rowcount > 0

    # ---------------- Idempotent Delivery Engine (Gate G-22a) ----------------

    def dispatch_briefing(
        self,
        workspace_id: str,
        briefing: Dict[str, Any],
        delivery_kind: str = "eod_briefing",
        dry_run: bool = False,
        poster: Optional[Callable[[str, Dict[str, Any]], int]] = None,
    ) -> Dict[str, Any]:
        """
        Deliver an EOD briefing to all enabled channels for workspace_id.
        Strictly idempotent per (workspace_id, channel_id, eval_date, delivery_kind):
        re-running on the same date never sends duplicate outbound messages.
        """
        eval_date = str(briefing.get("eval_date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))[:10]
        channels = [
            c for c in self.list_channels(workspace_id, include_secrets=True)
            if c["enabled"] and (delivery_kind != "eod_briefing" or c["include_eod_briefing"])
        ]

        # If workspace has no external channels configured yet, record an idempotent In-App Digest (channel_id = 0)
        if not channels:
            channels = [{
                "id": 0,
                "name": "In-App Daily Digest",
                "channel_type": "digest",
                "target": "in-app",
                "target_masked": "In-App Daily Digest",
            }]

        def _default_post(url: str, payload: Dict[str, Any]) -> int:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "REGIME-Quant-Terminal/12.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                return int(getattr(resp, "status", 200))

        send_fn = poster or _default_post
        results: List[Dict[str, Any]] = []
        sent_count = 0
        skipped_count = 0

        for ch in channels:
            cid = int(ch["id"])
            ctype = str(ch["channel_type"])
            url, formatted = format_channel_payload(ctype, str(ch["target"]), briefing)

            # Check idempotency key BEFORE any outbound network call
            with self._lock:
                with self._connect() as conn:
                    exists = conn.execute(
                        """
                        SELECT id, status, delivered_at FROM briefing_deliveries
                        WHERE workspace_id = ? AND channel_id = ? AND eval_date = ? AND delivery_kind = ?
                        """,
                        (workspace_id, cid, eval_date, delivery_kind),
                    ).fetchone()
                    if exists is not None:
                        skipped_count += 1
                        results.append({
                            "channel_id": cid,
                            "channel_name": ch["name"],
                            "channel_type": ctype,
                            "eval_date": eval_date,
                            "status": "skipped_duplicate",
                            "idempotent_skip": True,
                        })
                        continue

            # Dispatch outbound if external channel & not dry_run
            status_lbl = "delivered"
            http_code = 200
            if ctype == "digest":
                status_lbl = "delivered"
            elif dry_run:
                status_lbl = "dry_run"
                http_code = 0
            else:
                try:
                    http_code = int(send_fn(url, formatted))
                    status_lbl = "delivered" if 200 <= http_code < 300 else "failed"
                except Exception as exc:
                    status_lbl = "failed"
                    http_code = 0
                    formatted = {**formatted, "_delivery_error": str(exc)}

            now = time.time()
            with self._lock:
                with self._connect() as conn:
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO briefing_deliveries
                        (workspace_id, channel_id, eval_date, delivery_kind, status, http_status, summary_text, payload_json, delivered_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            workspace_id,
                            cid,
                            eval_date,
                            delivery_kind,
                            status_lbl,
                            http_code,
                            briefing.get("headline", ""),
                            json.dumps(formatted),
                            now,
                        ),
                    )
                    if cur.rowcount == 0:
                        skipped_count += 1
                        results.append({
                            "channel_id": cid,
                            "channel_name": ch["name"],
                            "channel_type": ctype,
                            "eval_date": eval_date,
                            "status": "skipped_duplicate",
                            "idempotent_skip": True,
                        })
                        continue

            sent_count += 1
            results.append({
                "channel_id": cid,
                "channel_name": ch["name"],
                "channel_type": ctype,
                "eval_date": eval_date,
                "status": status_lbl,
                "http_status": http_code,
                "idempotent_skip": False,
                "payload_preview": formatted,
            })

        return {
            "workspace_id": workspace_id,
            "eval_date": eval_date,
            "delivery_kind": delivery_kind,
            "sent_count": sent_count,
            "skipped_duplicate_count": skipped_count,
            "results": results,
        }

    def list_deliveries(self, workspace_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT d.*, COALESCE(c.name, 'In-App Daily Digest') AS channel_name,
                           COALESCE(c.channel_type, 'digest') AS channel_type
                    FROM briefing_deliveries d
                    LEFT JOIN alert_channels c ON c.id = d.channel_id
                    WHERE d.workspace_id = ?
                    ORDER BY d.delivered_at DESC, d.id DESC
                    LIMIT ?
                    """,
                    (workspace_id, int(max(1, min(limit, 200)))),
                ).fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "channel_id": int(r["channel_id"]),
                        "channel_name": str(r["channel_name"]),
                        "channel_type": str(r["channel_type"]),
                        "eval_date": str(r["eval_date"]),
                        "delivery_kind": str(r["delivery_kind"]),
                        "status": str(r["status"]),
                        "http_status": int(r["http_status"]),
                        "summary_text": str(r["summary_text"]),
                        "delivered_at": float(r["delivered_at"]),
                    }
                    for r in rows
                ]

    # ---------------- Signed Read-Only Shareable Snapshots (Gate G-22b) ----------------

    def _sign_share_id(self, share_id: str) -> str:
        return hmac.new(self._secret, share_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def make_share_token(self, share_id: str) -> str:
        return f"{share_id}.{self._sign_share_id(share_id)}"

    def verify_share_token(self, token: str) -> Optional[str]:
        raw = str(token or "").strip()
        if "." not in raw:
            return None
        share_id, sig = raw.split(".", 1)
        if not share_id or not sig:
            return None
        expected = self._sign_share_id(share_id)
        if not hmac.compare_digest(sig, expected):
            return None
        return share_id

    def create_share_snapshot(
        self,
        workspace_id: str,
        title: str,
        snapshot_type: str,
        payload: Dict[str, Any],
        mask_dollars: bool = False,
        expires_in_days: Optional[int] = 30,
    ) -> Dict[str, Any]:
        stype = str(snapshot_type or "portfolio_brief").strip().lower()
        if stype not in ("portfolio_brief", "regime_brief"):
            raise ValueError("snapshot_type must be 'portfolio_brief' or 'regime_brief'.")

        clean_title = (str(title or "").strip() or ("Portfolio Snapshot" if stype == "portfolio_brief" else "Regime Brief"))[:100]
        frozen_payload = _strip_dollars_from_snapshot(stype, payload) if mask_dollars else json.loads(json.dumps(payload))
        share_id = secrets.token_urlsafe(9).replace("-", "").replace("_", "")[:12]
        now = time.time()
        expires_at = (now + float(expires_in_days) * 86400.0) if (expires_in_days and int(expires_in_days) > 0) else None

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO share_snapshots
                    (id, workspace_id, title, snapshot_type, mask_dollars, payload_json, created_at, expires_at, revoked, view_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0)
                    """,
                    (
                        share_id,
                        workspace_id,
                        clean_title,
                        stype,
                        1 if mask_dollars else 0,
                        json.dumps(frozen_payload, allow_nan=False),
                        now,
                        expires_at,
                    ),
                )

        token = self.make_share_token(share_id)
        return {
            "id": share_id,
            "token": token,
            "title": clean_title,
            "snapshot_type": stype,
            "mask_dollars": bool(mask_dollars),
            "created_at": now,
            "expires_at": expires_at,
            "revoked": False,
            "read_only": True,
            "share_path_pro": f"/?share={token}",
            "share_path_guided": f"/simple?share={token}",
        }

    def resolve_share_token(self, token: str) -> Tuple[int, Dict[str, Any]]:
        """Verify HMAC signature and return strictly read-only frozen snapshot."""
        share_id = self.verify_share_token(token)
        if not share_id:
            return 403, {"error": "Invalid or tampered share link signature."}

        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM share_snapshots WHERE id = ?", (share_id,)).fetchone()
                if row is None:
                    return 404, {"error": "Shared snapshot not found."}
                if bool(row["revoked"]):
                    return 410, {"error": "This shared snapshot link has been revoked by its owner."}
                exp = row["expires_at"]
                if exp is not None and time.time() > float(exp):
                    return 410, {"error": "This shared snapshot link has expired."}
                conn.execute("UPDATE share_snapshots SET view_count = view_count + 1 WHERE id = ?", (share_id,))
                views = int(row["view_count"]) + 1
                return 200, {
                    "id": str(row["id"]),
                    "title": str(row["title"]),
                    "snapshot_type": str(row["snapshot_type"]),
                    "mask_dollars": bool(row["mask_dollars"]),
                    "created_at": float(row["created_at"]),
                    "expires_at": float(exp) if exp is not None else None,
                    "view_count": views,
                    "read_only": True,
                    "signature_verified": True,
                    "snapshot": json.loads(row["payload_json"]),
                }

    def list_shares(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM share_snapshots WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 40",
                    (workspace_id,),
                ).fetchall()
                out = []
                for r in rows:
                    sid = str(r["id"])
                    tok = self.make_share_token(sid)
                    out.append({
                        "id": sid,
                        "token": tok,
                        "title": str(r["title"]),
                        "snapshot_type": str(r["snapshot_type"]),
                        "mask_dollars": bool(r["mask_dollars"]),
                        "created_at": float(r["created_at"]),
                        "expires_at": float(r["expires_at"]) if r["expires_at"] is not None else None,
                        "revoked": bool(r["revoked"]),
                        "view_count": int(r["view_count"]),
                        "share_path_pro": f"/?share={tok}",
                        "share_path_guided": f"/simple?share={tok}",
                    })
                return out

    def revoke_share(self, workspace_id: str, share_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE share_snapshots SET revoked = 1 WHERE id = ? AND workspace_id = ?",
                    (str(share_id), workspace_id),
                )
                return cur.rowcount > 0


# ---------------- Background Post-Close Daily Briefing Scheduler ----------------

class DailyBriefingScheduler:
    """Lightweight daemon thread checking hourly for post-close EOD briefing dispatch."""

    def __init__(self, run_callback: Callable[[], None], utc_hour: int = 21, poll_seconds: int = 1800) -> None:
        self._callback = run_callback
        self._utc_hour = max(0, min(23, int(utc_hour)))
        self._poll_seconds = max(60, int(poll_seconds))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="regime-eod-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self._poll_seconds):
            try:
                now_utc = datetime.now(timezone.utc)
                # Weekdays (Mon-Fri) at or after configured post-close UTC hour
                if now_utc.weekday() < 5 and now_utc.hour >= self._utc_hour:
                    self._callback()
            except Exception:
                continue
