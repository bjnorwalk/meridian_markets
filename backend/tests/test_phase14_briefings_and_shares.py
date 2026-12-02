"""
test_phase14_briefings_and_shares.py
------------------------------------
Verification tests for Phase 14 (v12.0) Gate G-22:
- Multi-channel native formatting (Discord Embeds, Slack Blocks, Telegram Bot API, Generic Webhook)
- Strictly idempotent daily delivery per (workspace_id, channel_id, eval_date, delivery_kind)
- Cryptographic HMAC-SHA256 signed shareable snapshots: tamper rejection (403),
  privacy dollar-masking (zero dollar leak), instant revocation (410), and frozen immutability
"""

from __future__ import annotations

import json
import os
import sys
import unittest

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import api_service
from briefings_and_shares import compose_eod_briefing, format_channel_payload


class TestPhase14BriefingsAndShares(unittest.TestCase):
    def test_gate_g22_channel_payload_formatting_discord_slack_telegram_webhook(self) -> None:
        sample_brief = compose_eod_briefing(
            pulse={
                "dataset": {"name": "S&P 500 Index"},
                "metadata": {"latest_date": "2026-12-01", "latest_close": 7404.20, "latest_return": 0.0081, "current_state": "Bull", "current_streak": 3},
                "weather": {"weather": "Clear Skies", "tone": "positive", "headline": "Steady uptrend", "guidance": "Stay invested."},
                "context": {"vol_20d": 0.145, "risk_tier": "Calm"},
            },
            triggered_alerts=[{"rule_name": "Regime Flip", "message": "Switched to Bull"}],
        )

        url_d, pay_d = format_channel_payload("discord", "https://discord.com/api/webhooks/123/abc", sample_brief)
        self.assertIn("discord.com", url_d)
        self.assertEqual(len(pay_d["embeds"]), 1)
        self.assertEqual(pay_d["embeds"][0]["color"], 0x2DD4A0)

        url_s, pay_s = format_channel_payload("slack", "https://hooks.slack.com/services/T/B/X", sample_brief)
        self.assertIn("slack.com", url_s)
        self.assertTrue(len(pay_s["blocks"]) >= 2)

        url_t, pay_t = format_channel_payload("telegram", "999999:TESTTOKEN:-100123456", sample_brief)
        self.assertIn("api.telegram.org/bot999999:TESTTOKEN/sendMessage", url_t)
        self.assertEqual(pay_t["chat_id"], "-100123456")

        url_w, pay_w = format_channel_payload("webhook", "https://example.com/hook", sample_brief)
        self.assertEqual(url_w, "https://example.com/hook")
        self.assertEqual(pay_w["event"], "regime_eod_briefing")

    def test_gate_g22_idempotent_daily_dispatch_and_workspace_isolation(self) -> None:
        ws_a = "test_p14_ws_a"
        ws_b = "test_p14_ws_b"

        st_c, ch_res = api_service.handle_briefing_channel_create(
            {
                "name": "Desk Discord",
                "channel_type": "discord",
                "target": "https://discord.com/api/webhooks/111111/testtoken",
                "include_eod_briefing": True,
            },
            workspace_id=ws_a,
        )
        self.assertEqual(st_c, 200)
        ch_id = int(ch_res["channel"]["id"])

        # Workspace B cannot delete Workspace A's channel
        st_del_b, _ = api_service.handle_briefing_channel_delete(ch_id, workspace_id=ws_b)
        self.assertEqual(st_del_b, 404)

        sent_calls = []

        def fake_poster(url: str, payload: dict) -> int:
            sent_calls.append((url, payload))
            return 204

        # First run on 2026-12-01 delivers once
        st1, res1 = api_service.handle_briefing_run(
            {"eval_date": "2026-12-01", "dry_run": False},
            workspace_id=ws_a,
            poster=fake_poster,
        )
        self.assertEqual(st1, 200)
        self.assertEqual(res1["dispatch"]["sent_count"], 1)
        self.assertEqual(res1["dispatch"]["skipped_duplicate_count"], 0)
        self.assertEqual(len(sent_calls), 1)
        json.dumps(res1, allow_nan=False)

        # Second run on the SAME date MUST be strictly idempotent (zero duplicate posts)
        st2, res2 = api_service.handle_briefing_run(
            {"eval_date": "2026-12-01", "dry_run": False},
            workspace_id=ws_a,
            poster=fake_poster,
        )
        self.assertEqual(st2, 200)
        self.assertEqual(res2["dispatch"]["sent_count"], 0)
        self.assertEqual(res2["dispatch"]["skipped_duplicate_count"], 1)
        self.assertEqual(len(sent_calls), 1)

        # New date (2026-12-02) dispatches cleanly again
        st3, res3 = api_service.handle_briefing_run(
            {"eval_date": "2026-12-02", "dry_run": False},
            workspace_id=ws_a,
            poster=fake_poster,
        )
        self.assertEqual(st3, 200)
        self.assertEqual(res3["dispatch"]["sent_count"], 1)
        self.assertEqual(len(sent_calls), 2)

        # Clean up channel
        st_del_a, _ = api_service.handle_briefing_channel_delete(ch_id, workspace_id=ws_a)
        self.assertEqual(st_del_a, 200)

    def test_gate_g22_signed_share_tamper_resistance_privacy_mask_and_revocation(self) -> None:
        ws_owner = "test_p14_share_owner"
        ws_other = "test_p14_share_other"

        st_cr, cr = api_service.handle_share_create(
            {
                "snapshot_type": "portfolio_brief",
                "title": "Privacy Masked Q4 Brief",
                "mask_dollars": True,
                "expires_in_days": 7,
            },
            workspace_id=ws_owner,
        )
        self.assertEqual(st_cr, 200)
        share = cr["share"]
        token = share["token"]
        share_id = share["id"]
        self.assertIn(".", token)
        self.assertTrue(share["read_only"])

        # Resolve valid signed token
        st_res, resolved = api_service.handle_share_resolve(token)
        self.assertEqual(st_res, 200)
        self.assertTrue(resolved["signature_verified"])
        self.assertTrue(resolved["read_only"])
        self.assertTrue(resolved["mask_dollars"])
        json.dumps(resolved, allow_nan=False)

        # Verify privacy mode scrubbed ALL exact dollar balances while preserving percentages & health grade
        snap = resolved["snapshot"]
        self.assertIsNone(snap["summary"]["total_nav"])
        self.assertIsNone(snap["summary"]["cash"])
        self.assertIsNotNone(snap["health"]["grade"])
        for h in snap["holdings"]:
            self.assertIsNone(h["market_value"])
            self.assertIsNone(h["shares"])
            self.assertGreaterEqual(h["weight"], 0.0)

        # Tampering with even 1 character of HMAC signature MUST fail with 403
        bad_sig_char = "0" if token[-1] != "0" else "1"
        tampered = token[:-1] + bad_sig_char
        st_tamp, _ = api_service.handle_share_resolve(tampered)
        self.assertEqual(st_tamp, 403)

        # Unrelated workspace cannot revoke owner's share link
        st_rev_other, _ = api_service.handle_share_revoke(share_id, workspace_id=ws_other)
        self.assertEqual(st_rev_other, 404)

        # Owner revokes -> subsequent resolve returns 410 Gone
        st_rev_ok, _ = api_service.handle_share_revoke(share_id, workspace_id=ws_owner)
        self.assertEqual(st_rev_ok, 200)
        st_after, _ = api_service.handle_share_resolve(token)
        self.assertEqual(st_after, 410)

    def test_gate_g22_regime_brief_share_and_frozen_immutability(self) -> None:
        ws = "test_p14_immut_ws"
        # Mint regime brief
        st_r, res_r = api_service.handle_share_create(
            {"snapshot_type": "regime_brief", "dataset": "sp500", "title": "SP500 Regime Snap"},
            workspace_id=ws,
        )
        self.assertEqual(st_r, 200)
        st_get, got = api_service.handle_share_resolve(res_r["share"]["token"])
        self.assertEqual(st_get, 200)
        self.assertEqual(got["snapshot_type"], "regime_brief")
        self.assertIn("weather", got["snapshot"])
        json.dumps(got, allow_nan=False)

        # Mint unmasked portfolio brief, then mutate cash -> frozen snapshot remains immutable
        st_p, res_p = api_service.handle_share_create(
            {"snapshot_type": "portfolio_brief", "mask_dollars": False, "title": "Frozen NAV Test"},
            workspace_id=ws,
        )
        self.assertEqual(st_p, 200)
        tok_p = res_p["share"]["token"]
        st_before, snap_before = api_service.handle_share_resolve(tok_p)
        self.assertEqual(st_before, 200)
        frozen_cash = snap_before["snapshot"]["summary"]["cash"]

        # Mutate live workspace cash
        api_service.handle_portfolio_upsert_position({"cash": float(frozen_cash or 0.0) + 55555.0}, workspace_id=ws)

        # Frozen snapshot must still report the original cash amount
        st_after, snap_after = api_service.handle_share_resolve(tok_p)
        self.assertEqual(st_after, 200)
        self.assertAlmostEqual(snap_after["snapshot"]["summary"]["cash"], frozen_cash, places=2)


if __name__ == "__main__":
    unittest.main()
