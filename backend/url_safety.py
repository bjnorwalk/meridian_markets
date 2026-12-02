"""
url_safety.py
-------------

Outbound webhook URL validation and SSRF protection for alerts and EOD briefing channels.
Blocks non-HTTP(S) schemes, embedded credentials, internal/reserved hostnames,
literal private/loopback/link-local IP addresses, DNS rebinding to non-global IPs,
and redirects to unsafe destinations.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.request
from typing import Any
from urllib.parse import urlparse


BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)

BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_outbound_webhook_url(url: str, *, resolve_dns: bool = False) -> str:
    """Validate an outbound webhook URL against SSRF vectors.

    Raises ValueError with an actionable message if the URL is disallowed.
    """
    clean = str(url or "").strip()
    if not clean:
        raise ValueError("Webhook URL cannot be empty.")
    if len(clean) > 2048:
        raise ValueError("Webhook URL is too long.")
    if any(ch in clean for ch in ("\r", "\n", "\x00")):
        raise ValueError("Webhook URL contains invalid control characters.")

    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Webhook URL must use http:// or https://.")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError("Webhook URL must include a valid hostname.")
    if parsed.username or parsed.password:
        raise ValueError("Webhook URL must not embed credentials.")

    host = parsed.hostname.strip().lower().rstrip(".")
    if not host:
        raise ValueError("Webhook URL must include a valid hostname.")
    if host in BLOCKED_HOSTNAMES or any(host.endswith(suf) for suf in BLOCKED_SUFFIXES):
        raise ValueError(f"Webhook host '{host}' is not allowed.")

    # Block literal private/loopback/link-local/reserved IPv4 & IPv6 addresses
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise ValueError(f"Webhook IP '{host}' points to a private or non-global network.")
        return clean

    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError(f"Unable to resolve webhook host '{host}': {exc}") from exc
        if not infos:
            raise ValueError(f"Webhook host '{host}' did not resolve to any address.")
        for _, _, _, _, sockaddr in infos:
            addr_str = sockaddr[0]
            try:
                resolved_ip = ipaddress.ip_address(addr_str)
            except ValueError as exc:
                raise ValueError(f"Invalid resolved address for webhook host '{host}'.") from exc
            if _is_disallowed_ip(resolved_ip):
                raise ValueError(f"Webhook host '{host}' resolved to disallowed IP '{addr_str}'.")

    return clean


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target against SSRF rules before following."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_outbound_webhook_url(newurl, resolve_dns=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_safe_webhook(req: urllib.request.Request, timeout: float = 5.0) -> Any:
    """Validate target URL + DNS and execute the outbound webhook request safely."""
    validate_outbound_webhook_url(req.full_url, resolve_dns=True)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    return opener.open(req, timeout=timeout)
