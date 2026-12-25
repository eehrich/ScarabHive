"""Tests for agent_system.utils.safe_fetch: SSRF guards, DNS-rebinding-proof transport, and decode_page."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Any
from unittest.mock import patch

import httpcore
import httpx
import pytest

from agent_system.utils import safe_fetch
from agent_system.utils import safe_fetch
from agent_system.utils.safe_fetch import (
    UnsafeURLError,
    assert_public,
    assert_public_sync,
    decode_page,
    is_public_ip,
    transport,
)


def _addrinfo(*ips: str, port: int = 443) -> list[tuple[Any, ...]]:
    out = []
    for ip in ips:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
        out.append((family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr))
    return out


# ── assert_public / is_public_ip ─────────────────────────────────────────

@pytest.mark.parametrize("bad_url", [
    "",
    "ftp://example.com/file",
    "file:///etc/passwd",
    "gopher://127.0.0.1:70/",
    "http://",
    "http://example.com:99999/",
    "http://example.com\r\nX-Injected: 1/",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://metadata.google.internal./computeMetadata/v1/",
    "http://metadata.goog/",
    "http://metadata/",
    "http://localhost/",
    "http://sub.localhost/",
    "http://localhost.localdomain/",
    "http://127.0.0.1/",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/",
    "http://100.64.0.1/",
    "http://0.0.0.0/",
    "http://[::1]/",
    "http://[fc00::1]/",
    "http://[fe80::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://[::ffff:10.0.0.5]/",
    "http://[::7f00:1]/",
    "http://[::a00:5]/",
    "http://[::ffff:0:a00:1]/",
    "http://[64:ff9b::a9fe:a9fe]/",
    "http://[64:ff9b:1::808:808]/",
    "http://[2002:7f00:1::1]/",
    "http://[2002:a9fe:a9fe::]/",
    # Teredo with private client IPv4 10.0.0.1 (XOR 0xFFFFFFFF -> f5ff:fffe)
    "http://[2001:0:4136:e378:8000:63bf:f5ff:fffe]/",
])
async def test_assert_public_rejects_unsafe_urls(bad_url):
    with pytest.raises(UnsafeURLError):
        await assert_public(bad_url)
    with pytest.raises(UnsafeURLError):
        assert_public_sync(bad_url)


@pytest.mark.parametrize("good_url,expected", [
    ("http://93.184.216.34/", "93.184.216.34"),
    ("https://[2606:2800:220:1:248:1893:25c8:1946]/", "2606:2800:220:1:248:1893:25c8:1946"),
    ("http://[64:ff9b::808:808]/", "64:ff9b::808:808"),
    ("http://[2002:808:808::1]/", "2002:808:808::1"),
    ("http://[::ffff:8.8.8.8]/", "::ffff:8.8.8.8"),
])
async def test_assert_public_allows_public_literals(good_url, expected):
    want = [str(ipaddress.ip_address(expected))]
    assert await assert_public(good_url) == want
    assert assert_public_sync(good_url) == want


def test_is_public_ip_helpers():
    assert is_public_ip("8.8.8.8")
    assert is_public_ip("64:ff9b::808:808")
    assert not is_public_ip("10.0.0.1")
    assert not is_public_ip("64:ff9b::a9fe:a9fe")
    assert not is_public_ip("64:ff9b:1::808:808")
    assert not is_public_ip("not-an-ip")


async def test_mixed_public_and_private_dns_answer_is_refused():
    loop = asyncio.get_running_loop()
    with patch.object(loop, "getaddrinfo", return_value=_addrinfo("93.184.216.34", "169.254.169.254")):
        with pytest.raises(UnsafeURLError, match="169.254.169.254"):
            await assert_public("https://dual.example/")


# ── DNS-rebinding-proof transport() ──────────────────────────────────────

class _FakeStream(httpcore.AsyncNetworkStream):
    """In-memory TCP stream recording TLS SNI and raw HTTP bytes sent."""

    def __init__(self, response_bytes: bytes, record: dict[str, Any]) -> None:
        self._buf = response_bytes
        self._record = record
        self._closed = False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        chunk, self._buf = self._buf[:max_bytes], self._buf[max_bytes:]
        return chunk

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._record.setdefault("sent", bytearray()).extend(buffer)

    async def aclose(self) -> None:
        self._closed = True

    async def start_tls(
        self,
        ssl_context: Any,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        self._record["sni_hostname"] = server_hostname
        self._record["check_hostname"] = ssl_context.check_hostname
        return self

    def get_extra_info(self, info: str) -> Any:
        return None


class _RecordingBackend(httpcore.AsyncNetworkBackend):
    def __init__(self, response_bytes: bytes, *, fail_ips: set[str] | None = None) -> None:
        self.response_bytes = response_bytes
        self.fail_ips = fail_ips or set()
        self.connects: list[tuple[str, int]] = []
        self.record: dict[str, Any] = {}

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        self.connects.append((host, port))
        if host in self.fail_ips:
            raise httpcore.ConnectError(f"simulated failure on {host}")
        return _FakeStream(self.response_bytes, self.record)

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


async def test_transport_pins_resolved_ip_and_keeps_host_sni_and_cert_check():
    """TCP connects to the validated IP literal while Host header, SNI, and cert check keep the hostname."""
    raw_resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
    backend = _RecordingBackend(raw_resp)
    loop = asyncio.get_running_loop()

    dns_calls = 0

    async def fake_getaddrinfo(host, port, **kwargs):
        nonlocal dns_calls
        dns_calls += 1
        assert host == "public.example"
        return _addrinfo("93.184.216.34", port=port)

    with patch.object(loop, "getaddrinfo", side_effect=fake_getaddrinfo):
        async with httpx.AsyncClient(
            transport=transport(trust_env=False, network_backend=backend),
            follow_redirects=False,
        ) as client:
            resp = await client.get("https://public.example/hello")

    assert resp.status_code == 200 and resp.text == "ok"
    assert dns_calls == 1, "DNS must be resolved exactly once (no second lookup)"
    assert backend.connects == [("93.184.216.34", 443)]
    assert backend.record["sni_hostname"] == "public.example"
    assert backend.record["check_hostname"] is True
    sent = bytes(backend.record["sent"]).decode("ascii", errors="replace")
    assert "Host: public.example\r\n" in sent, sent


async def test_transport_blocks_dns_rebind_between_precheck_and_connect():
    """Even if a pre-check saw a public IP, a rebind to 127.0.0.1 at connect time is blocked before any socket opens."""
    backend = _RecordingBackend(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
    loop = asyncio.get_running_loop()
    answers = iter([_addrinfo("93.184.216.34"), _addrinfo("127.0.0.1")])

    async def rebinding_dns(host, port, **kwargs):
        return next(answers)

    with patch.object(loop, "getaddrinfo", side_effect=rebinding_dns):
        assert await assert_public("https://rebind.example/") == ["93.184.216.34"]
        async with httpx.AsyncClient(
            transport=transport(trust_env=False, network_backend=backend),
        ) as client:
            with pytest.raises(UnsafeURLError, match="127.0.0.1"):
                await client.get("https://rebind.example/")

    assert backend.connects == [], "no TCP connection may be opened to the rebound private IP"


async def test_transport_tries_second_checked_ip_without_reresolving():
    raw_resp = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
    backend = _RecordingBackend(raw_resp, fail_ips={"93.184.216.34"})
    loop = asyncio.get_running_loop()
    dns_calls = 0

    async def dual_dns(host, port, **kwargs):
        nonlocal dns_calls
        dns_calls += 1
        return _addrinfo("93.184.216.34", "93.184.216.35", port=port)

    with patch.object(loop, "getaddrinfo", side_effect=dual_dns):
        async with httpx.AsyncClient(
            transport=transport(trust_env=False, network_backend=backend),
        ) as client:
            resp = await client.get("http://multi.example/")

    assert resp.status_code == 200 and dns_calls == 1
    assert backend.connects == [("93.184.216.34", 80), ("93.184.216.35", 80)]


class _SlowBackend(httpcore.AsyncNetworkBackend):
    """Addresses by the seconds they take to connect; None: they never answer."""

    def __init__(self, delays: dict[str, float | None]) -> None:
        self.delays, self.cancelled, self.closed = delays, [], []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        delay = self.delays[host]
        try:
            await asyncio.sleep(timeout if delay is None else delay)
        except asyncio.CancelledError:
            self.cancelled.append(host)
            raise
        if delay is None:
            raise httpcore.ConnectTimeout(f"no answer from {host}")
        stream = _FakeStream(b"", {})

        async def aclose() -> None:
            self.closed.append(host)

        stream.aclose = aclose
        stream.host = host
        return stream

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


async def _connected(backend: _SlowBackend, timeout: float = 5.0):
    loop = asyncio.get_running_loop()

    async def dns(*args, **kwargs):
        return _addrinfo(*backend.delays)

    with patch.object(loop, "getaddrinfo", side_effect=dns):
        return await safe_fetch._PinnedPublicBackend(backend).connect_tcp("multi.example", 443, timeout=timeout)


async def test_a_dead_address_does_not_hold_up_the_next_one(monkeypatch):
    monkeypatch.setattr(safe_fetch, "_NEXT_ADDRESS_AFTER", 0.02)
    dead = ["2606:4700::1", "2606:4700::2"]
    backend = _SlowBackend({dead[0]: None, dead[1]: None, "93.184.216.34": 0})
    stream = await asyncio.wait_for(_connected(backend), timeout=2.0)  # one connect timeout alone takes 5 s
    assert stream.host == "93.184.216.34"
    assert sorted(backend.cancelled) == dead and backend.closed == []


async def test_a_second_connection_made_at_the_same_moment_is_closed(monkeypatch):
    monkeypatch.setattr(safe_fetch, "_NEXT_ADDRESS_AFTER", 0)
    backend = _SlowBackend({"93.184.216.34": 0.05, "93.184.216.35": 0.05})
    real_wait = asyncio.wait

    async def wait_for_both(tasks, **kwargs):
        done, pending = await real_wait(tasks, **kwargs)
        if done:
            await asyncio.sleep(0.1)
        return done, pending

    monkeypatch.setattr(safe_fetch.asyncio, "wait", wait_for_both)
    stream = await _connected(backend)
    assert backend.closed == [ip for ip in backend.delays if ip != stream.host]


async def test_when_no_address_answers_the_connect_error_comes_through(monkeypatch):
    monkeypatch.setattr(safe_fetch, "_NEXT_ADDRESS_AFTER", 0.01)
    with pytest.raises(httpcore.ConnectTimeout):
        await _connected(_SlowBackend({"93.184.216.34": None, "93.184.216.35": None}), timeout=0.05)


async def test_transport_respects_environment_proxies_and_no_proxy(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://secure-proxy.internal:3128")
    monkeypatch.setenv("NO_PROXY", "direct.example")
    monkeypatch.delenv("ALL_PROXY", raising=False)

    tr = transport(trust_env=True)
    try:
        assert tr.proxy_for("http://public.example/") == "http://proxy.internal:3128"
        assert tr.proxy_for("https://public.example/") == "http://secure-proxy.internal:3128"
        assert tr.proxy_for("https://direct.example/") is None

        # Even with a proxy configured, non-public target URLs are still refused.
        async with httpx.AsyncClient(transport=tr) as client:
            with pytest.raises(UnsafeURLError, match="169.254.169.254"):
                await client.get("http://169.254.169.254/latest/meta-data/")
    finally:
        await tr.aclose()


async def test_transport_rejects_unix_socket_in_pinned_backend():
    backend = safe_fetch._PinnedPublicBackend()
    with pytest.raises(UnsafeURLError, match="unix socket"):
        await backend.connect_unix_socket("/var/run/docker.sock")


async def test_transport_blocks_redirect_to_private_host_when_follow_redirects_enabled():
    redirect_resp = (
        b"HTTP/1.1 302 Found\r\n"
        b"Location: http://169.254.169.254/latest/meta-data/\r\n"
        b"Content-Length: 0\r\n"
        b"Connection: close\r\n\r\n"
    )
    backend = _RecordingBackend(redirect_resp)
    loop = asyncio.get_running_loop()

    async def fake_dns(host, port, **kwargs):
        return _addrinfo("93.184.216.34", port=port)

    with patch.object(loop, "getaddrinfo", side_effect=fake_dns):
        async with httpx.AsyncClient(
            transport=transport(trust_env=False, network_backend=backend),
            follow_redirects=True,
        ) as client:
            with pytest.raises(UnsafeURLError, match="169.254.169.254"):
                await client.get("http://public.example/go")

    assert backend.connects == [("93.184.216.34", 80)]


# ── decode_page() ────────────────────────────────────────────────────────

@pytest.mark.parametrize("charset", ["hex", "rot13", "base64", "zlib", "idna", "undefined", "punycode", "unicode_escape",
                                     "raw_unicode_escape", "utf-7", "utf-16", "utf-32", "no-such-charset"])
def test_a_charset_no_page_can_be_in_counts_as_none(charset):
    """The page names it, so it must neither raise nor garble: UTF-8, else cp1252, as without a declaration."""
    text = "Gr\u00fc\u00dfe \\u0041 +AGE-"
    for declared in (f'<meta charset="{charset}">', f'<?xml version="1.0" encoding="{charset}"?>',
                     f'<meta http-equiv="Content-Type" content="text/html; charset={charset}">'):
        assert decode_page((declared + text).encode("utf-8")) == declared + text
        assert decode_page((declared + text).encode("cp1252")) == declared + text
    if not charset.startswith(("utf-16", "utf-32")):  # which a server may well say, and mean
        assert decode_page(text.encode("utf-8"), f"text/html; charset={charset}") == text
    assert decode_page(text.encode("utf-16"), "text/html; charset=utf-16") == text


def test_decode_page_precedence():
    # 1. Header charset wins (and iso-8859-1 maps to cp1252 for smart quotes / euro sign)
    cp1252_body = b"<html><head><meta charset='utf-8'></head><body>\x93hi\x94 \x80</body></html>"
    assert "\u201chi\u201d \u20ac" in decode_page(cp1252_body, {"Content-Type": "text/html; charset=iso-8859-1"})

    # 2a. HTML5 <meta charset> when header omits charset
    meta5 = b"<html><head><meta charset=\"windows-1252\"></head><body>Gr\xfc\xdfe \x80</body></html>"
    assert "Gr\u00fc\u00dfe \u20ac" in decode_page(meta5, "text/html")

    # 2b. HTML4 <meta http-equiv="Content-Type" content="...; charset=...">
    meta4 = (
        b"<html><head>"
        b'<meta content="text/html; charset=iso-8859-1" http-equiv="Content-Type">'
        b"</head><body>Caf\xe9 \x80</body></html>"
    )
    assert "Caf\u00e9 \u20ac" in decode_page(meta4)

    # 2c. Non-Latin charset declared in <meta>
    euc_jp = b'<html><head><meta charset="euc-jp"></head><body>' + "日本語".encode("euc-jp") + b"</body></html>"
    assert "日本語" in decode_page(euc_jp)

    # 3. Strict UTF-8 when neither header nor <meta> specifies a charset
    utf8 = "<html><body>Ümlaut 銅のコプロセッサ</body></html>".encode("utf-8")
    assert "Ümlaut 銅のコプロセッサ" in decode_page(utf8, "text/html")

    # 4. Windows-1252 fallback when bytes are not valid UTF-8 and no charset is declared
    bare_cp1252 = b"<html><body>Gr\xfc\xdfe \x93smart\x94 \x80</body></html>"
    assert "Gr\u00fc\u00dfe \u201csmart\u201d \u20ac" in decode_page(bare_cp1252, "text/html; charset=bogus-charset")

    # Empty body
    assert decode_page(b"") == ""
