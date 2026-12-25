"""Safe outbound HTTP fetching: SSRF protection, DNS-rebinding-proof transport, and HTML charset decoding.

Provides three building blocks for fetching URLs supplied by a person or an agent:

* :func:`assert_public` (and :func:`assert_public_sync`): allows ``http`` and ``https`` only, blocks
  cloud-metadata and localhost hostnames explicitly, resolves the host, and verifies that every
  returned address is globally routable — including IPv6 addresses that embed an IPv4 address
  (IPv4-mapped, IPv4-compatible, SIIT, NAT64, local NAT64, 6to4, and Teredo).
* :func:`transport`: returns an :class:`httpx.AsyncBaseTransport` that resolves DNS once inside the
  TCP connect step, validates every returned address, and connects directly to the checked IP while
  keeping the original hostname for the HTTP ``Host`` header, TLS SNI, and certificate verification
  (eliminating the DNS-rebinding race). Environment proxies (``HTTP_PROXY``, ``HTTPS_PROXY``,
  ``ALL_PROXY``, ``NO_PROXY``) and explicit proxies are respected while still validating target URLs.
* :func:`decode_page`: decodes an HTML/text body using the charset from the HTTP ``Content-Type``
  header, else from HTML ``<meta>``/XML declarations, else strict UTF-8, else Windows-1252 (cp1252).
"""
from __future__ import annotations

import asyncio
import codecs
import ipaddress
import re
import socket
import ssl
import urllib.parse
from collections.abc import Mapping
from typing import Any

import httpcore
import httpx
from httpx._utils import URLPattern, get_environment_proxies

from agent_system.llm.tls import httpx_verify

__all__ = [
    "BLOCKED_HOSTS",
    "SafeAsyncTransport",
    "UnsafeURLError",
    "assert_public",
    "assert_public_sync",
    "decode_page",
    "is_public_ip",
    "resolve_public_host",
    "transport",
]

# Hostnames of cloud metadata services and local-only names, blocked explicitly on top of the IP
# checks so odd resolver behaviour or /etc/hosts entries can never bypass SSRF protection.
BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "metadata.azure.internal",
    "instance-data",
})
BLOCKED_LOCAL_HOSTS: frozenset[str] = frozenset({
    "localhost",
    "localhost.localdomain",
})
BLOCKED_HOSTS: frozenset[str] = BLOCKED_METADATA_HOSTS | BLOCKED_LOCAL_HOSTS

# IPv6 ranges carrying an embedded IPv4 address, judged by that IPv4 address because Python's
# is_global treats several of them as public (::/96, 64:ff9b::/96, ::ffff:0:0:0/96, 2002::/16).
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_LOCAL_NAT64 = ipaddress.ip_network("64:ff9b:1::/48")
_V4_COMPATIBLE = ipaddress.ip_network("::/96")
_V4_TRANSLATED = ipaddress.ip_network("::ffff:0:0:0/96")  # SIIT (RFC 2765)
_6TO4 = ipaddress.ip_network("2002::/16")
_TEREDO = ipaddress.ip_network("2001::/32")

_HEADER_CHARSET_RE = re.compile(r"""charset\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s;,]+))""", re.IGNORECASE)
_META_CHARSET_RE = re.compile(rb"""<meta\b[^>]*?\bcharset\s*=\s*["']?\s*([A-Za-z0-9._-]+)""", re.IGNORECASE)
_META_TAG_RE = re.compile(rb"""<meta\b[^>]*>""", re.IGNORECASE)
_META_HTTP_EQUIV_RE = re.compile(rb"""\bhttp-equiv\s*=\s*["']?\s*content-type\b""", re.IGNORECASE)
_META_CONTENT_CHARSET_RE = re.compile(
    rb"""\bcontent\s*=\s*["'][^"']*?\bcharset\s*=\s*([A-Za-z0-9._-]+)""",
    re.IGNORECASE,
)
_XML_ENCODING_RE = re.compile(rb"""<\?xml\b[^>]*?\bencoding\s*=\s*["']([A-Za-z0-9._-]+)["']""", re.IGNORECASE)

#: How many leading bytes of a document are scanned for <meta> / <?xml> charset declarations.
_META_SCAN_BYTES = 8192


class UnsafeURLError(Exception):
    """The URL targets a blocked or non-public host, or uses a disallowed scheme."""


def _unwrap_embedded_ipv4(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, host: str) -> list[
    ipaddress.IPv4Address | ipaddress.IPv6Address
]:
    """Return the IP address(es) that must all be public for *ip* to be considered public."""
    if ip.version != 6:
        return [ip]
    if ip in _LOCAL_NAT64:
        # Local-use NAT64 (RFC 8215): its IPv4 part depends on the operator's prefix length — refuse.
        raise UnsafeURLError(f"Blocked local NAT64 address {ip} for host {host!r}")
    if ip.ipv4_mapped is not None:
        return [ip.ipv4_mapped]
    if ip in _NAT64 or ip in _V4_COMPATIBLE or ip in _V4_TRANSLATED:
        # :: and ::1 are unspecified/loopback IPv6 addresses, already non-global.
        if ip.is_unspecified or ip.is_loopback:
            return [ip]
        return [ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)]
    if ip in _6TO4:
        return [ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF)]
    if ip in _TEREDO and ip.teredo is not None:
        server_v4, client_v4 = ip.teredo
        return [server_v4, client_v4]
    return [ip]


def _is_globally_routable(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def is_public_ip(address: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True iff *address* (including any embedded IPv4 address in IPv6) is globally routable."""
    try:
        raw = str(address).split("%", 1)[0]
        ip = ipaddress.ip_address(raw)
        targets = _unwrap_embedded_ipv4(ip, raw)
    except (ValueError, UnsafeURLError):
        return False
    return all(_is_globally_routable(target) for target in targets)


def _validate_address(addr: str, host: str) -> str:
    """Validate one resolved address string for *host*; return normalized IP string or raise UnsafeURLError."""
    cleaned = addr.split("%", 1)[0]  # drop an IPv6 scope id
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        raise UnsafeURLError(f"Unparseable address {addr!r} for host {host!r}") from None
    for checked in _unwrap_embedded_ipv4(ip, host):
        if not _is_globally_routable(checked):
            shown = str(checked) if str(checked) == cleaned else f"{checked} ({cleaned})"
            raise UnsafeURLError(f"Blocked non-public address {shown} for host {host!r}")
    return str(ip)


def _check_hostname_blocked(host: str) -> None:
    """Reject empty, control-char, metadata, and localhost hostnames before DNS resolution."""
    if not host or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in host):
        raise UnsafeURLError("URL has no valid host")
    normalized = host.rstrip(".").lower()
    if not normalized:
        raise UnsafeURLError("URL has no valid host")
    if normalized in BLOCKED_METADATA_HOSTS:
        raise UnsafeURLError(f"Blocked cloud-metadata host: {host}")
    if normalized in BLOCKED_LOCAL_HOSTS or normalized.endswith(".localhost"):
        raise UnsafeURLError(f"Blocked local host: {host}")


def _parse_and_check_url(url: str) -> tuple[str, int]:
    """Validate URL syntax, scheme (http/https only), host blocklist, and port; return (host, port)."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURLError("URL must be a non-empty string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise UnsafeURLError("URL contains control characters")
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise UnsafeURLError(f"Blocked URL scheme {scheme or '(none)'!r} (only http/https allowed)")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("URL has no host")
    _check_hostname_blocked(host)
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise UnsafeURLError(f"Unusable port in URL: {exc}") from None
    return host, port


def _literal_ip(host: str) -> str | None:
    """If *host* is an IP literal (IPv4 or IPv6), validate it and return its normalized string; else None."""
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped.split("%", 1)[0])
    except ValueError:
        return None
    return _validate_address(stripped, host)


def _extract_checked_ips(infos: list[Any], host: str) -> list[str]:
    if not infos:
        raise UnsafeURLError(f"Host {host!r} resolved to no addresses")
    checked: list[str] = []
    seen: set[str] = set()
    for info in infos:
        ip_str = _validate_address(str(info[4][0]), host)
        if ip_str not in seen:
            seen.add(ip_str)
            checked.append(ip_str)
    return checked


async def resolve_public_host(host: str, port: int) -> list[str]:
    """Resolve *host* once and return all unique validated public IP strings; raise UnsafeURLError on any bad IP."""
    _check_hostname_blocked(host)
    literal = _literal_ip(host)
    if literal is not None:
        return [literal]
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Cannot resolve host {host!r}: {exc}") from None
    return _extract_checked_ips(infos, host)


def _resolve_public_host_sync(host: str, port: int) -> list[str]:
    _check_hostname_blocked(host)
    literal = _literal_ip(host)
    if literal is not None:
        return [literal]
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Cannot resolve host {host!r}: {exc}") from None
    return _extract_checked_ips(infos, host)


async def assert_public(url: str) -> list[str]:
    """Raise :class:`UnsafeURLError` unless *url* is http(s) and every resolved address of its host is public.

    Returns the deduplicated list of validated IP address strings.
    """
    host, port = _parse_and_check_url(url)
    return await resolve_public_host(host, port)


def assert_public_sync(url: str) -> list[str]:
    """Synchronous counterpart of :func:`assert_public`."""
    host, port = _parse_and_check_url(url)
    return _resolve_public_host_sync(host, port)


#: Seconds an address gets before the next one is tried beside it (RFC 8305's "Connection Attempt Delay").
_NEXT_ADDRESS_AFTER = 0.25


class _PinnedPublicBackend(httpcore.AsyncNetworkBackend):
    """httpcore network backend that pins TCP connections to the checked public IP(s) from one DNS lookup.

    Because httpcore calls ``connect_tcp(host, port)`` using the original origin hostname and then
    starts TLS with ``server_hostname=origin.host`` and sends ``Host: origin.host``, connecting to
    the validated IP literal here closes DNS rebinding while keeping Host, SNI, and TLS certificate
    verification intact.
    """

    def __init__(self, inner: httpcore.AsyncNetworkBackend | None = None) -> None:
        self._inner = inner or httpcore.AnyIOBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        waiting = await resolve_public_host(host, port)
        attempts: list[asyncio.Task[httpcore.AsyncNetworkStream]] = []
        running: set[asyncio.Task[httpcore.AsyncNetworkStream]] = set()
        winner: asyncio.Task[httpcore.AsyncNetworkStream] | None = None
        last_error: BaseException | None = None
        try:
            while waiting or running:
                if waiting:
                    attempts.append(asyncio.create_task(self._inner.connect_tcp(
                        host=waiting.pop(0), port=port, timeout=timeout, local_address=local_address,
                        socket_options=socket_options)))
                    running.add(attempts[-1])
                done, running = await asyncio.wait(running, timeout=_NEXT_ADDRESS_AFTER if waiting else None,
                                                   return_when=asyncio.FIRST_COMPLETED)
                for attempt in done:
                    error = attempt.exception()
                    if error is None:
                        winner = attempt
                        return attempt.result()
                    if not isinstance(error, (httpcore.ConnectError, httpcore.ConnectTimeout, OSError)):
                        raise error
                    last_error = error
        finally:
            others = [attempt for attempt in attempts if attempt is not winner]
            for attempt in others:
                attempt.cancel()
            for left in await asyncio.gather(*others, return_exceptions=True):
                if not isinstance(left, BaseException):  # connected as well, a moment later
                    await left.aclose()
        assert last_error is not None  # there is always an address
        raise last_error

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        raise UnsafeURLError(f"Blocked unix socket connection: {path!r}")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _DirectSafeTransport(httpx.AsyncHTTPTransport):
    """Direct HTTP(S) transport backed by :class:`_PinnedPublicBackend`."""

    def __init__(
        self,
        *,
        ssl_context: ssl.SSLContext,
        http1: bool = True,
        http2: bool = False,
        limits: httpx.Limits = httpx._config.DEFAULT_LIMITS,
        retries: int = 0,
        socket_options: Any = None,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        super().__init__(
            verify=ssl_context,
            trust_env=False,
            http1=http1,
            http2=http2,
            limits=limits,
            retries=retries,
            socket_options=socket_options,
        )
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=limits.max_connections,
            max_keepalive_connections=limits.max_keepalive_connections,
            keepalive_expiry=limits.keepalive_expiry,
            http1=http1,
            http2=http2,
            retries=retries,
            socket_options=socket_options,
            network_backend=_PinnedPublicBackend(network_backend),
        )


class SafeAsyncTransport(httpx.AsyncBaseTransport):
    """SSRF-safe and DNS-rebinding-proof ``httpx`` async transport that respects environment and explicit proxies."""

    def __init__(
        self,
        *,
        verify: ssl.SSLContext | str | bool = True,
        cert: Any = None,
        trust_env: bool = True,
        proxy: str | httpx.URL | httpx.Proxy | None = None,
        http1: bool = True,
        http2: bool = False,
        limits: httpx.Limits = httpx._config.DEFAULT_LIMITS,
        retries: int = 0,
        socket_options: Any = None,
        network_backend: httpcore.AsyncNetworkBackend | None = None,
    ) -> None:
        ssl_context = (
            httpx_verify(verify)
            if cert is None and not http2
            else httpx.create_ssl_context(verify=verify, cert=cert, trust_env=trust_env)
        )
        self._direct = _DirectSafeTransport(
            ssl_context=ssl_context,
            http1=http1,
            http2=http2,
            limits=limits,
            retries=retries,
            socket_options=socket_options,
            network_backend=network_backend,
        )
        self.explicit_proxy: str | None = None
        proxy_entries: dict[str, httpx.Proxy | None] = {}
        if proxy is not None:
            proxy_obj = httpx.Proxy(url=proxy) if isinstance(proxy, (str, httpx.URL)) else proxy
            self.explicit_proxy = str(proxy_obj.url)
            proxy_entries = {"all://": proxy_obj}
        elif trust_env:
            proxy_entries = {
                key: None if url is None else httpx.Proxy(url=url)
                for key, url in get_environment_proxies().items()
            }

        self._proxy_urls: dict[URLPattern, str | None] = {}
        self._proxy_mounts: dict[URLPattern, httpx.AsyncHTTPTransport | None] = {}
        for key, proxy_obj in proxy_entries.items():
            pattern = URLPattern(key)
            if proxy_obj is None:
                self._proxy_urls[pattern] = None
                self._proxy_mounts[pattern] = None
            else:
                self._proxy_urls[pattern] = str(proxy_obj.url)
                self._proxy_mounts[pattern] = httpx.AsyncHTTPTransport(
                    verify=ssl_context,
                    cert=cert,
                    trust_env=False,
                    http1=http1,
                    http2=http2,
                    limits=limits,
                    proxy=proxy_obj,
                    retries=retries,
                    socket_options=socket_options,
                )
        self._proxy_urls = dict(sorted(self._proxy_urls.items()))
        self._proxy_mounts = dict(sorted(self._proxy_mounts.items()))

    def proxy_for(self, url: str | httpx.URL) -> str | None:
        """Return the proxy URL that applies to *url*, or ``None`` for a direct connection."""
        parsed = httpx.URL(url) if isinstance(url, str) else url
        for pattern, proxy_url in self._proxy_urls.items():
            if pattern.matches(parsed):
                return proxy_url
        return None

    def _select_proxy_transport(self, url: httpx.URL) -> httpx.AsyncHTTPTransport | None:
        for pattern, mounted in self._proxy_mounts.items():
            if pattern.matches(url):
                return mounted
        return None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        _parse_and_check_url(url_str)
        mounted = self._select_proxy_transport(request.url)
        if mounted is not None:
            await assert_public(url_str)
            return await mounted.handle_async_request(request)
        return await self._direct.handle_async_request(request)

    async def aclose(self) -> None:
        await self._direct.aclose()
        for mounted in self._proxy_mounts.values():
            if mounted is not None:
                await mounted.aclose()


def transport(
    *,
    verify: ssl.SSLContext | str | bool = True,
    cert: Any = None,
    trust_env: bool = True,
    proxy: str | httpx.URL | httpx.Proxy | None = None,
    http1: bool = True,
    http2: bool = False,
    limits: httpx.Limits = httpx._config.DEFAULT_LIMITS,
    retries: int = 0,
    socket_options: Any = None,
    network_backend: httpcore.AsyncNetworkBackend | None = None,
) -> SafeAsyncTransport:
    """Create a DNS-rebinding-proof, proxy-aware ``httpx`` async transport for fetching public URLs."""
    return SafeAsyncTransport(
        verify=verify,
        cert=cert,
        trust_env=trust_env,
        proxy=proxy,
        http1=http1,
        http2=http2,
        limits=limits,
        retries=retries,
        socket_options=socket_options,
        network_backend=network_backend,
    )


#: Codecs of Python that no page is written in: they read escapes or host names, or raise whatever they get.
_NO_PAGE_CODECS = frozenset({"idna", "mbcs", "oem", "punycode", "raw-unicode-escape", "undefined", "unicode-escape",
                             "utf-7"})


def _normalize_encoding(name: str | None) -> str | None:
    """The Python codec for a charset a page or its server names; None for one that cannot decode a page."""
    if not name:
        return None
    cleaned = name.strip().strip("\"'")
    if not cleaned:
        return None
    try:
        canonical = codecs.lookup(cleaned).name
        if canonical.replace("_", "-") in _NO_PAGE_CODECS:
            return None
        b"a".decode(canonical, errors="replace")  # raises for a codec that gives no text (hex, base64, rot13)
    except (LookupError, ValueError):
        return None
    # Per WHATWG Encoding Standard, pages declaring ISO-8859-1 or ASCII commonly carry Windows-1252
    # smart quotes and currency symbols in 0x80-0x9F; decoding as cp1252 preserves them.
    if canonical in ("iso8859-1", "ascii"):
        return "cp1252"
    return canonical


def _header_charset(content_type: str | Mapping[str, str] | None) -> str | None:
    if content_type is None:
        return None
    if isinstance(content_type, Mapping):
        ct = ""
        for k, v in content_type.items():
            if str(k).lower() == "content-type":
                ct = str(v)
                break
    else:
        ct = str(content_type)
    if not ct:
        return None
    match = _HEADER_CHARSET_RE.search(ct)
    if not match:
        return None
    return _normalize_encoding(match.group(1) or match.group(2) or match.group(3))


def _declared_encoding(name: bytes) -> str | None:
    """The codec a declaration inside the document names. Read as ASCII, the document cannot be UTF-16 or UTF-32."""
    enc = _normalize_encoding(name.decode("ascii", errors="ignore"))
    return None if enc is not None and enc.startswith(("utf-16", "utf-32")) else enc


def _meta_charset(body: bytes) -> str | None:
    head = body[:_META_SCAN_BYTES]
    match = _META_CHARSET_RE.search(head)
    if match:
        enc = _declared_encoding(match.group(1))
        if enc:
            return enc
    for tag in _META_TAG_RE.finditer(head):
        raw = tag.group(0)
        if not _META_HTTP_EQUIV_RE.search(raw):
            continue
        content_match = _META_CONTENT_CHARSET_RE.search(raw)
        if content_match:
            enc = _declared_encoding(content_match.group(1))
            if enc:
                return enc
    xml_match = _XML_ENCODING_RE.search(head)
    if xml_match:
        enc = _declared_encoding(xml_match.group(1))
        if enc:
            return enc
    return None


def decode_page(body: bytes | bytearray, content_type: str | Mapping[str, str] | None = None) -> str:
    """Decode *body* using charset from HTTP header, else HTML ``<meta>``/XML tag, else UTF-8, else cp1252."""
    raw = bytes(body)
    if not raw:
        return ""
    header_enc = _header_charset(content_type)
    if header_enc:
        return raw.decode(header_enc, errors="replace")
    meta_enc = _meta_charset(raw)
    if meta_enc:
        return raw.decode(meta_enc, errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")
