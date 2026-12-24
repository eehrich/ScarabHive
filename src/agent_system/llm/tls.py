"""One TLS context per process instead of one per HTTP client.

``httpx.AsyncClient(verify=True)`` reads the CA bundle into a fresh ``ssl.SSLContext`` (over 100 ms), and the httpx LLM
clients open a client per request. A ready context as ``verify=`` costs nothing.

Sharing is safe as long as every client speaks the same HTTP version: httpcore sets the ALPN protocols on the context at
each connect. A client that enables HTTP/2 needs a context of its own.

The verifying context trusts the OS store and certifi, so a CA that only one of them knows works for every client. Not
where the operator has narrowed the trust with SSL_CERT_FILE or SSL_CERT_DIR: httpx then trusts what is in there, and the
OS store on top would undo it.
"""
from __future__ import annotations

import functools
import os
import ssl

import httpx


def _trust_is_pinned() -> bool:
    """Has the environment pinned the trust base (SSL_CERT_FILE/SSL_CERT_DIR)?"""
    return bool(os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"))


@functools.lru_cache(maxsize=None)
def _context(verify: bool | str) -> ssl.SSLContext:
    # What httpx builds itself: certifi for True, no check for False, a CA file or directory for a str.
    ctx = httpx.create_ssl_context(verify=verify)
    if verify is True and not _trust_is_pinned():
        ctx.load_default_certs()
    return ctx


def httpx_verify(verify: bool | str | ssl.SSLContext | None = True) -> ssl.SSLContext:
    """What to hand to ``httpx.AsyncClient(verify=...)``: a shared context.

    ``None`` means "httpx default", i.e. verify. A context passed in is
    returned as is (a caller that built its own keeps it).
    """
    if isinstance(verify, ssl.SSLContext):
        return verify
    if verify is None:
        verify = True
    return _context(verify)


def network_ssl_verify(system_config: object, default: bool = True) -> bool:
    """``network.ssl_verify`` of a system config: the one way to read it where the config is not typed, as in a
    plugin that makes HTTP calls. ``default`` is the answer for an object without a network section.
    """
    value = getattr(getattr(system_config, "network", None), "ssl_verify", None)
    return default if value is None else bool(value)
