"""Which network failures the LLM clients try again: httpx's transport errors and a raw ssl.SSLError, never a
certificate that failed verification -- raw, or wrapped by httpcore as during the handshake -- nor a request
this side got wrong."""
from __future__ import annotations

import ssl
import sys
import types

import httpx

from plugins.llm_common.errors import lost_connection
from plugins.llm_common.network_errors import (
    failed_after,
    is_permanent_network_error,
    is_transient_network_error,
)


def _raised(error: BaseException, wrapper: BaseException) -> BaseException:
    """``wrapper`` raised from ``error``, as httpx/httpcore chain them."""
    try:
        raise wrapper from error
    except BaseException as caught:  # noqa: BLE001 - the test builds the chain on purpose
        return caught


def test_a_raw_ssl_error_is_transient_like_a_transport_error():
    assert is_transient_network_error(ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] bad record mac"))
    assert is_transient_network_error(httpx.ReadError("connection reset"))
    assert is_transient_network_error(httpx.ReadTimeout(""))


def test_a_certificate_error_is_never_transient_raw_or_wrapped():
    cert = ssl.SSLCertVerificationError(1, "certificate verify failed")
    assert not is_transient_network_error(cert)
    wrapped = _raised(cert, httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]"))
    assert is_permanent_network_error(wrapped)
    assert not is_transient_network_error(wrapped)


def test_a_request_this_side_got_wrong_is_never_transient():
    assert not is_transient_network_error(httpx.UnsupportedProtocol("Request URL is missing an 'http://' scheme"))
    assert not is_transient_network_error(httpx.LocalProtocolError("Illegal header value"))
    assert is_transient_network_error(httpx.ProxyError("502 Bad Gateway from the proxy"))


def test_the_message_tells_a_failure_at_once_from_one_after_the_attempts():
    cert = ssl.SSLCertVerificationError(1, "certificate verify failed")
    assert "certificate" in failed_after(_raised(cert, httpx.ConnectError("x")), 3)
    assert failed_after(httpx.UnsupportedProtocol("no scheme"), 3).startswith("at once")
    assert failed_after(ssl.SSLError(1, "bad record mac"), 3) == "after 3 attempts"


def test_other_errors_are_not_network_errors():
    assert not is_transient_network_error(ValueError("bad json"))
    assert not is_transient_network_error(OSError("disk full"))
    assert not is_permanent_network_error(httpx.ConnectError("refused"))


def test_a_half_imported_aiohttp_is_no_error(monkeypatch):
    """Another thread imports it with the Google SDK while a client here loses its connection."""
    monkeypatch.setitem(sys.modules, "aiohttp", types.ModuleType("aiohttp"))
    assert is_transient_network_error(httpx.ReadError("reset"))
    assert lost_connection(httpx.ReadError("reset"))
