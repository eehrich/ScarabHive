"""Which network failures a provider call should try again.

httpcore turns only timeouts and broken or closed streams into httpx errors on
the anyio backend; an ``ssl.SSLError`` while reading or writing an open
connection comes through raw -- no ``httpx.TransportError``, so a retry branch
that catches only those let one ``bad record mac`` (a TLS record damaged on the
way) end a whole agent run. A new connection, which every attempt opens, gets
past it.

Some failures do not heal and fail at once instead. A certificate that fails
verification: retrying it hides a security problem. During the handshake
httpcore wraps it in ``ConnectError`` (and an SDK in its connection error), so
the check follows the cause chain. And a request this side got wrong -- a URL
without a scheme (``UnsupportedProtocol``), a request that breaks the protocol
(``LocalProtocolError``): every attempt sends the same.
"""
from __future__ import annotations

import ssl
import sys

import httpx

__all__ = ["NETWORK_ERRORS", "NEVER_SENT", "failed_after", "is_permanent_network_error", "is_transient_network_error",
           "of_aiohttp"]

#: What a dropped or damaged connection raises: for ``except`` clauses, which
#: then ask :func:`is_transient_network_error` before they retry.
NETWORK_ERRORS: tuple[type[BaseException], ...] = (httpx.TransportError, httpx.DecodingError, ssl.SSLError)

#: The connection never stood, so the provider did nothing yet: what a request may be repeated after that
#: costs too much to be made twice.
NEVER_SENT: tuple[type[BaseException], ...] = (httpx.ConnectTimeout, httpx.ConnectError, httpx.PoolTimeout)

_PERMANENT: tuple[type[BaseException], ...] = (
    ssl.SSLCertVerificationError, httpx.UnsupportedProtocol, httpx.LocalProtocolError)


def of_aiohttp(name: str) -> tuple[type[BaseException], ...]:
    """An error class of aiohttp, the Google SDK's transport where it is installed and imported.

    None as well while another thread imports it: the module is there before its classes.
    """
    kind = getattr(sys.modules.get("aiohttp"), name, None)
    return (kind,) if kind is not None else ()


def _caused_by(exc: BaseException, kinds: tuple[type[BaseException], ...]) -> bool:
    """Whether ``exc`` or an error in its cause chain is one of ``kinds``."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, kinds):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def is_permanent_network_error(exc: BaseException) -> bool:
    """Whether a failure no other attempt changes caused ``exc``, raw or wrapped."""
    return _caused_by(exc, (*_PERMANENT, *of_aiohttp("InvalidURL")))


def is_transient_network_error(exc: BaseException) -> bool:
    """Whether another attempt on a new connection may get past ``exc``."""
    return isinstance(exc, NETWORK_ERRORS) and not is_permanent_network_error(exc)


def failed_after(exc: BaseException, attempts: int) -> str:
    """How a failure ended, for messages: after ``attempts``, or at once when no attempt could help."""
    if _caused_by(exc, (ssl.SSLCertVerificationError,)):
        return "at once (certificate verification failed, not retried)"
    if is_permanent_network_error(exc):
        return "at once (the request itself is wrong, not retried)"
    return f"after {attempts} attempts"
