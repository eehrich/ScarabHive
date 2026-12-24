"""One POST of a chat client: its connection, the answer to it, and a refusal as the error the request loops read."""
from __future__ import annotations

import contextlib
import socket
from typing import Any, AsyncIterator
from urllib.request import getproxies, proxy_bypass

import httpx

from agent_system.llm.retry_utils import execute_with_cancellation

from .network_errors import NETWORK_ERRORS
from .streams import open_stream

__all__ = ["http_client", "open_answer", "refusal_error"]

#: How much of a refusal's body its error quotes: a proxy answers with a whole HTML page, and Google names the wait
#: of a 429 behind every limit that was hit.
_QUOTED = 5000

#: A firewall drops a connection on which a thinking model is silent for minutes, unless TCP itself keeps it alive.
_KEEP_ALIVE = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)] + [
    (socket.IPPROTO_TCP, getattr(socket, name), value)  # the timing is not to be set on every platform
    for name, value in (("TCP_KEEPIDLE", 15), ("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 5)) if hasattr(socket, name)]


def http_client(url: str, timeout: httpx.Timeout, verify: Any) -> httpx.AsyncClient:
    """The client for a request to *url*. Behind a proxy httpx picks the transport: one of ours would bypass it.

    To be called inside an attempt: it raises for a proxy setting httpx cannot use.
    """
    transport = None if _behind_proxy(url) else httpx.AsyncHTTPTransport(verify=verify, socket_options=_KEEP_ALIVE)
    return httpx.AsyncClient(timeout=timeout, verify=verify, transport=transport)


def _behind_proxy(url: str) -> bool:
    target, proxies = httpx.URL(url), getproxies()
    return bool(proxies.get(target.scheme) or proxies.get("all")) and not proxy_bypass(target.host)


@contextlib.asynccontextmanager
async def open_answer(url: str, cancellation_token: Any, *, timeout: httpx.Timeout, verify: Any,
                      **request: Any) -> AsyncIterator[httpx.Response]:
    """The answer to a POST, its body still to be read. Raises ``httpx.HTTPStatusError`` for a refusal."""
    async with http_client(url, timeout, verify) as http, open_stream(
            http, "POST", url, cancellation_token, **request) as response:
        if response.status_code >= 300:
            raise await refusal_error(response, cancellation_token)
        yield response


async def refusal_error(response: httpx.Response, cancellation_token: Any = None) -> httpx.HTTPStatusError:
    """The refusal with the reason its body gives."""
    said = ""
    with contextlib.suppress(*NETWORK_ERRORS):
        await execute_with_cancellation(response.aread(), cancellation_token)
        said = response.text.strip()[:_QUOTED]
    return httpx.HTTPStatusError(f"HTTP {response.status_code}: {said or response.reason_phrase}",
                                 request=response.request, response=response)
