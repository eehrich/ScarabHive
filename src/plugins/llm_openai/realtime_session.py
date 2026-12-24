"""One WebSocket connection to the OpenAI Realtime API (GA).

The caller reads events itself, one at a time, with a timeout per event: no background task and no queue.
"""
from __future__ import annotations

import asyncio
import json
import logging
import ssl
from typing import Any, Optional
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

DEFAULT_URL = "wss://api.openai.com/v1/realtime"


class RealtimeError(Exception):
    """The connection failed, closed, or went silent."""


def realtime_url(base_url: str | None) -> str:
    """The WebSocket endpoint that belongs to an HTTP base URL."""
    if not base_url:
        return DEFAULT_URL
    return "ws" + base_url.rstrip("/").removeprefix("http") + "/realtime"


class RealtimeSession:
    """Usage::

        session = RealtimeSession("gpt-realtime-mini", api_key)
        try:
            await session.connect()
            while (event := await session.next_event(60))["type"] != "response.done":
                ...
        finally:
            await session.close()
    """

    def __init__(self, model: str, api_key: str, base_url: str = DEFAULT_URL,
                 ssl_context: Optional[ssl.SSLContext] = None):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.ssl_context = ssl_context  # None: the default verification
        self.ws: Optional[Any] = None

    async def connect(self) -> None:
        """Open the socket. A refusal raises ``httpx.HTTPStatusError``, a connection that failed ``RealtimeError``."""
        import websockets
        from websockets.exceptions import InvalidStatus, InvalidURI, WebSocketException

        url = f"{self.base_url}?model={quote(self.model, safe='')}"
        opening = websockets.connect(
            url, additional_headers={"Authorization": f"Bearer {self.api_key}"}, ping_interval=20, ping_timeout=10,
            close_timeout=1, **({"ssl": self.ssl_context} if self.ssl_context is not None else {}))
        opening.process_redirect = lambda refused: refused  # another host would get the key
        try:
            self.ws = await opening
        except InvalidStatus as refused:
            raise _status_error(refused.response, url) from refused
        except InvalidURI as error:
            raise httpx.UnsupportedProtocol(str(error)) from error
        except (OSError, WebSocketException) as error:
            raise RealtimeError(f"no connection: {error or type(error).__name__}") from error

    async def send_event(self, event: dict[str, Any]) -> None:
        import websockets

        if self.ws is None:
            raise RealtimeError("not connected")
        try:
            await self.ws.send(json.dumps(event))
        except websockets.ConnectionClosed as e:
            raise RealtimeError(f"connection closed: {e}") from e

    async def next_event(self, timeout: float) -> dict[str, Any]:
        """The next server event; ``httpx.ReadTimeout`` when none comes, RealtimeError when the socket closed."""
        import websockets

        if self.ws is None:
            raise RealtimeError("not connected")
        try:
            message = await asyncio.wait_for(self.ws.recv(), timeout)
        except asyncio.TimeoutError as e:
            raise httpx.ReadTimeout(f"no event from the Realtime API within {timeout:g}s") from e
        except websockets.ConnectionClosed as e:
            raise RealtimeError(f"connection closed: {e}") from e
        return json.loads(message)

    async def close(self) -> None:
        if self.ws is None:
            return
        ws, self.ws = self.ws, None
        try:
            await ws.close()
        except Exception as e:  # noqa: BLE001 -- closing must not mask the real error
            logger.warning("Error closing Realtime WebSocket: %s", e)


def _status_error(response: Any, url: str) -> httpx.HTTPStatusError:
    """A handshake the server answered with a status other than 101, as httpx's status error."""
    body = (response.body or b"").decode("utf-8", "replace")
    request = httpx.Request("GET", url)
    # Only what names a wait: the body is decoded already.
    headers = [(name, value) for name, value in response.headers.raw_items()
               if name.lower() == "retry-after" or name.lower().startswith("x-ratelimit-")]
    return httpx.HTTPStatusError(
        f"HTTP {response.status_code}: {body[:500]}".rstrip(": "), request=request,
        response=httpx.Response(response.status_code, headers=headers, text=body, request=request))
