"""Report a client's requests that no agent wires through llm/hook_notify.py.

No agent wires a client a plugin builds for itself (llm_router's routed client, context_engineer's summaries and
prune checkpoints). Without this its requests reached no pre_llm_request/post_llm_response hook: the message
debugger, otel and the usage tracker never saw them, and their cost counted nowhere. The agent-less path is the right
one, not the calling agent's hooks: the tracker books an agent-less call as spend of its own, and would skip one
carrying the agent -- whose own ledger never sees this call.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Mapping, Optional

import httpx

from agent_system.core.request_context import current_run_session
from agent_system.llm import hook_notify
from agent_system.llm.retry_utils import parse_retry_delay
from agent_system.llm.tls import httpx_verify

from .api_keys import shown_url
from .cancellation import await_call
from .http_status import RETRYABLE_STATUS, retry_after_seconds
from .network_errors import NETWORK_ERRORS, is_permanent_network_error
from .quota import quota_exhausted

__all__ = ["AgentlessRequest", "RequestFailed", "book_as_agentless", "json_object", "named", "refusal"]

logger = logging.getLogger(__name__)

#: The longest Retry-After slept through; a provider that asks for more has answered.
MAX_RETRY_AFTER = 60.0


def book_as_agentless(client: Any, session_id: str = "") -> None:
    """Wire ``client``'s request hooks to the agent-less notifications (idempotent: it sets, never stacks).

    Without ``session_id`` a call is booked to the run it is made in (current_run_session), read per call: a cached
    client serves many sessions."""
    if not hasattr(client, "set_llm_hooks"):
        return

    def session() -> str:
        return session_id or current_run_session.get() or ""

    async def on_request(info: dict) -> None:
        await hook_notify.notify_request(
            provider=info.get("provider") or "unknown", model=info.get("model") or "",
            url=info.get("url") or "", payload=info.get("payload"), session_id=session())

    async def on_response(info: dict) -> None:
        await hook_notify.notify_response(
            provider=info.get("provider") or "unknown", model=info.get("model") or "",
            url=info.get("url") or "", duration_ms=info.get("duration_ms") or 0.0,
            response_data=info.get("response_data"), usage=info.get("usage"),
            session_id=session(), error=info.get("error"),
            finish_reason=info.get("finish_reason"),
            metadata={"served_by": (info.get("routing") or {}).get("selected")})

    client.set_llm_hooks(on_pre_request=on_request, on_post_response=on_response)


class RequestFailed(RuntimeError):
    """An answer that cannot be used; *usage* is what it was billed."""

    def __init__(self, message: str, usage: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.usage = usage


class AgentlessRequest:
    """One request of a client that is no chat client -- speech, images, decisions -- as the hooks see it::

        async with AgentlessRequest(provider, model, url, shown, notify_tts_request, notify_tts_response) as request:
            response = await request.post(json=body, headers=headers, timeout=300, ssl_verify=None, retries=3)
            ...
            await request.end(audio_seconds=seconds)

    *shown* is the payload without its media. An error that leaves the block is reported on the way out,
    with its ``usage`` if it carries one.
    """

    def __init__(self, provider: str, model: str, url: str, shown: dict[str, Any],
                 notify_request: Callable[..., Awaitable[None]],
                 notify_response: Callable[..., Awaitable[None]]) -> None:
        self._url = url
        self._names = {"provider": provider, "model": model, "url": shown_url(url)}
        self._shown = shown
        self._notify_request = notify_request
        self._notify_response = notify_response
        self._ended = False
        self._started_at = 0.0

    async def __aenter__(self) -> "AgentlessRequest":
        self._started_at = time.monotonic()
        await self._notify_request(**self._names, payload=self._shown)
        return self

    async def __aexit__(self, exc_type: Any, exc: Optional[BaseException], tb: Any) -> None:
        if exc is not None and not self._ended:
            usage = getattr(exc, "usage", None)
            await self.end(error=named(exc), finish_reason="error", **({"usage": usage} if usage else {}))

    @property
    def elapsed_ms(self) -> float:
        """How long the running attempt has taken so far."""
        return (time.monotonic() - self._started_at) * 1000

    async def end(self, **fields: Any) -> None:
        self._ended = True  # before the await: a cancel landing in the hook must not report twice
        await self._notify_response(**self._names, duration_ms=self.elapsed_ms, **fields)

    async def retry(self, why: str, wait: float, attempt: int, retries: int,
                    cancellation_token: Any = None) -> None:
        """Say that attempt number *attempt* (from 0) failed and will be repeated, then wait."""
        logger.warning("%s: attempt %d/%d failed (%s) -- retrying in %.0fs",
                       self._names["provider"], attempt + 1, retries + 1, why, wait)
        await self._notify_response(**self._names, duration_ms=self.elapsed_ms, finish_reason="retry",
                                    error=f"[RETRY {attempt + 1}/{retries + 1}] {why}")
        await await_call(asyncio.ensure_future(asyncio.sleep(wait)), cancellation_token)
        self._started_at = time.monotonic()

    async def post(self, *, headers: Mapping[str, str], timeout: Any, ssl_verify: Any, retries: int,
                   cancellation_token: Any = None, statuses: frozenset[int] = RETRYABLE_STATUS,
                   errors: tuple[type[BaseException], ...] = NETWORK_ERRORS, **content: Any) -> httpx.Response:
        """The provider's answer, whatever its status, once another attempt would not better it.

        *content* is the body as httpx takes it. Repeated are the *statuses* -- unless the account is out of
        quota or the provider asks for a long wait -- and the network *errors*. Where a request must not be
        carried out twice, *errors* is ``NEVER_SENT`` and *statuses* leaves out those of a timeout.
        """
        async with httpx.AsyncClient(timeout=timeout, verify=httpx_verify(ssl_verify)) as client:
            for attempt in range(retries + 1):
                if cancellation_token is not None and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")
                asked = None
                try:
                    response = await await_call(
                        asyncio.ensure_future(client.post(self._url, headers=dict(headers), **content)),
                        cancellation_token)
                except NETWORK_ERRORS as error:
                    if attempt == retries or not isinstance(error, errors) or is_permanent_network_error(error):
                        raise
                    why = named(error)
                else:
                    if response.status_code not in statuses or attempt == retries:
                        return response
                    asked = retry_after_seconds(response.headers.get("retry-after"))
                    if asked is None:
                        asked = parse_retry_delay(response.text)  # Google names it in the body
                    if (asked or 0) > MAX_RETRY_AFTER or (
                            response.status_code == 429 and quota_exhausted(response.text, asked or None)):
                        return response
                    why = refusal(response)
                # a wait of nothing would spend every attempt at once
                await self.retry(why, max(asked, 1.0) if asked else 2.0 * (attempt + 1),
                                 attempt, retries, cancellation_token)
        raise AssertionError("unreachable: the last attempt returns or raises")


def named(error: BaseException) -> str:
    """The error with its class: httpx raises a timeout without any text."""
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def refusal(response: httpx.Response) -> str:
    """What an answer that is no success says, for the error it becomes."""
    asked = retry_after_seconds(response.headers.get("retry-after"))
    wait = f", asks to retry after {asked:.0f}s" if asked else ""
    return f"HTTP {response.status_code}{wait}: {response.text[:500]}"


def json_object(response: httpx.Response) -> dict[str, Any]:
    """The body of a success; ``ValueError`` says what else it was."""
    try:
        data = response.json()
    except ValueError as error:
        raise ValueError(f"answered HTTP {response.status_code} with no JSON ({response.text[:200]!r})") from error
    if not isinstance(data, dict):
        raise ValueError(f"answered HTTP {response.status_code} with {type(data).__name__}, not a JSON object "
                         f"({str(data)[:200]})")
    return data
