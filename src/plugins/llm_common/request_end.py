"""One provider request as the hooks and the run's status line see it.

The message debugger, the otel chat span and the cost readers see only what reaches
pre_llm_request and post_llm_response, so every request reports its start once, each retry, and
its end exactly once -- also when a cancel, an abandoned stream or an unexpected error ended it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Optional

from .api_keys import shown_url

__all__ = ["RequestReport", "ending_error"]

logger = logging.getLogger(__name__)


def ending_error(error: BaseException) -> str:
    """The post_llm_response error text for a request that ended by *error*."""
    if isinstance(error, asyncio.CancelledError):
        return str(error) or "cancelled"
    if isinstance(error, GeneratorExit):
        return "stream abandoned by the caller"
    return str(error) or type(error).__name__


class RequestReport:
    """What one request of *client* tells the hooks and the status line::

        async with RequestReport(self, "ollama", is_streaming=True, status_scope=scope) as request:
            await request.start(url, body)
            ...
            await request.end(usage=usage, finish_reason=reason)

    An end nobody reported is reported when the block is left, with ``usage`` as far as it is
    known by then. A request that never started reports nothing.

    *extra* is asked for further fields of every report when it is sent, not when it is built.
    """

    def __init__(self, client: Any, provider: str, *, is_streaming: bool, status_scope: Any = None,
                 extra: Optional[Callable[[], dict[str, Any]]] = None) -> None:
        self.client = client
        self.provider = provider
        self.is_streaming = is_streaming
        self.url = ""
        self.usage: Any = None
        self.ended = False
        self._status_scope = status_scope
        self._extra = extra
        self._started_at: Optional[float] = None

    async def __aenter__(self) -> "RequestReport":
        return self

    async def __aexit__(self, exc_type: Any, exc: Optional[BaseException], tb: Any) -> None:
        if self._started_at is None or self.ended:
            return
        if exc is None:
            await self.end(usage=self.usage)
        else:
            await self.end(error=ending_error(exc), usage=self.usage)

    def _info(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.client.model, "url": self.url,
                "is_streaming": self.is_streaming, "timestamp_ms": time.time() * 1000,
                **(self._extra() if self._extra else {})}

    async def start(self, url: str, payload: Any) -> None:
        self.url = shown_url(url)
        self._started_at = time.time()
        await self.client._notify_pre_request({**self._info(), "payload": payload})

    async def end(self, **info: Any) -> None:
        self.ended = True  # before the await: a cancel landing in the hook must not report twice
        duration_ms = (time.time() - self._started_at) * 1000 if self._started_at else None
        await self.client._notify_post_response({**self._info(), "duration_ms": duration_ms, **info})

    async def status(self, message: str) -> None:
        """Show *message* on the run's status line; one that fails never ends the request."""
        if self._status_scope is None:
            return
        try:
            await self._status_scope.progress(message)
        except Exception as error:
            logger.debug("Failed to report LLM status: %s", error)

    async def retry(self, why: str, wait: float, attempt: int, retries: int, cancellation_token: Any = None,
                    *, detail: str = "", response_data: Any = None) -> None:
        """Say that attempt number *attempt* (from 0) failed and is repeated, then wait.

        *why* goes to the status line, the log and the hook; *detail* -- the provider's own words --
        only to the last two. A cancel ends the wait.
        """
        pause = f" in {wait:.0f}s" if wait > 0 else ""
        await self.status(f"{why}, retry {attempt + 1}/{retries}{pause}: {self.client.model}")
        reason = f"{why}: {detail}" if detail else why
        logger.warning("%s %s: %s -- retry %d/%d%s", self.provider, self.client.model, reason,
                       attempt + 1, retries, pause)
        await self.client._notify_retry(self.provider, self.client.model, self.url, self.is_streaming,
                                        reason, attempt, retries + 1, response_data=response_data)
        if wait > 0:
            await self.client._cancellable_sleep(wait, cancellation_token)
