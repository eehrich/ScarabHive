"""How a Gemini request ends: one post_llm_response per request, refusals, and the error raised
after the retries."""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, Optional

import httpx

from plugins.llm_common.network_errors import NETWORK_ERRORS, is_permanent_network_error
from plugins.llm_common.request_end import ending_error


class RequestEnd:
    """One post_llm_response per request, whatever ends it.

    The message debugger, the otel chat span and the cost readers see only what
    reaches post_llm_response. ``start`` sends pre_llm_request; ``report`` sends
    the end (an answer, or a refusal after the retries); ``fail`` is the outer
    guard's: it reports an end nothing has reported yet -- a cancel mid-request
    or during a retry wait, a stream the caller abandoned, an unexpected
    exception -- with the usage seen so far. A request never sent reports nothing.
    """

    def __init__(self, client: Any, provider: str, is_streaming: bool) -> None:
        self.client = client
        self.provider = provider
        self.is_streaming = is_streaming
        self.url = ""
        self.usage: Optional[Dict[str, Any]] = None
        self.ended = False
        self._started_at: Optional[float] = None

    def _info(self) -> Dict[str, Any]:
        return {"provider": self.provider, "model": self.client.model, "url": self.url,
                "is_streaming": self.is_streaming, "timestamp_ms": time.time() * 1000}

    async def start(self, url: str, payload: Any) -> None:
        self.url = url
        self._started_at = time.time()
        await self.client._notify_pre_request({**self._info(), "payload": payload})

    async def report(self, **info: Any) -> None:
        self.ended = True  # before the await: a cancel landing in the hook must not report twice
        duration_ms = (time.time() - self._started_at) * 1000 if self._started_at else None
        await self.client._notify_post_response({**self._info(), "duration_ms": duration_ms, **info})

    async def fail(self, error: BaseException) -> None:
        if self._started_at is not None and not self.ended:
            await self.report(error=ending_error(error), usage=self.usage)


def _status_of(error: BaseException) -> Optional[int]:
    """The HTTP status an error carries: httpx's response, or the SDK's ``code``."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    sdk_errors = sys.modules.get("google.genai.errors")
    if sdk_errors is not None and isinstance(error, sdk_errors.APIError):
        return error.code if isinstance(error.code, int) else None
    return None


def is_refusal(error: BaseException) -> bool:
    """A 4xx that another try of the same request will not change (not 408 or 429),
    or a network failure no other attempt changes (a certificate that failed verification).

    Retried, a dead key or a missing model cost three more requests and 7 s
    before the fallback and the block of the model could happen.
    """
    if is_permanent_network_error(error):
        return True
    status = _status_of(error)
    if "too many states" in str(error).lower():
        return False  # Gemini's sporadic schema 400: a retry does help
    return status is not None and 400 <= status < 500 and status not in (408, 429)


def raise_after_retries(error: Exception, provider: str, model: str, message: str) -> None:
    """Raise what a request that failed after its retries raises.

    The agent server falls back to the next profile only on these: a 5xx as
    LLMServerError, any other refusal as httpx.HTTPStatusError (its status
    decides whether the model is blocked), no answer at all -- timeout, stall,
    dropped connection -- as LLMConnectionError. The SDK's own errors carry the
    status as ``code``. Anything else becomes ``Exception(message)``.
    """
    from agent_system.llm.models import LLMConnectionError, LLMServerError

    status = _status_of(error)
    if status is not None:
        if status >= 500:
            raise LLMServerError(str(error), provider=provider, model=model,
                                 status_code=status) from error
        if isinstance(error, httpx.HTTPStatusError):
            raise error
        request = httpx.Request("POST", f"https://{provider}.invalid/{model}")
        raise httpx.HTTPStatusError(str(error), request=request,
                                    response=httpx.Response(status, request=request)) from error
    aiohttp = sys.modules.get("aiohttp")
    if isinstance(error, (*NETWORK_ERRORS, TimeoutError)) or (
            aiohttp is not None and isinstance(error, aiohttp.ClientError)):
        raise LLMConnectionError(f"{type(error).__name__}: {error}",
                                 provider=provider, model=model) from error
    raise Exception(message) from error
