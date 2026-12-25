"""The error a failed request raises, in the types the agent loop's fallback chain reads."""
from __future__ import annotations

from typing import Any, Optional

import httpx

from agent_system.llm.models import (
    LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from agent_system.llm.retry_utils import parse_retry_delay

from .http_status import retry_after_seconds
from .network_errors import NETWORK_ERRORS, of_aiohttp
from .quota import quota_exhausted

__all__ = ["asked_wait", "lost_connection", "out_of_quota", "status_of", "typed_error", "with_cause"]


def status_of(error: BaseException) -> Optional[int]:
    """The HTTP status an error carries: its response's, or an SDK's ``status_code`` or ``code``.

    A success is none: an error event inside a 200 stream names its status in ``code``.
    """
    for value in (getattr(getattr(error, "response", None), "status_code", None),
                  getattr(error, "status_code", None), getattr(error, "code", None)):
        # `code` means other things elsewhere: a WebSocket's close code, an error's name
        if isinstance(value, int) and not isinstance(value, bool) and 300 <= value <= 599:
            return value
    return None


def asked_wait(error: BaseException) -> Optional[float]:
    """The seconds a refusal asks to wait: ``Retry-After``, else when the limit that was hit is reset, else its text's."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    # The other limit's reset says nothing: a day's requests are often hours from theirs.
    hit = "requests" if headers.get("x-ratelimit-remaining-requests") == "0" else "tokens"
    for name in ("retry-after", f"x-ratelimit-reset-{hit}"):
        if (seconds := retry_after_seconds(headers.get(name))) is not None:
            return seconds
    return parse_retry_delay(str(error))


def out_of_quota(error: BaseException) -> bool:
    """Whether a 429 says an account cap is reached. When some limit is reset, or a wait of nothing, tells no throttle."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    asked = retry_after_seconds(headers.get("retry-after")) or parse_retry_delay(str(error))  # Google's is in the body
    return quota_exhausted(str(error), asked or None)


def with_cause(typed: BaseException, error: BaseException) -> BaseException:
    """*typed*, to be raised for *error*. An error that is raised as it is keeps the cause it has."""
    if typed is not error:
        typed.__cause__ = error
    return typed


def lost_connection(error: BaseException, also: tuple[type[BaseException], ...] = ()) -> bool:
    """Whether the connection failed, not the request; *also* are an SDK's own classes for that."""
    return isinstance(error, (*NETWORK_ERRORS, TimeoutError, *of_aiohttp("ClientError"), *also))


def typed_error(error: BaseException, *, provider: str, model: str, message: str = "",
                status: Optional[int] = None, retry_after: Optional[float] = None, retried: bool = False,
                quota: Optional[bool] = None,
                connection_errors: tuple[type[BaseException], ...] = ()) -> BaseException:
    """What *error*, the end of a request, is raised as -- *error* itself when it is no provider failure.

    A 429 blocks the model for every agent (an account cap for longer), a 5xx and a lost connection
    move this run on to its next profile; so does any other status, as ``httpx.HTTPStatusError``,
    which also blocks a dead key or model.

    *status* when the error does not carry it, *message* the provider's words when ``str(error)`` is
    not them, *quota* when more than the message says whether an account cap is reached,
    *connection_errors* the SDK's own classes for a connection that failed.
    """
    message = message or str(error) or type(error).__name__
    if status is None:
        status = status_of(error)
    names: dict[str, Any] = {"provider": provider, "model": model}
    if status == 429:
        if quota_exhausted(message, retry_after or None) if quota is None else quota:
            return LLMQuotaExhaustedError(f"Quota exhausted: {message}", **names,
                                          retry_after=retry_after, retried=retried)
        return LLMRateLimitError(f"Rate limit exceeded: {message}", **names,
                                 retry_after=retry_after, retried=retried)
    if status is not None and not message.startswith(f"HTTP {status}"):
        message = f"HTTP {status}: {message}"
    if status is not None and status >= 500:
        return LLMServerError(message, **names, status_code=status)
    if status is not None:
        if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == status:
            return error
        response = getattr(error, "response", None)
        if not isinstance(response, httpx.Response) or response.status_code != status:
            request = httpx.Request("POST", f"https://{provider}.invalid/{model}")
            response = httpx.Response(status, text=message, request=request)
        return httpx.HTTPStatusError(message, request=response.request, response=response)
    if lost_connection(error, connection_errors):
        cause = error.__cause__  # an SDK says only "Connection error."
        why = f" ({type(cause).__name__}: {cause})" if cause and isinstance(error, connection_errors) else ""
        return LLMConnectionError(f"Network/protocol error: {type(error).__name__}: {message}{why}", **names)
    return error
