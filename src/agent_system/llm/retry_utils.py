"""Retry utilities for LLM clients.

Common retry and error handling utilities shared across LLM client implementations.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from typing import Any, Awaitable, TypeGuard, TypeVar

_T = TypeVar("_T")


#: The wait as a message says it ("Please retry in 32.48s", "in 10h20m12.3s"), and as Google's RetryInfo does: JSON, or
#: the text of the dict it was read into, with single quotes.
_RETRY_DELAY = re.compile(r"""(?:retry in |['"]retryDelay['"]\s*:\s*['"])((?:\d+(?:\.\d+)?(?:ms|[hms]))+)""", re.I)
_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def parse_retry_delay(error_msg: str) -> float | None:
    """The seconds an error text asks to wait, else None. A ``Retry-After`` header has another form
    (``llm_common.http_status.retry_after_seconds``)."""
    match = _RETRY_DELAY.search(error_msg)
    if not match:
        return None
    return sum(float(number) * _UNIT_SECONDS[unit.lower()]
               for number, unit in re.findall(r"([\d.]+)(ms|[hms])", match[1], re.I))


#: The longest wait a provider asks for that a client sleeps itself.
MAX_RETRY_AFTER_SECONDS = 60.0


def asks_too_long(seconds: float | None) -> TypeGuard[float]:
    """Whether a provider asks for a wait no client sleeps: it raises at once with this ``retry_after`` instead. While
    it slept, the fallback chain could not run and the model would stay open to every other agent."""
    return seconds is not None and seconds > MAX_RETRY_AFTER_SECONDS


#: The number only as a word: a request id or a token count may hold the digits 429.
_RATE_LIMIT = re.compile(r"\b429\b|rate[ _-]limit|resource_exhausted|quota|too many requests", re.I)


def _status_code(error: Exception) -> int | None:
    """The HTTP status an SDK error carries (``status_code``, ``code``, ``response.status_code``), else None.
    A number outside the HTTP range is a code of another kind (gRPC counts from 0 to 16)."""
    for value in (getattr(error, "status_code", None), getattr(error, "code", None),
                  getattr(getattr(error, "response", None), "status_code", None)):
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def is_rate_limit_error(error: Exception) -> bool:
    """Whether to wait and ask again: by the error's HTTP status, and only without one by its words, which a final
    refusal may hold as well (a 403 "requires a quota project")."""
    status = _status_code(error)
    return status == 429 if status is not None else _RATE_LIMIT.search(str(error)) is not None


async def execute_with_cancellation(call: Awaitable[_T], cancellation_token: Any, check_interval: float = 0.1) -> _T:
    """The result of *call* (a coroutine or a task), or ``CancelledError`` once the token is cancelled, whatever then
    ended the call (its cause). The agent loop takes nothing else for a cancel: any other error walks the fallback chain.

    The call has ended when this returns or raises, a cancel from outside included: a request only asked to stop still
    holds the connection its caller closes next, and one left running is billed to its end. Without a token nothing
    is watched. *check_interval* is in seconds.
    """
    task = asyncio.ensure_future(call)
    try:
        if not cancellation_token:
            return await task
        while not task.done() and not cancellation_token.is_cancelled:
            await asyncio.wait({task}, timeout=check_interval)
        if task.done():
            return task.result()
        task.cancel()
        await task
    except (Exception, asyncio.CancelledError) as error:
        if cancellation_token and cancellation_token.is_cancelled:
            raise asyncio.CancelledError("Request cancelled by user") from error
        raise
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
    raise asyncio.CancelledError("Request cancelled by user")   # the call took the cancel and answered after all
