"""What the client and its streaming path share about the API: the default URL, the error kinds
and when one is worth a retry, and the typed errors raised to the caller."""

from __future__ import annotations

import math
from typing import Optional

import httpx

from agent_system.llm.models import (
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.retry_utils import parse_retry_delay
from plugins.llm_common.network_errors import NETWORK_ERRORS, is_permanent_network_error
from plugins.llm_common.quota import quota_exhausted

_DEFAULT_URL = "https://api.anthropic.com"


def _error_type(error: BaseException) -> Optional[str]:
    """The API's own error type (``overloaded_error``, ...) from the body the SDK kept."""
    body = getattr(error, "body", None)
    detail = body.get("error") if isinstance(body, dict) else None
    return detail.get("type") if isinstance(detail, dict) else None


def _error_kind(error: BaseException) -> Optional[str]:
    """rate_limit, server, connection or refused -- None for anything that is no API failure.

    Decided by status and error type, not by the message: an error event inside a
    stream arrives with the stream's status 200 and names its kind only in the body.
    """
    import anthropic

    status = getattr(error, "status_code", None) or 0
    kind = _error_type(error)
    if status == 429 or kind == "rate_limit_error":
        return "rate_limit"
    if status >= 500 or kind in ("overloaded_error", "api_error"):
        return "server"
    if isinstance(error, (anthropic.APIConnectionError, *NETWORK_ERRORS)):
        return "connection"
    if isinstance(error, anthropic.APIStatusError):
        return "refused"
    return None


def _worth_retrying(kind: Optional[str], error: BaseException) -> bool:
    """A 5xx or a lost connection, unless the connection failed for good (a certificate, say)."""
    return kind in ("server", "connection") and not is_permanent_network_error(error)


def _error_message(error: BaseException) -> str:
    body = getattr(error, "body", None)
    detail = body.get("error") if isinstance(body, dict) else None
    if isinstance(detail, dict) and detail.get("message"):
        return str(detail["message"])
    return str(error)


def _retry_after(error: BaseException) -> Optional[float]:
    """The wait the API asked for: its retry-after header, else one named in the message."""
    response = getattr(error, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        seconds = float(header) if header else parse_retry_delay(str(error))
    except ValueError:
        seconds = parse_retry_delay(str(error))
    # inf, nan or a negative value is no wait at all -- treated as not asked
    return seconds if seconds is not None and math.isfinite(seconds) and seconds >= 0 else None


def _typed_error(error: BaseException, kind: Optional[str], model: str,
                 retry_after: Optional[float] = None, retried: bool = False) -> BaseException:
    """The error the agent server falls back on for *error* -- or *error* itself.

    The SDK's own exceptions are none of the types the server's profile fallback
    catches, so a refused, overloaded or unreachable model ended the run where
    the chain had a fallback ready.
    """
    status = getattr(error, "status_code", None)
    message = _error_message(error)
    if kind == "rate_limit":
        cls = LLMQuotaExhaustedError if quota_exhausted(message) else LLMRateLimitError
        return cls(f"Rate limit: {message}", provider="anthropic", model=model,
                   retry_after=retry_after, retried=retried)
    if kind == "server":
        # 529 for an overload that came as an error event inside a stream (status 200)
        code = status if status and status >= 500 else (529 if _error_type(error) == "overloaded_error" else 500)
        return LLMServerError(f"HTTP {code}: {message}", provider="anthropic", model=model,
                              status_code=code)
    if kind == "connection":
        return LLMConnectionError(f"Network/protocol error: {type(error).__name__}: {message}",
                                  provider="anthropic", model=model)
    if kind == "refused":
        return httpx.HTTPStatusError(f"HTTP {status}: {message}", request=error.request,
                                     response=error.response)
    return error
