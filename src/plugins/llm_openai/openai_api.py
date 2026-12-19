"""Error reading and usage shaping shared by the OpenAI client's request paths."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Optional

import httpx

from plugins.llm_common.quota import quota_exhausted


def _status_of(error: BaseException) -> Optional[int]:
    """The HTTP status of an SDK or httpx status error, else None."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _seconds(value: Any) -> Optional[float]:
    """A rate-limit header as seconds: ``20``, ``1.5s``, ``200ms``, ``6m0s``, ``1h2m``."""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    try:
        return float(v)
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", v)
    if not parts or "".join(number + unit for number, unit in parts) != v:
        return None
    unit_seconds = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(number) * unit_seconds[unit] for number, unit in parts)


def _rate_limit_hint(error: BaseException) -> Optional[float]:
    """The wait a 429 names: Retry-After, else the later of OpenAI's two reset headers."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    if not isinstance(headers, Mapping):
        return None
    hint = _seconds(headers.get("retry-after"))
    if hint is None:
        hint = max((h for h in (_seconds(headers.get("x-ratelimit-reset-requests")),
                                _seconds(headers.get("x-ratelimit-reset-tokens"))) if h), default=None)
    return hint or None


def _handshake_refusal(error: BaseException, url: str) -> Optional[httpx.HTTPStatusError]:
    """A Realtime handshake the server answered with a status other than 101, as httpx's status error."""
    from websockets.exceptions import InvalidStatus

    if not isinstance(error, InvalidStatus):
        return None
    status = error.response.status_code
    request = httpx.Request("GET", url)
    body = (error.response.body or b"").decode("utf-8", "replace")[:500]
    return httpx.HTTPStatusError(f"HTTP {status}: {body}".rstrip(": "), request=request,
                                 response=httpx.Response(status, text=body, request=request))


def _is_quota(text: str) -> bool:
    """An exhausted quota (OpenAI: insufficient_quota, "exceeded your current quota"): no wait helps."""
    return quota_exhausted(text)


def _usage_dict(usage: Any) -> Optional[dict]:
    """The SDK's usage object in the shape the hooks and the cost readers take."""
    if not usage:
        return None
    out: dict[str, Any] = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                           "total_tokens": usage.total_tokens}
    details = getattr(usage, "prompt_tokens_details", None)
    if details:
        out["prompt_tokens_details"] = {"cached_tokens": getattr(details, "cached_tokens", 0) or 0}
    details = getattr(usage, "completion_tokens_details", None)
    if details:
        # As reported: a detail of the completion, never computed from it.
        out["completion_tokens_details"] = {"reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0}
    return out
