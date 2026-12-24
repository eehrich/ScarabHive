"""Error reading and usage shaping shared by the OpenAI client's request paths."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Optional

import httpx

from plugins.llm_common.http_status import body_rate_limit
from plugins.llm_common.quota import quota_exhausted


def _status_of(error: BaseException) -> Optional[int]:
    """The HTTP status of an SDK or httpx status error, 429 for a rate limit inside a 200 body, else None."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    return 429 if body_rate_limit(getattr(error, "body", None)) else None


def _error_in(body: Any) -> Any:
    """The ``error`` a gateway put into a 200 body or a chunk, beside the choices or on the first one, else None. A
    choice that still has tool calls is an answer (``llm_common.http_status.body_error``)."""
    choice = (getattr(body, "choices", None) or [None])[0]
    usable = getattr(getattr(choice, "message", None), "tool_calls", None)
    for holder in (body,) if usable else (body, choice):
        error = (getattr(holder, "model_extra", None) or {}).get("error")
        if error and isinstance(error, (dict, str)):
            return error
    return None


async def _error_body(stream: Any) -> Any:
    """The error that came as one JSON body where events were asked for, else None. The SDK reads only events: it would
    end without a chunk, as an empty answer."""
    response = getattr(stream, "response", None)
    if not isinstance(response, httpx.Response) or "json" not in response.headers.get("content-type", ""):
        return None
    try:
        body = json.loads(await response.aread())
    except ValueError:
        return None
    return body.get("error") if isinstance(body, dict) else None


def _sdk_error(error: Any, url: Optional[str]) -> Exception:
    """*error* of a 200 body as the SDK raises an error event of a stream: a rate limit takes the road of a status 429
    from there (``_status_of``)."""
    from openai import APIError

    text = error.get("message") if isinstance(error, dict) else None
    return APIError(body_rate_limit(error) or str(text or error), httpx.Request("POST", url or ""), body=error)


def _seconds(value: Any) -> Optional[float]:
    """A rate-limit header as seconds: ``20``, ``1.5s``, ``200ms``, ``6m0s``, ``1h2m``."""
    if not isinstance(value, str) or not value.strip():
        return None
    v = value.strip()
    try:
        return float(v)
    except ValueError:
        pass
    if not re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|h|m|s))+", v):
        return None
    unit_seconds = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(number) * unit_seconds[unit] for number, unit in re.findall(r"([\d.]+)(ms|h|m|s)", v))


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


def _is_quota(error: BaseException) -> bool:
    """An exhausted quota (OpenAI: insufficient_quota, "exceeded your current quota"): no wait helps. The SDK's text of
    an error event leaves out its code and what a gateway quotes beside the message."""
    return quota_exhausted(f"{error}\n{body_rate_limit(getattr(error, 'body', None)) or ''}")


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
